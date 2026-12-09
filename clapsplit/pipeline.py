"""Glue: audio candidates -> visual verification -> slate OCR -> cut list."""

from __future__ import annotations

import logging
import re
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from clapsplit import audio
from clapsplit.assets import write_assets
from clapsplit.cutter import assign_boundaries, assign_filenames
from clapsplit.ffmpeg_utils import FFmpegError, grab_frame, read_frames
from clapsplit.models import Cut, CutList, FieldValue, SourceInfo
from clapsplit.ocr import OCRBackend, OCRLine, prepare_crop, read_cell, sharpness
from clapsplit.parse_fields import CLEANERS, ParseResult, merge_burnin, parse_burnin, parse_slate
from clapsplit.slate_detect import SlateBox, SlateDetector

log = logging.getLogger(__name__)


@dataclass
class Settings:
    onset_threshold: float = 30.0
    min_gap: float = 10.0
    pre_roll: float = 1.0
    window: float = 2.0  # visual search window around a clap, seconds
    sample_fps: float = 4.0
    audio_only: bool = False
    burnin_regex: str = ""
    low_confidence: float = 0.6
    progress: bool = True
    max_candidates: int = 2000


@dataclass
class Verification:
    found: bool
    hits: list[tuple[float, SlateBox, float]] = field(default_factory=list)  # (t, box, sharpness)

    def best_hit(self, clap: float) -> tuple[float, SlateBox, float] | None:
        """Sharpest frame with a visible slate before the clap closes (else any)."""
        before = [h for h in self.hits if h[0] <= clap - 0.04]
        pool = before or self.hits
        return max(pool, key=lambda h: h[2]) if pool else None


class Analyzer:
    def __init__(
        self,
        src: Path,
        info: SourceInfo,
        settings: Settings,
        detector: SlateDetector | None,
        ocr: OCRBackend | None,
    ) -> None:
        self.src = src
        self.info = info
        self.s = settings
        self.detector = detector
        self.ocr = ocr
        self.work_width = 960

    # ------------------------------------------------------------------ verification
    def _window_frames(self, t: float) -> list[tuple[float, np.ndarray]]:
        start = max(0.0, t - self.s.window)
        dur = min(self.info.duration, t + self.s.window) - start
        return read_frames(self.src, self.info, start, dur, self.s.sample_fps, self.work_width)

    def verify(self, t: float, frames: list[tuple[float, np.ndarray]]) -> Verification:
        if self.detector is None:
            return Verification(found=False)
        need = getattr(self.detector, "min_hits", 1)
        # pre-clap frames first (closest to the clap first), then post-clap
        pre = sorted((f for f in frames if f[0] <= t), key=lambda f: -f[0])
        post = sorted((f for f in frames if t < f[0] <= t + 1.0), key=lambda f: f[0])
        hits: list[tuple[float, SlateBox, float]] = []
        for group in (pre, post):
            for ft, img in group:
                box = self.detector.detect(img)
                if box is None:
                    continue
                h, w = img.shape[:2]
                x0, y0, x1, y1 = box.to_pixels(w, h)
                gray = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
                hits.append((ft, box, sharpness(gray) if gray.size else 0.0))
            if len(hits) >= need:
                break
        return Verification(found=len(hits) >= need, hits=hits)

    def find_claps(self) -> list[tuple[audio.AudioCandidate, Verification]]:
        cands, z = audio.detect_candidates(
            self.src, self.info.duration, self.s.onset_threshold,
            min_gap=self.s.min_gap if self.s.audio_only or self.detector is None else 1.0,
            progress=self.s.progress,
        )
        if self.s.audio_only or self.detector is None:
            out = []
            for c in tqdm(cands, desc="slate frames", disable=not self.s.progress, leave=False):
                ver = Verification(False)
                if self.detector is not None:
                    try:
                        ver = self.verify(c.time, self._window_frames(c.time))
                    except FFmpegError as e:
                        log.warning("%.2fs: %s", c.time, e)
                out.append((c, ver))
            return out

        # Strongest first. A candidate within min_gap of an accepted clap is
        # skipped without decoding; others are checked for a visible slate.
        order = sorted(cands, key=lambda c: -c.strength)[: self.s.max_candidates]
        accepted: list[tuple[audio.AudioCandidate, Verification]] = []
        rejected = 0

        def suppressed(c: audio.AudioCandidate) -> bool:
            return any(abs(c.time - a.time) < self.s.min_gap for a, _ in accepted)

        pool = ThreadPoolExecutor(max_workers=3)
        futures: dict[int, Future] = {}
        lookahead = 4
        try:
            for i, cand in enumerate(
                tqdm(order, desc="verifying", unit="cand", disable=not self.s.progress, leave=False)
            ):
                # keep a few decodes in flight
                j, queued = i, 0
                while j < len(order) and queued < lookahead:
                    if j not in futures and not suppressed(order[j]):
                        futures[j] = pool.submit(self._window_frames, order[j].time)
                    queued += 1
                    j += 1
                fut = futures.pop(i, None)
                if suppressed(cand):
                    if fut:
                        fut.cancel()
                    continue
                try:
                    frames = fut.result() if fut else self._window_frames(cand.time)
                except FFmpegError as e:
                    log.warning("%.2fs: %s", cand.time, e)
                    continue
                ver = self.verify(cand.time, frames)
                del frames
                if ver.found:
                    accepted.append((cand, ver))
                    log.debug("clap at %.2fs (z=%.1f): slate in %d frame(s)", cand.time, cand.strength, len(ver.hits))
                else:
                    rejected += 1
                    log.debug("reject %.2fs (z=%.1f): no slate", cand.time, cand.strength)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        log.info("visual: %d claps verified, %d candidates rejected (no slate)", len(accepted), rejected)
        return sorted(accepted, key=lambda a: a[0].time)

    # ------------------------------------------------------------------ OCR
    def read_slate(self, cut: Cut, ver: Verification) -> np.ndarray | None:
        """Pick the OCR frame, read it, fill cut.fields. Returns the full-res frame."""
        best = ver.best_hit(cut.clap_time)
        if best:
            t, box, _ = best
            cut.slate_frame_time = t
            cut.slate_box = box.as_list()
            cut.slate_score = box.score
        else:
            cut.slate_frame_time = max(0.0, cut.clap_time - 0.3)
        try:
            frame = grab_frame(self.src, self.info, cut.slate_frame_time)
        except FFmpegError as e:
            log.warning("clip at %.2fs: no frame for OCR (%s)", cut.clap_time, e)
            return None
        if self.ocr is None:
            cut.fields = {k: FieldValue() for k in ("production", "director", "camera", "roll", "scene", "take", "date")}
            return frame

        H, W = frame.shape[:2]
        full_lines = self.ocr.recognize(frame)
        parsed: ParseResult
        if best:
            box = best[1]
            _, ready, _ = prepare_crop(frame, box.to_pixels(W, H))
            crop_lines = self.ocr.recognize(ready) if ready.size else []
            p_crop = parse_slate(crop_lines)
            # the same slate read from the uncropped frame, as a second opinion
            inside = [
                ln for ln in full_lines
                if box.x <= ln.cx <= box.x + box.w and box.y <= ln.cy <= box.y + box.h
            ]
            p_full = parse_slate(inside)
            parsed = max((p_crop, p_full), key=_parse_quality)
            self._reread_cells(parsed, p_crop, ready)
        else:
            parsed = parse_slate([ln for ln in full_lines if not _is_burnin_line(ln)])
        cut.fields = parsed.fields
        cut.raw_ocr = parsed.raw_text

        if self.s.burnin_regex:
            bi = parse_burnin(full_lines, self.s.burnin_regex)
            # the overlay can be unreadable on one frame (bright background): try later ones
            for dt in (1.0, 3.0):
                if bi:
                    break
                t2 = min(cut.clap_time + dt, max(0.0, self.info.duration - 0.1))
                try:
                    bi = parse_burnin(self.ocr.recognize(grab_frame(self.src, self.info, t2)), self.s.burnin_regex)
                except FFmpegError:
                    break
            if bi:
                cut.burnin = bi.text
                merge_burnin(cut.fields, bi)
        return frame

    def _reread_cells(self, parsed: ParseResult, p_crop: ParseResult, ready: np.ndarray) -> None:
        """Second pass for ROLL / SCENE / TAKE labels that were found with no value."""
        assert self.ocr is not None
        for fname in ("take", "scene", "roll"):
            if parsed.fields[fname].value or fname not in p_crop.label_boxes:
                continue
            lines = read_cell(self.ocr, ready, p_crop.label_boxes[fname])
            if not lines:
                continue
            raw = " ".join(ln.text for ln in lines)
            if fname != "scene":
                raw = re.sub(r"[^0-9A-Za-z]", "", raw)  # stray marks: "• 3" -> "3"
            value, validity = CLEANERS[fname](raw)
            if value and validity >= 1.0:
                conf = min(ln.conf for ln in lines) ** 0.5 * 0.85
                parsed.fields[fname] = FieldValue(value, round(conf, 3), "ocr-cell")
                parsed.raw_text += f"\n[{fname} cell] {raw}"
                log.debug("re-read %s cell: %r -> %s", fname, raw, value)

    # ------------------------------------------------------------------ main
    def run(self, assets_dir: Path) -> CutList:
        claps = self.find_claps()
        cuts: list[Cut] = []
        for cand, ver in claps:
            t = audio.refine_onset(self.src, cand.time)
            cuts.append(Cut(index=0, clap_time=t, start=t, end=t, audio_strength=cand.strength))
        vers = {id(c): v for c, (_, v) in zip(cuts, claps)}
        cuts = assign_boundaries(cuts, self.info.duration, self.s.pre_roll)

        for c in tqdm(cuts, desc="reading slates", unit="clip", disable=not self.s.progress, leave=False):
            frame = self.read_slate(c, vers[id(c)])
            write_assets(c, self.src, self.info, assets_dir, slate_frame=frame)
            log.info(
                "clip %03d @ %s  scene=%s take=%s  conf=%.2f%s",
                c.index, fmt_tc(c.clap_time, self.info.fps), c.field("scene"), c.field("take"),
                c.confidence, f"  burnin={c.burnin}" if c.burnin else "",
            )
        assign_filenames(cuts)
        return CutList(
            source=str(self.src),
            duration=self.info.duration,
            pre_roll=self.s.pre_roll,
            generated=datetime.now().isoformat(timespec="seconds"),
            cuts=cuts,
            settings={
                "onset_threshold": self.s.onset_threshold,
                "min_gap": self.s.min_gap,
                "window": self.s.window,
                "audio_only": self.s.audio_only,
                "detector": getattr(self.detector, "name", None),
                "ocr": getattr(self.ocr, "name", None),
                "burnin_regex": self.s.burnin_regex,
                "low_confidence": self.s.low_confidence,
            },
        )


def _parse_quality(p: ParseResult) -> float:
    w = {"scene": 2.0, "take": 2.0}
    return sum(w.get(k, 1.0) * v.confidence for k, v in p.fields.items() if v.value)


def _is_burnin_line(ln: OCRLine) -> bool:
    return ln.box[1] < 0.12 and ln.box[0] < 0.4 and "_" in ln.text


def fmt_tc(seconds: float, fps: float) -> str:
    """HH:MM:SS:FF timecode relative to the start of the source."""
    fps_i = max(1, int(round(fps)))
    frames = int(round(seconds * fps_i))
    ff = frames % fps_i
    s = frames // fps_i
    return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}:{ff:02d}"


def prepare_from_json(
    cutlist: CutList, src: Path, info: SourceInfo, assets_dir: Path, pre_roll: float | None, progress: bool
) -> list[Cut]:
    """Recompute boundaries/filenames from a (hand-edited) cuts.json and refresh assets."""
    pr = cutlist.pre_roll if pre_roll is None else pre_roll
    cuts = assign_boundaries(cutlist.cuts, info.duration, pr)
    assign_filenames(cuts)
    for c in tqdm(cuts, desc="assets", unit="clip", disable=not progress, leave=False):
        write_assets(c, src, info, assets_dir)
    return cuts
