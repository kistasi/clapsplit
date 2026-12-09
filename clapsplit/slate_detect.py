"""Stage 2: visual verification. Is there a clapperboard in this frame, and where?

`SlateDetector` is the interface; `OpenCVSlateDetector` is a classical
detector (no model needed) and `YoloSlateDetector` is a drop-in for a trained
ultralytics model once one exists.

The OpenCV detector looks for the two things every slate has:

* a bright, roughly rectangular board covered in dark strokes (printed grid,
  labels, handwriting): found with a black-hat transform, which lights up
  thin dark marks on a light background, then grouped into blobs;
* a striped clapper bar along one long edge: high-contrast, alternating
  stripes (black/white or coloured), measured as the number of strong
  intensity/hue transitions along the edge.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import cv2
import numpy as np

if TYPE_CHECKING:
    from clapsplit.ocr import OCRBackend

log = logging.getLogger(__name__)

WORK_WIDTH = 640  # all OpenCV analysis happens at this width


@dataclass
class SlateBox:
    """Detected slate, in coordinates normalised to the frame (0..1)."""

    x: float
    y: float
    w: float
    h: float
    score: float  # 0..1
    angle: float = 0.0  # rotation of the board in degrees (cv2.minAreaRect convention)
    quad: list[tuple[float, float]] | None = None  # 4 corners, normalised

    def as_list(self) -> list[float]:
        return [round(self.x, 4), round(self.y, 4), round(self.w, 4), round(self.h, 4)]

    def to_pixels(self, width: int, height: int, pad: float = 0.0) -> tuple[int, int, int, int]:
        px, py = self.w * pad, self.h * pad
        x0 = int(max(0, (self.x - px) * width))
        y0 = int(max(0, (self.y - py) * height))
        x1 = int(min(width, (self.x + self.w + px) * width))
        y1 = int(min(height, (self.y + self.h + py) * height))
        return x0, y0, x1, y1


@runtime_checkable
class SlateDetector(Protocol):
    name: str

    def detect(self, frame_bgr: np.ndarray) -> SlateBox | None:
        """Return the most likely slate in the frame, or None."""
        ...


# --------------------------------------------------------------------------- OpenCV


@dataclass
class _Candidate:
    rect: tuple[tuple[float, float], tuple[float, float], float]  # cv2.minAreaRect
    board: float
    bar: float
    score: float


class OpenCVSlateDetector:
    name = "opencv"
    min_hits = 2  # frames that must agree before a candidate counts as verified

    def __init__(self, min_score: float = 0.45) -> None:
        self.min_score = min_score

    # -- public -----------------------------------------------------------------
    def detect(self, frame_bgr: np.ndarray) -> SlateBox | None:
        cands = self.candidates(frame_bgr)
        if not cands:
            return None
        best = cands[0]
        if best.score < self.min_score:
            return None
        h, w = frame_bgr.shape[:2]
        scale = w / WORK_WIDTH
        box = cv2.boxPoints(best.rect)  # in work coords
        # include the clapper bar above the board in the box
        (cx, cy), (rw, rh), ang = best.rect
        xs, ys = box[:, 0], box[:, 1]
        bw, bh = xs.max() - xs.min(), ys.max() - ys.min()
        x0, x1 = xs.min(), xs.max()
        y0, y1 = ys.min() - 0.25 * bh, ys.max()
        wh = (h / scale, w / scale)
        x0, y0 = max(0.0, x0), max(0.0, y0)
        x1, y1 = min(wh[1], x1), min(wh[0], y1)
        quad = [(float(px / wh[1]), float(py / wh[0])) for px, py in box]
        return SlateBox(
            x=float(x0 / wh[1]),
            y=float(y0 / wh[0]),
            w=float((x1 - x0) / wh[1]),
            h=float((y1 - y0) / wh[0]),
            score=float(best.score),
            angle=float(ang),
            quad=quad,
        )

    # -- internals --------------------------------------------------------------
    def candidates(self, frame_bgr: np.ndarray) -> list[_Candidate]:
        h0, w0 = frame_bgr.shape[:2]
        if w0 != WORK_WIDTH:
            nh = int(round(h0 * WORK_WIDTH / w0))
            img = cv2.resize(frame_bgr, (WORK_WIDTH, nh), interpolation=cv2.INTER_AREA)
        else:
            img = frame_bgr
        H, W = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # dark strokes on a light background
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
        _, strokes = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        strokes[blackhat < 25] = 0

        # bright, low-saturation "paper"
        v, s = hsv[..., 2].astype(np.int16), hsv[..., 1].astype(np.int16)
        paper_thr = max(110, int(np.percentile(v, 60)))
        paper = ((v > paper_thr) & (s < 90)).astype(np.uint8) * 255
        # coloured (tape / bar) regions are part of the board too
        colour = ((s > 110) & (v > 90)).astype(np.uint8) * 255

        # a board pixel = paper or stroke near paper
        local_paper = cv2.blur(paper, (9, 9))
        board_mask = np.where((paper > 0) | ((strokes > 0) & (local_paper > 80)), 255, 0).astype(
            np.uint8
        )
        board_mask = cv2.morphologyEx(
            board_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        )
        board_mask = cv2.morphologyEx(
            board_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        )

        cnts, _ = cv2.findContours(board_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out: list[_Candidate] = []
        area_img = float(H * W)
        for c in cnts:
            a = cv2.contourArea(c)
            if a < 0.008 * area_img or a > 0.85 * area_img:
                continue
            rect = cv2.minAreaRect(c)
            (cx, cy), (rw, rh), ang = rect
            if rw < 12 or rh < 12:
                continue
            long_, short = max(rw, rh), min(rw, rh)
            aspect = long_ / short
            if aspect > 3.0:
                continue
            fill = a / (rw * rh)
            hull_fill = a / max(1.0, cv2.contourArea(cv2.convexHull(c)))
            mask = np.zeros((H, W), np.uint8)
            cv2.drawContours(mask, [c], -1, 255, -1)
            n = float(np.count_nonzero(mask))
            stroke_density = float(np.count_nonzero(strokes[mask > 0])) / n
            colour_frac = float(np.count_nonzero(colour[mask > 0])) / n

            # board score: rectangular, landscape-ish, contains writing
            s_fill = _ramp(fill, 0.55, 0.85)
            s_hull = _ramp(hull_fill, 0.75, 0.95)
            s_aspect = 1.0 if 1.1 <= aspect <= 2.2 else _ramp(3.0 - aspect, 0.0, 0.8)
            s_text = _ramp(stroke_density, 0.02, 0.07) * (1.0 - _ramp(stroke_density, 0.35, 0.55))
            board = (s_fill * s_hull) ** 0.5 * s_aspect * s_text
            if board < 0.15:
                continue
            bar = self._bar_score(gray, hsv, rect)
            score = board * (0.35 + 0.65 * bar)
            score *= 1.0 - 0.5 * _ramp(colour_frac, 0.5, 0.8)
            out.append(_Candidate(rect=rect, board=board, bar=bar, score=float(score)))
        out.sort(key=lambda c: c.score, reverse=True)
        return out

    @staticmethod
    def _bar_score(
        gray: np.ndarray,
        hsv: np.ndarray,
        rect: tuple[tuple[float, float], tuple[float, float], float],
    ) -> float:
        """Look for a striped band just above the board's top edge.

        The board is warped upright; the strip above it (height ~ 30 % of the
        board) is scanned along several rows, counting strong alternations in
        brightness and hue. Many alternations = clapper bar stripes.
        """
        (cx, cy), (rw, rh), ang = rect
        # make width the long side, and the angle small (upright board)
        if rw < rh:
            rw, rh = rh, rw
            ang = ang - 90 if ang > 45 else ang + 90
        if ang > 45:
            ang -= 90
        elif ang < -45:
            ang += 90
        strip_h = 0.38 * rh
        # rotate image around board centre so the board is axis-aligned
        M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
        W2, H2 = int(rw * 1.1) + 2, int(rh + 2 * strip_h) + 2
        M[0, 2] += W2 / 2 - cx
        M[1, 2] += H2 / 2 - cy
        g = cv2.warpAffine(gray, M, (W2, H2), flags=cv2.INTER_LINEAR, borderValue=0)
        hue = cv2.warpAffine(hsv[..., 0], M, (W2, H2), flags=cv2.INTER_NEAREST, borderValue=0)
        sat = cv2.warpAffine(hsv[..., 1], M, (W2, H2), flags=cv2.INTER_NEAREST, borderValue=0)
        top = int(H2 / 2 - rh / 2)
        best = 0.0
        # scan the band above the board, and the top part of the board itself
        # (the mask often swallows the lower bar)
        y_lo = max(0, int(top - strip_h))
        y_hi = min(H2, int(top + 0.22 * rh))
        x_lo, x_hi = int(0.05 * W2), int(0.95 * W2)
        if x_hi - x_lo < 20 or y_hi <= y_lo:
            return 0.0
        rows = np.linspace(y_lo, y_hi - 1, 9).astype(int)
        for r in rows:
            line = g[max(0, r - 1) : r + 2, x_lo:x_hi].mean(axis=0)
            line = cv2.GaussianBlur(line.reshape(1, -1).astype(np.float32), (1, 3), 0).ravel()
            lh = hue[r, x_lo:x_hi].astype(np.int16)
            ls = sat[r, x_lo:x_hi]
            span = float(line.max() - line.min())
            if span < 40:
                continue
            # brightness alternations
            thr = (line.max() + line.min()) / 2
            b = line > thr
            flips = int(np.count_nonzero(b[1:] != b[:-1]))
            # hue alternations among saturated pixels
            sat_px = ls > 90
            hue_flips = 0
            if sat_px.sum() > 6:
                hs = lh[sat_px]
                dh = np.abs(np.diff(hs))
                dh = np.minimum(dh, 180 - dh)
                hue_flips = int(np.count_nonzero(dh > 18))
            dark = float(np.mean(line < 70))
            light = float(np.mean(line > 150))
            balance = min(dark + float(sat_px.mean()), light) * 2  # both phases present
            per_100 = (flips + hue_flips) * 100.0 / (x_hi - x_lo)
            s = _ramp(per_100, 3.0, 9.0) * _ramp(span, 40, 120) * min(1.0, balance + 0.3)
            best = max(best, s)
        return float(min(1.0, best))


def _ramp(x: float, lo: float, hi: float) -> float:
    if hi == lo:
        return 1.0 if x >= hi else 0.0
    return float(min(1.0, max(0.0, (x - lo) / (hi - lo))))


# --------------------------------------------------------------------------- OCR text


class TextSlateDetector:
    """Detect a slate by reading it: at least `min_words` distinct printed slate
    labels (SCENE, TAKE, ROLL, PROD, DIRECTOR, CAMERA, DATE, ...) in one frame.

    On real footage this is far more robust than the geometric OpenCV detector
    (lighting, partial occlusion, white walls behind the board), and with Apple
    Vision it costs ~40 ms per 960 px frame. The box is the union of the label
    lines, expanded to cover the board and the clapper bar above it.
    """

    name = "text"
    min_hits = 1

    def __init__(self, backend: "OCRBackend", min_words: int = 2, work_width: int = 960) -> None:
        self.backend = backend
        self.min_words = min_words
        self.work_width = work_width

    def detect(self, frame_bgr: np.ndarray) -> SlateBox | None:
        from clapsplit.parse_fields import keyword_hits

        h0, w0 = frame_bgr.shape[:2]
        img = frame_bgr
        if w0 > self.work_width:
            img = cv2.resize(
                frame_bgr, (self.work_width, int(round(h0 * self.work_width / w0))), cv2.INTER_AREA
            )
        lines = self.backend.recognize(img)
        found, boxes = keyword_hits(lines)
        if len(found) < self.min_words or not boxes:
            return None
        x0 = min(b[0] for b in boxes)
        y0 = min(b[1] for b in boxes)
        x1 = max(b[0] + b[2] for b in boxes)
        y1 = max(b[1] + b[3] for b in boxes)
        bw, bh = x1 - x0, y1 - y0
        # labels sit inside the board: grow to the board edge, plus the bar on top
        x0, x1 = x0 - 0.2 * bw, x1 + 0.5 * bw
        y0, y1 = y0 - 0.5 * bh, y1 + 0.3 * bh
        x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(1.0, x1), min(1.0, y1)
        score = min(1.0, 0.5 + 0.1 * len(found))
        return SlateBox(x=x0, y=y0, w=x1 - x0, h=y1 - y0, score=score)


# --------------------------------------------------------------------------- YOLO


def torch_device() -> str:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class YoloSlateDetector:
    """Detector backed by an ultralytics YOLO model trained with a `slate` class.

    Uses Apple's Metal (`mps`) device when available, CPU otherwise.
    """

    name = "yolo"
    min_hits = 1

    def __init__(self, model_path: Path, min_score: float = 0.35, class_name: str = "slate") -> None:
        try:
            from ultralytics import YOLO  # type: ignore[import-not-found]
        except ImportError as e:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "YOLO detector needs `pip install ultralytics` (and torch)."
            ) from e
        self.model = YOLO(str(model_path))
        self.device = torch_device()
        self.min_score = min_score
        names = getattr(self.model, "names", {}) or {}
        ids = [i for i, n in names.items() if n == class_name]
        self.class_ids = ids or None
        log.info("YOLO slate detector on device=%s", self.device)

    def detect(self, frame_bgr: np.ndarray) -> SlateBox | None:  # pragma: no cover
        h, w = frame_bgr.shape[:2]
        res = self.model.predict(
            frame_bgr, device=self.device, verbose=False, conf=self.min_score, classes=self.class_ids
        )
        if not res or res[0].boxes is None or len(res[0].boxes) == 0:
            return None
        boxes = res[0].boxes
        i = int(boxes.conf.argmax())
        x0, y0, x1, y1 = boxes.xyxy[i].tolist()
        return SlateBox(
            x=x0 / w, y=y0 / h, w=(x1 - x0) / w, h=(y1 - y0) / h, score=float(boxes.conf[i])
        )


def get_detector(
    name: str = "auto", model_path: Path | None = None, ocr_backend: "OCRBackend | None" = None
) -> SlateDetector:
    """'auto' = OCR text detector when an OCR backend exists, else OpenCV."""
    if name == "auto":
        name = "text" if ocr_backend is not None else "opencv"
    if name == "text":
        if ocr_backend is None:
            raise ValueError("--detector text needs an OCR backend (see --ocr)")
        return TextSlateDetector(ocr_backend)
    if name == "opencv":
        return OpenCVSlateDetector()
    if name == "yolo":
        if model_path is None:
            raise ValueError("--detector yolo needs --yolo-model PATH")
        return YoloSlateDetector(model_path)
    raise ValueError(f"unknown detector {name!r}")
