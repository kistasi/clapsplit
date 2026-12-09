"""Stage 4: compute clip boundaries, name the clips, cut them with ffmpeg."""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import unicodedata
from pathlib import Path

from tqdm import tqdm

from clapsplit.ffmpeg_utils import FFmpegError, HWAccel
from clapsplit.models import Cut, SourceInfo

log = logging.getLogger(__name__)

DEFAULT_ENCODER = "h264_videotoolbox"


class DiskSpaceError(RuntimeError):
    pass


def assign_boundaries(cuts: list[Cut], duration: float, pre_roll: float) -> list[Cut]:
    """Sort by clap time, drop skipped cuts, set start = clap - pre-roll and
    end = next start. Indices are renumbered 1..N."""
    active = sorted((c for c in cuts if not c.skip), key=lambda c: c.clap_time)
    for i, c in enumerate(active):
        c.index = i + 1
        prev_clap = active[i - 1].clap_time if i else 0.0
        c.start = max(0.0, prev_clap if i else 0.0, c.clap_time - pre_roll)
    for i, c in enumerate(active):
        c.end = active[i + 1].start if i + 1 < len(active) else duration
        if c.end <= c.start:
            c.end = min(duration, c.start + 0.1)
    return active


def sanitize(part: str) -> str:
    """Make a field value safe for a filename: ASCII letters, digits, '-'."""
    s = unicodedata.normalize("NFKD", part).encode("ascii", "ignore").decode()
    s = re.sub(r"[/\\.:|]+", "-", s)
    s = re.sub(r"[^A-Za-z0-9-]+", "", s)
    s = re.sub(r"-{2,}", "-", s).strip("-")
    return s[:24]


def clip_filename(cut: Cut) -> str:
    scene, take = sanitize(cut.field("scene") or ""), sanitize(cut.field("take") or "")
    if scene and take:
        return f"S{scene}_T{take}_{cut.index:03d}.mp4"
    return f"clip_{cut.index:03d}.mp4"


def assign_filenames(cuts: list[Cut]) -> None:
    seen: set[str] = set()
    for c in cuts:
        name = clip_filename(c)
        stem, n = name[:-4], 2
        while name.lower() in seen:
            name = f"{stem}_{n}.mp4"
            n += 1
        seen.add(name.lower())
        c.filename = name


def estimate_output_bytes(cuts: list[Cut], info: SourceInfo, accurate: bool) -> int:
    total = sum(c.duration for c in cuts)
    if info.duration <= 0:
        return info.size_bytes
    est = info.size_bytes * total / info.duration
    # re-encodes at the source bitrate land near the source size; pad for GOP overlap
    return int(est * (1.15 if accurate else 1.05)) + 50 * 1024 * 1024


def check_disk_space(outdir: Path, needed: int) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(outdir).free
    log.info("disk: need ~%.1f GB, free %.1f GB in %s", needed / 1e9, free / 1e9, outdir)
    if free < needed:
        raise DiskSpaceError(
            f"Not enough disk space in {outdir}: the clips need about {needed / 1e9:.1f} GB "
            f"but only {free / 1e9:.1f} GB is free. Free some space or pass a different -o."
        )


def _source_video_bitrate(src: Path) -> int | None:
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=bit_rate",
         "-of", "default=nw=1:nk=1", str(src)],
        capture_output=True, text=True,
    )
    try:
        return int(res.stdout.strip())
    except ValueError:
        return None


def build_cut_command(
    src: Path, dst: Path, cut: Cut, accurate: bool, encoder: str, bitrate: int | None
) -> list[str]:
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y"]
    if accurate:
        cmd += HWAccel.args()
    # input seeking: fast; with -c copy it snaps back to the previous keyframe,
    # so a copied clip may start up to one GOP early (never late, slate kept)
    cmd += ["-ss", f"{cut.start:.3f}", "-i", str(src), "-t", f"{cut.duration:.3f}"]
    cmd += ["-map", "0:v:0", "-map", "0:a?", "-sn", "-dn", "-map_metadata", "0"]
    if accurate:
        cmd += ["-c:v", encoder]
        if encoder.endswith("_videotoolbox"):
            cmd += ["-b:v", str(bitrate or 20_000_000), "-allow_sw", "1"]
        elif encoder in ("libx264", "libx265"):
            cmd += ["-crf", "18", "-preset", "medium"]
        cmd += ["-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k"]
    else:
        cmd += ["-c", "copy", "-avoid_negative_ts", "make_zero"]
    cmd += ["-movflags", "+faststart", str(dst)]
    return cmd


def cut_clips(
    src: Path,
    info: SourceInfo,
    cuts: list[Cut],
    clips_dir: Path,
    accurate: bool = False,
    encoder: str = DEFAULT_ENCODER,
    progress: bool = True,
) -> None:
    clips_dir.mkdir(parents=True, exist_ok=True)
    check_disk_space(clips_dir, estimate_output_bytes(cuts, info, accurate))
    bitrate = _source_video_bitrate(src) if accurate else None
    for c in tqdm(cuts, desc="cutting", unit="clip", disable=not progress, leave=False):
        dst = clips_dir / c.filename
        cmd = build_cut_command(src, dst, c, accurate, encoder, bitrate)
        log.debug("cut %03d: %s", c.index, " ".join(cmd))
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise FFmpegError(f"cutting {dst.name} failed: {res.stderr.strip()[-800:]}")
