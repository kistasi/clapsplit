"""Per-clip images: full slate frame, slate crop, 5-frame preview strip."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from clapsplit.ffmpeg_utils import FFmpegError, grab_frame
from clapsplit.models import Cut, SourceInfo
from clapsplit.ocr import estimate_skew, rotate
from clapsplit.slate_detect import SlateBox

log = logging.getLogger(__name__)

JPEG_Q = [int(cv2.IMWRITE_JPEG_QUALITY), 85]
STRIP_FRAMES = 5
STRIP_WIDTH = 240


def slate_crop(frame: np.ndarray, box: list[float] | None) -> np.ndarray:
    """Deskewed crop of the slate (whole frame when no box is known)."""
    if not box:
        return frame
    h, w = frame.shape[:2]
    sb = SlateBox(*box, score=1.0)
    x0, y0, x1, y1 = sb.to_pixels(w, h)
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return frame
    return rotate(crop, estimate_skew(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)))


def write_assets(
    cut: Cut,
    src: Path,
    info: SourceInfo,
    assets_dir: Path,
    slate_frame: np.ndarray | None = None,
) -> None:
    """Write slate_XXX.jpg, slate_crop_XXX.jpg and strip_XXX.jpg; paths are stored on the cut
    relative to the output folder."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{cut.index:03d}"
    rel = assets_dir.name

    t_slate = cut.slate_frame_time
    if t_slate is None:
        t_slate = max(0.0, cut.clap_time - 0.3)
    try:
        frame = slate_frame if slate_frame is not None else grab_frame(src, info, t_slate)
        cv2.imwrite(str(assets_dir / f"slate_{tag}.jpg"), frame, JPEG_Q)
        cut.slate_jpg = f"{rel}/slate_{tag}.jpg"
        crop = slate_crop(frame, cut.slate_box)
        if crop.shape[1] > 900:
            f = 900 / crop.shape[1]
            crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(assets_dir / f"slate_crop_{tag}.jpg"), crop, JPEG_Q)
        cut.slate_crop_jpg = f"{rel}/slate_crop_{tag}.jpg"
    except FFmpegError as e:
        log.warning("clip %s: slate frame unavailable (%s)", tag, e)

    try:
        dur = max(cut.duration, 0.1)
        tiles = []
        for k in range(STRIP_FRAMES):
            t = cut.start + dur * (k + 0.5) / STRIP_FRAMES
            tiles.append(grab_frame(src, info, min(t, max(0.0, info.duration - 0.1)), width=STRIP_WIDTH))
        hmin = min(t.shape[0] for t in tiles)
        strip = np.hstack([t[:hmin] for t in tiles])
        cv2.imwrite(str(assets_dir / f"strip_{tag}.jpg"), strip, JPEG_Q)
        cut.strip_jpg = f"{rel}/strip_{tag}.jpg"
    except FFmpegError as e:
        log.warning("clip %s: preview strip unavailable (%s)", tag, e)
