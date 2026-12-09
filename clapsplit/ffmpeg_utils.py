"""Thin wrappers around ffmpeg/ffprobe: probing, piping frames out at low resolution."""

from __future__ import annotations

import functools
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from clapsplit.models import SourceInfo

log = logging.getLogger(__name__)


class FFmpegError(RuntimeError):
    pass


def require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise FFmpegError(
                f"`{tool}` not found on PATH. Install it first (macOS: `brew install ffmpeg`)."
            )


@functools.lru_cache(maxsize=1)
def videotoolbox_available() -> bool:
    if sys.platform != "darwin":
        return False
    try:
        out = subprocess.run(
            ["ffmpeg", "-hide_banner", "-hwaccels"], capture_output=True, text=True, check=False
        ).stdout
    except OSError:
        return False
    return "videotoolbox" in out


class HWAccel:
    """Process-wide switch for `-hwaccel videotoolbox` on decode."""

    enabled: bool = True

    @classmethod
    def args(cls) -> list[str]:
        if cls.enabled and videotoolbox_available():
            return ["-hwaccel", "videotoolbox"]
        return []


def probe(path: Path) -> SourceInfo:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,width,height,avg_frame_rate,r_frame_rate",
        "-of",
        "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise FFmpegError(f"ffprobe failed on {path}: {res.stderr.strip()}")
    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise FFmpegError(f"{path} has no video stream")
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    def _rate(s: str | None) -> float:
        if not s or s in ("0/0", "0"):
            return 0.0
        num, _, den = s.partition("/")
        return float(num) / float(den or 1)

    fps = _rate(video.get("avg_frame_rate")) or _rate(video.get("r_frame_rate")) or 25.0
    return SourceInfo(
        path=str(path),
        duration=float(data.get("format", {}).get("duration", 0.0)),
        width=int(video["width"]),
        height=int(video["height"]),
        fps=fps,
        has_audio=has_audio,
        size_bytes=os.path.getsize(path),
    )


def scaled_size(info: SourceInfo, width: int | None) -> tuple[int, int]:
    if not width or width >= info.width:
        return info.width, info.height
    h = int(round(info.height * width / info.width / 2)) * 2
    return width, max(2, h)


def read_frames(
    path: Path,
    info: SourceInfo,
    start: float,
    duration: float,
    fps: float,
    width: int | None = 640,
) -> list[tuple[float, np.ndarray]]:
    """Decode a window of the video at a low frame rate, downscaled, as BGR arrays.

    Frames are piped from ffmpeg (never written to disk). Timestamps are
    `start + k / fps`, which matches the fps filter's output grid.
    """
    start = max(0.0, start)
    w, h = scaled_size(info, width)
    vf = f"fps={fps}"
    if (w, h) != (info.width, info.height):
        vf += f",scale={w}:{h}:flags=area"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        *HWAccel.args(),
        "-ss",
        f"{start:.3f}",
        "-i",
        str(path),
        "-t",
        f"{duration:.3f}",
        "-an",
        "-sn",
        "-dn",
        "-vf",
        vf,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0:
        raise FFmpegError(f"frame extraction failed at {start:.2f}s: {res.stderr.decode()[-500:]}")
    frame_bytes = w * h * 3
    n = len(res.stdout) // frame_bytes
    buf = np.frombuffer(res.stdout[: n * frame_bytes], dtype=np.uint8).reshape(n, h, w, 3)
    return [(start + k / fps, buf[k].copy()) for k in range(n)]


def grab_frame(path: Path, info: SourceInfo, t: float, width: int | None = None) -> np.ndarray:
    """Return one frame (BGR) at time t, full resolution unless width is given."""
    frames = read_frames(path, info, t, 1.0 / max(info.fps, 1.0) * 1.5, fps=info.fps, width=width)
    if not frames:
        # very end of file: step back slightly
        frames = read_frames(path, info, max(0.0, t - 0.5), 0.5, fps=info.fps, width=width)
        if not frames:
            raise FFmpegError(f"could not decode a frame at {t:.2f}s")
        return frames[-1][1]
    return frames[0][1]


def read_audio_segment(path: Path, start: float, duration: float, sr: int = 16000) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-ss",
        f"{max(0.0, start):.3f}",
        "-i",
        str(path),
        "-t",
        f"{duration:.3f}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "s16le",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0:
        raise FFmpegError(f"audio extraction failed: {res.stderr.decode()[-500:]}")
    return np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0
