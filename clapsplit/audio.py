"""Stage 1: find clap transients in the audio track.

The audio is streamed out of ffmpeg as mono 16 kHz PCM and processed in
fixed-size chunks with overlapping context, so memory use is independent of the
recording length (a 2 h file never sits in RAM). Only the onset envelope
(100 values per second, ~3 MB for 2 h) is kept.
"""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
from tqdm import tqdm

from clapsplit.ffmpeg_utils import FFmpegError, read_audio_segment

log = logging.getLogger(__name__)

SR = 16000
HOP = 160  # 10 ms
N_FFT = 512  # 32 ms window: good time resolution for transients
CONTEXT = SR  # 1 s of context on each side of a chunk


@dataclass
class AudioCandidate:
    time: float  # seconds
    strength: float  # robust z-score of the onset envelope


def stream_audio(path: Path, chunk_seconds: float = 60.0, sr: int = SR) -> Iterator[np.ndarray]:
    """Yield float32 mono chunks decoded by ffmpeg through a pipe."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(path),
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "s16le",
        "-",
    ]
    chunk_bytes = int(chunk_seconds * sr) * 2
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    try:
        while True:
            data = proc.stdout.read(chunk_bytes)
            if not data:
                break
            if len(data) % 2:
                data = data[:-1]
            yield np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    finally:
        proc.stdout.close()
        err = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc not in (0, None) and rc != -13:  # -13: SIGPIPE if we stopped early
            raise FFmpegError(f"audio decode failed ({rc}): {err[-500:]}")


def _envelope(y: np.ndarray, sr: int) -> np.ndarray:
    return librosa.onset.onset_strength(
        y=y, sr=sr, hop_length=HOP, n_fft=N_FFT, n_mels=64, fmin=300.0, fmax=sr / 2
    ).astype(np.float32)


def onset_envelope(
    path: Path, duration: float, chunk_seconds: float = 60.0, sr: int = SR, progress: bool = True
) -> np.ndarray:
    """Compute the onset-strength envelope of the whole file, one chunk at a time.

    Each emitted span [a, b) is computed on samples [a - CONTEXT, b + CONTEXT] so
    chunk edges have no padding artefacts; the result equals a single pass over
    the full signal up to floating-point noise.
    """
    chunk = int(chunk_seconds * sr) // HOP * HOP
    buf = np.zeros(0, dtype=np.float32)
    buf_start = 0  # absolute sample index of buf[0]
    emitted = 0  # absolute sample index up to which the envelope is final
    parts: list[np.ndarray] = []
    total = int(duration * sr) if duration > 0 else None

    def emit(upto: int, final: bool) -> None:
        nonlocal buf, buf_start, emitted
        lo = max(0, emitted - CONTEXT)
        seg = buf[lo - buf_start :]
        if final:
            upto = buf_start + len(buf)
        env = _envelope(seg, sr) if len(seg) >= N_FFT else np.zeros(len(seg) // HOP + 1, np.float32)
        f0 = (emitted - lo) // HOP
        f1 = f0 + (upto - emitted + HOP - 1) // HOP if final else f0 + (upto - emitted) // HOP
        parts.append(env[f0:f1])
        emitted = upto
        keep_from = max(0, emitted - CONTEXT)
        buf = buf[keep_from - buf_start :]
        buf_start = keep_from

    with tqdm(
        total=total, unit="s", unit_scale=1 / sr, desc="audio", disable=not progress, leave=False
    ) as bar:
        for samples in stream_audio(path, chunk_seconds, sr):
            buf = np.concatenate([buf, samples])
            bar.update(len(samples))
            while buf_start + len(buf) >= emitted + chunk + CONTEXT:
                emit(emitted + chunk, final=False)
        if buf_start + len(buf) > emitted:
            emit(0, final=True)
    env = np.concatenate(parts) if parts else np.zeros(0, np.float32)
    log.debug("onset envelope: %d frames (%.1f s)", len(env), len(env) * HOP / sr)
    return env


def robust_z(env: np.ndarray) -> np.ndarray:
    med = float(np.median(env))
    mad = float(np.median(np.abs(env - med))) or 1e-6
    return (env - med) / mad


def pick_peaks(z: np.ndarray, threshold: float, min_gap: float, sr: int = SR) -> list[AudioCandidate]:
    """Strongest-first non-maximum suppression: keep peaks above threshold,
    no two closer than min_gap seconds."""
    frames_per_s = sr / HOP
    gap = max(1, int(round(min_gap * frames_per_s)))
    above = np.flatnonzero(z > threshold)
    if above.size == 0:
        return []
    # local maxima only
    left = np.concatenate([[-np.inf], z[:-1]])
    right = np.concatenate([z[1:], [-np.inf]])
    is_peak = (z >= left) & (z >= right)
    idx = above[is_peak[above]]
    order = idx[np.argsort(z[idx])[::-1]]
    taken: list[int] = []
    for i in order:
        if all(abs(i - j) >= gap for j in taken):
            taken.append(int(i))
    return sorted(
        (AudioCandidate(time=i / frames_per_s, strength=float(z[i])) for i in taken),
        key=lambda c: c.time,
    )


def refine_onset(path: Path, t: float, sr: int = SR) -> float:
    """Snap an envelope peak to the sample where the transient starts.

    Looks at a short window of raw audio, finds the loudest moment, then walks
    back to where the amplitude first rose above 30 % of that peak.
    """
    pre, post = 0.15, 0.15
    try:
        y = read_audio_segment(path, t - pre, pre + post, sr)
    except FFmpegError:
        return t
    if y.size < 64:
        return t
    offset = max(0.0, t - pre)
    win = max(1, sr // 1000)  # 1 ms smoothing
    amp = np.convolve(np.abs(y), np.ones(win) / win, mode="same")
    peak = int(np.argmax(amp))
    floor = float(np.median(amp[: max(win, peak)])) if peak > 0 else 0.0
    level = floor + 0.3 * (amp[peak] - floor)
    start = peak
    while start > 0 and amp[start - 1] > level:
        start -= 1
    return offset + start / sr


def detect_candidates(
    path: Path,
    duration: float,
    threshold: float,
    min_gap: float,
    chunk_seconds: float = 60.0,
    progress: bool = True,
) -> tuple[list[AudioCandidate], np.ndarray]:
    """Return audio clap candidates and the robust-z envelope (for later re-picking)."""
    env = onset_envelope(path, duration, chunk_seconds=chunk_seconds, progress=progress)
    z = robust_z(env)
    cands = pick_peaks(z, threshold, min_gap)
    log.info(
        "audio: %d candidates above z=%.1f (min gap %.1fs); envelope max z=%.1f",
        len(cands),
        threshold,
        min_gap,
        float(z.max()) if z.size else 0.0,
    )
    return cands, z
