"""Generate a synthetic test recording: rendered slates + sharp clicks at known times.

Run directly to write one for manual testing:
    python tests/synth.py /tmp/synthetic.mp4
"""

from __future__ import annotations

import subprocess
import sys
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS, SR = 1280, 720, 25, 48000
DURATION = 120.0


@dataclass(frozen=True)
class Take:
    clap: float
    scene: str
    take: str
    roll: str = "A007"


TAKES = [
    Take(6.0, "12", "3"),
    Take(31.48, "12", "4"),
    Take(57.2, "14", "1", "A008"),
    Take(84.96, "7", "2", "A008"),
    Take(104.6, "21", "5", "B002"),
]
# loud transients WITHOUT a slate: must be rejected by visual verification
DISTRACTORS = [18.3, 45.0, 72.4, 95.1]
PRODUCTION, DIRECTOR, CAMERA, DATE = "NIGHTFALL", "JANE DOE", "ALEX SMITH", "2026.04.21"


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def render_slate(take: Take, width: int = 600) -> Image.Image:
    """A classic slate: striped clapper bar on top, white board with labelled boxes."""
    h = int(width * 0.78)
    bar_h = int(width * 0.11)
    img = Image.new("RGB", (width, h), (20, 20, 20))
    d = ImageDraw.Draw(img)
    # clapper bar: diagonal black/white stripes
    stripe = bar_h
    for i in range(-2, width // stripe + 3):
        x = i * stripe
        if i % 2 == 0:
            d.polygon([(x, 0), (x + stripe, 0), (x + stripe - bar_h, bar_h), (x - bar_h, bar_h)], fill=(245, 245, 245))
    board_top = bar_h + 6
    d.rectangle([0, board_top, width, h], fill=(250, 250, 248))
    f_lab, f_val, f_big = _font(int(width * 0.03)), _font(int(width * 0.045)), _font(int(width * 0.09))
    m = int(width * 0.03)
    ink = (15, 15, 15)
    y = board_top + m
    d.text((m, y), "PROD.", font=f_lab, fill=ink)
    d.text((m + int(width * 0.14), y - 4), PRODUCTION, font=f_val, fill=ink)
    y2 = y + int(width * 0.08)
    d.line([(0, y2), (width, y2)], fill=ink, width=3)
    cols = [0, int(width * 0.30), int(width * 0.70), width]
    for name, val, (x0, x1) in zip(("ROLL", "SCENE", "TAKE"), (take.roll, take.scene, take.take), zip(cols, cols[1:])):
        if x0:
            d.line([(x0, y2), (x0, y2 + int(width * 0.22))], fill=ink, width=3)
        tw = d.textlength(name, font=f_lab)
        d.text(((x0 + x1 - tw) / 2, y2 + 6), name, font=f_lab, fill=ink)
        big = f_big if name != "ROLL" else f_val
        vw = d.textlength(val, font=big)
        d.text(((x0 + x1 - vw) / 2, y2 + int(width * 0.07)), val, font=big, fill=(20, 40, 160))
    y3 = y2 + int(width * 0.22)
    d.line([(0, y3), (width, y3)], fill=ink, width=3)
    for i, (lab, val) in enumerate((("DIRECTOR", DIRECTOR), ("CAMERA", CAMERA), ("DATE", DATE))):
        yy = y3 + m + i * int(width * 0.075)
        d.text((m, yy + 4), lab, font=f_lab, fill=ink)
        d.text((m + int(width * 0.22), yy), val, font=f_val, fill=ink)
    return img


_XX = np.arange(W)


def _background(k: int, seg: int) -> np.ndarray:
    """Cheap moving background, different per segment."""
    rng = np.random.default_rng(seg)
    base = rng.integers(40, 160, size=3)
    g = 0.7 + 0.3 * ((_XX + 3 * k) % 400) / 400.0  # one row, broadcast down
    row = (base[None, :] * g[:, None]).astype(np.uint8)
    frame = np.broadcast_to(row, (H, W, 3)).copy()
    # a moving dark block (a "person")
    x = int((k * 4 + seg * 200) % (W - 200))
    frame[300:620, x : x + 160] = (base // 3).astype(np.uint8)
    return frame


def _audio(duration: float) -> np.ndarray:
    rng = np.random.default_rng(42)
    n = int(duration * SR)
    y = rng.normal(0, 0.004, n).astype(np.float32)  # room tone
    # speech-like: band-limited noise in syllable-length bursts
    t = np.arange(n) / SR
    env = (np.sin(2 * np.pi * 3.1 * t) > 0.3).astype(np.float32) * (np.sin(2 * np.pi * 0.11 * t) > -0.2)
    speech = np.convolve(rng.normal(0, 0.05, n), np.ones(12) / 12, mode="same").astype(np.float32)
    y += speech * env * 0.8

    def click(at: float, amp: float) -> None:
        i = int(at * SR)
        L = int(0.03 * SR)
        burst = rng.normal(0, 1, L).astype(np.float32) * np.exp(-np.arange(L) / (0.004 * SR))
        y[i : i + L] += amp * burst[: max(0, min(L, n - i))]

    for tk in TAKES:
        click(tk.clap, 0.8)
    for d in DISTRACTORS:
        click(d, 0.7)
    return np.clip(y, -1, 1)


def generate(path: Path, duration: float = DURATION) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    wav = path.with_suffix(".wav")
    a = (_audio(duration) * 32767).astype(np.int16)
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(a.tobytes())

    slates = {tk: np.asarray(render_slate(tk))[:, :, ::-1] for tk in TAKES}  # BGR for rawvideo bgr24
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(wav),
        "-c:v", "libx264", "-preset", "ultrafast", "-g", str(FPS), "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-shortest", str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    n_frames = int(duration * FPS)
    for k in range(n_frames):
        t = k / FPS
        seg = sum(1 for tk in TAKES if tk.clap - 1.0 <= t)
        frame = _background(k, seg)
        for tk in TAKES:
            if tk.clap - 2.5 <= t <= tk.clap + 0.3:
                s = slates[tk]
                sh, sw = s.shape[:2]
                # drift a little so frames differ
                x0 = (W - sw) // 2 + int(10 * np.sin(t * 3))
                y0 = (H - sh) // 2 + int(6 * np.cos(t * 2))
                frame[y0 : y0 + sh, x0 : x0 + sw] = s
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed to encode the synthetic video")
    wav.unlink(missing_ok=True)
    return path


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "synthetic.mp4")
    print(generate(out))
