"""Stage 3a: OCR backends and slate image preparation.

`OCRBackend` hides the engine. On macOS the default is Apple Vision (through
`ocrmac`, runs on the Neural Engine and needs no model download); elsewhere
PaddleOCR is tried first, then EasyOCR.

All backends return `OCRLine`s with boxes normalised to the image, origin top-left.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class OCRLine:
    text: str
    conf: float
    box: tuple[float, float, float, float]  # x, y, w, h normalised, origin top-left

    @property
    def cx(self) -> float:
        return self.box[0] + self.box[2] / 2

    @property
    def cy(self) -> float:
        return self.box[1] + self.box[3] / 2


@runtime_checkable
class OCRBackend(Protocol):
    name: str

    def recognize(self, image_bgr: np.ndarray) -> list[OCRLine]: ...


# --------------------------------------------------------------------------- backends


class AppleVisionOCR:
    """Apple Vision text recognition via ocrmac (macOS only)."""

    name = "vision"

    def __init__(self, languages: list[str] | None = None, level: str = "accurate") -> None:
        from ocrmac import ocrmac  # noqa: F401  (import check)

        self._ocrmac = ocrmac
        self.languages = languages
        self.level = level

    def recognize(self, image_bgr: np.ndarray) -> list[OCRLine]:
        from PIL import Image

        img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        res = self._ocrmac.OCR(
            img, recognition_level=self.level, language_preference=self.languages
        ).recognize()
        out = []
        for text, conf, (x, y, w, h) in res:
            # Vision boxes are bottom-left origin
            out.append(OCRLine(text=text, conf=float(conf), box=(x, 1.0 - y - h, w, h)))
        return out


class PaddleOCRBackend:
    name = "paddle"

    def __init__(self, languages: list[str] | None = None) -> None:
        from paddleocr import PaddleOCR  # type: ignore[import-not-found]

        lang = (languages or ["en"])[0].split("-")[0]
        self._ocr = PaddleOCR(use_angle_cls=True, lang=lang, show_log=False)

    def recognize(self, image_bgr: np.ndarray) -> list[OCRLine]:  # pragma: no cover
        h, w = image_bgr.shape[:2]
        res = self._ocr.ocr(image_bgr, cls=True) or []
        out = []
        for page in res:
            for quad, (text, conf) in page or []:
                xs = [p[0] for p in quad]
                ys = [p[1] for p in quad]
                out.append(
                    OCRLine(
                        text=text,
                        conf=float(conf),
                        box=(min(xs) / w, min(ys) / h, (max(xs) - min(xs)) / w, (max(ys) - min(ys)) / h),
                    )
                )
        return out


class EasyOCRBackend:
    name = "easyocr"

    def __init__(self, languages: list[str] | None = None) -> None:
        import easyocr  # type: ignore[import-not-found]

        from clapsplit.slate_detect import torch_device

        langs = [l.split("-")[0] for l in (languages or ["en"])]
        self._reader = easyocr.Reader(langs, gpu=torch_device() != "cpu", verbose=False)

    def recognize(self, image_bgr: np.ndarray) -> list[OCRLine]:  # pragma: no cover
        h, w = image_bgr.shape[:2]
        out = []
        for quad, text, conf in self._reader.readtext(image_bgr):
            xs = [p[0] for p in quad]
            ys = [p[1] for p in quad]
            out.append(
                OCRLine(
                    text=text,
                    conf=float(conf),
                    box=(min(xs) / w, min(ys) / h, (max(xs) - min(xs)) / w, (max(ys) - min(ys)) / h),
                )
            )
        return out


def get_backend(name: str = "auto", languages: list[str] | None = None) -> OCRBackend | None:
    """Return the requested backend; 'auto' tries Vision (macOS), Paddle, EasyOCR.

    Returns None for 'none' or when nothing is installed under 'auto'.
    """
    if name == "none":
        return None
    order = {
        "auto": (["vision"] if sys.platform == "darwin" else []) + ["paddle", "easyocr"],
        "vision": ["vision"],
        "paddle": ["paddle"],
        "easyocr": ["easyocr"],
    }.get(name)
    if order is None:
        raise ValueError(f"unknown OCR backend {name!r}")
    errors = []
    for n in order:
        try:
            if n == "vision":
                return AppleVisionOCR(languages)
            if n == "paddle":
                return PaddleOCRBackend(languages)
            if n == "easyocr":
                return EasyOCRBackend(languages)
        except Exception as e:  # ImportError, or engine init failure
            errors.append(f"{n}: {e}")
            log.debug("OCR backend %s unavailable: %s", n, e)
    if name == "auto":
        log.warning("no OCR backend available (%s); slate text will not be read", "; ".join(errors))
        return None
    raise RuntimeError(f"OCR backend {name!r} unavailable: {'; '.join(errors)}")


# --------------------------------------------------------------------------- image prep


def sharpness(gray: np.ndarray) -> float:
    """Variance of the Laplacian: higher = sharper."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def estimate_skew(gray: np.ndarray) -> float:
    """Dominant near-horizontal line angle in degrees (slate grid lines, label rows)."""
    edges = cv2.Canny(gray, 60, 160)
    min_len = max(20, gray.shape[1] // 5)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=60, minLineLength=min_len, maxLineGap=8)
    if lines is None:
        return 0.0
    angles, weights = [], []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if a > 90:
            a -= 180
        elif a < -90:
            a += 180
        if abs(a) <= 25:
            angles.append(a)
            weights.append(np.hypot(x2 - x1, y2 - y1))
    if not angles:
        return 0.0
    order = np.argsort(angles)
    a = np.asarray(angles)[order]
    w = np.cumsum(np.asarray(weights)[order])
    return float(a[np.searchsorted(w, w[-1] / 2)])  # weighted median


def rotate(img: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 0.5:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def enhance(img_bgr: np.ndarray) -> np.ndarray:
    """Local contrast boost (CLAHE on lightness) plus mild unsharp mask."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l)
    out = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(out, (0, 0), 2.0)
    return cv2.addWeighted(out, 1.5, blur, -0.5, 0)


def prepare_crop(
    frame_bgr: np.ndarray, box: tuple[int, int, int, int], min_width: int = 1200
) -> tuple[np.ndarray, np.ndarray, float]:
    """Crop the slate, deskew, upscale small crops, raise contrast.

    Returns (plain_crop, ocr_ready_crop, skew_degrees).
    """
    x0, y0, x1, y1 = box
    crop = frame_bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return crop, crop, 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    skew = estimate_skew(gray)
    rot = rotate(crop, skew)
    if rot.shape[1] < min_width:
        f = min_width / rot.shape[1]
        rot = cv2.resize(rot, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    return crop, enhance(rot), skew


def read_cell(
    backend: OCRBackend, image_bgr: np.ndarray, label_box: tuple[float, float, float, float]
) -> list[OCRLine]:
    """OCR the box under a label (ROLL / SCENE / TAKE) on its own.

    Engines like Apple Vision sometimes drop handwritten numbers in a busy
    image. Cropped to the cell and padded, they often read. Tries a few
    variants and returns the first non-empty result. An isolated single
    handwritten digit can still fail; the burn-in fallback covers those.
    """
    h, w = image_bgr.shape[:2]
    x0, y0, x1, y1 = label_box
    lw, lh = x1 - x0, y1 - y0
    cx = (x0 + x1) / 2
    half = max(1.0 * lw, 2.0 * lh)
    cell = image_bgr[
        int(max(0.0, y1 + 0.1 * lh) * h) : int(min(1.0, y1 + 3.5 * lh) * h),
        int(max(0.0, cx - half) * w) : int(min(1.0, cx + half) * w),
    ]
    if cell.size == 0:
        return []
    pad = max(40, cell.shape[0] // 2)
    colour = cv2.copyMakeBorder(cell, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.cvtColor(
        cv2.copyMakeBorder(bw, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255), cv2.COLOR_GRAY2BGR
    )
    # colour reads best; binarised is a last resort
    for img, scale in ((colour, 0.5), (colour, 1.0), (bw, 1.0), (bw, 0.4)):
        if scale != 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        lines = backend.recognize(img)
        if lines:
            return lines
    return []
