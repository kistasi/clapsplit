"""Script supervisor's notes: read the handwritten continuity sheets (PDF) and attach
each take's notes to its clip.

The sheets are a printed form, one page per setup ("KÉP/BEÁLLÍTÁS", e.g. 4/1), filled in
by hand (here on an iPad, so the PDF is vector ink plus iOS's handwriting-recognition text
layer). Per page we read:

* header fields: setup, shooting day, date, location, roll, lens, filter, stop, and which
  of INT/EXT, dawn/day/dusk/night and sync/MOS is circled;
* the take table ("Csapó", "Megjegyzés", "Idő"): take number, whether it is circled
  (the take to print), pick-up ("PU"), note, duration as written;
* the boxes at the bottom: picture notes ("KÉP"), sound ("HANG"), remarks ("Megjegyzés").

Sources, best first: take numbers come from the PDF's text layer (recognised from the
pen strokes, much better on lone digits than OCR of the rendered page) and are repaired
using the running take sequence; notes and header values come from OCR of each cell
(Apple Vision), falling back to the text layer. Every take row is also saved as an image,
so the report can show the scripter's own handwriting next to what was read.

Takes are matched to clips by take number (numbered through the whole shoot), preferring
the clip whose slate scene equals the sheet's setup.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from clapsplit.models import Cut, CutList
from clapsplit.ocr import OCRBackend, OCRLine

log = logging.getLogger(__name__)

DPI = 300
SCALE = DPI / 72
JPEG_Q = [int(cv2.IMWRITE_JPEG_QUALITY), 82]
ROW_IMG_WIDTH = 1400
PAGE_IMG_WIDTH = 1240

# header values: printed label -> key. The value is written to the right of the label.
HEADER_LABELS = {
    "Forgatási nap:": "day",
    "Helyszín:": "location",
    "Dátum:": "date",
    "Roll:": "roll",
    "Optika:": "lens",
    "Filter:": "filter",
    "Blende:": "stop",
}
# circled options: key -> {printed label: value}
OPTION_GROUPS = {
    "int_ext": {"KÜLSŐ": "EXT", "BELSŐ": "INT"},
    "time_of_day": {"HAJNAL": "DAWN", "NAPPAL": "DAY", "ALKONY": "DUSK", "ESTE": "NIGHT"},
    "sound": {"NÉMA": "MOS", "HANGOS": "SYNC"},
}

_CIRCLED = {
    **{chr(0x2460 + i): str(i + 1) for i in range(20)},  # ①..⑳
    **{chr(0x3251 + i): str(i + 21) for i in range(15)},  # ㉑..㉟
    **{chr(0x32B1 + i): str(i + 36) for i in range(15)},  # ㊱..㊿
    "⓪": "0",
    **{chr(0x2776 + i): str(i + 1) for i in range(10)},  # ❶..❿
    **{chr(0x24EB + i): str(i + 11) for i in range(10)},  # ⓫..⓴
}
_CIRCLE_MARKS = set("&@©®○◯#")
# handwriting misreads in a cell that should hold a number
_DIGIT_LIKE = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0", "G": "6", "b": "6", "l": "1", "I": "1",
                             "|": "1", "i": "1", "S": "5", "s": "5", "Z": "2", "z": "2", "B": "8", "g": "9",
                             "q": "9", "T": "7", "A": "4"})
_PICKUP = re.compile(r"\bP\s*[UVuvy]\b|\bpu\b|\bpy\b", re.I)


# --------------------------------------------------------------------------- data


@dataclass
class TakeNote:
    take: str | None  # take number, e.g. "24" (None if it could not be read or inferred)
    circled: bool = False  # circled on the sheet: the take to print
    pickup: bool = False  # "PU"
    note: str = ""
    duration: str = ""  # as written, e.g. 1'05"
    duration_s: float | None = None
    row: int = 0  # table row on the page, 1-based
    take_read: str = ""  # what was read in the take cell, before sequence repair
    inferred: bool = False  # take number taken from the sequence, not read
    image: str = ""  # crop of the row(s), relative to the output folder

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TakeNote":
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        if known.get("take") is not None:
            known["take"] = str(known["take"])
        return cls(**known)


@dataclass
class Sheet:
    page: int  # 1-based page in the PDF
    setup: str | None = None  # KÉP/BEÁLLÍTÁS, compared with the slate's scene
    header: dict[str, str] = field(default_factory=dict)  # day, date, location, roll, lens, ...
    picture: str = ""  # KÉP box
    sound_notes: str = ""  # HANG box
    remarks: str = ""  # Megjegyzés box
    image: str = ""  # whole page, relative to the output folder
    takes: list[TakeNote] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["takes"] = [t.to_dict() for t in self.takes]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Sheet":
        return cls(
            page=int(d.get("page", 0)),
            setup=d.get("setup") or None,
            header={str(k): str(v) for k, v in (d.get("header") or {}).items() if v},
            picture=d.get("picture", ""),
            sound_notes=d.get("sound_notes", ""),
            remarks=d.get("remarks", ""),
            image=d.get("image", ""),
            takes=[TakeNote.from_dict(t) for t in d.get("takes", [])],
        )


# --------------------------------------------------------------------------- page geometry


@dataclass
class _Char:
    ch: str
    x0: float
    y0: float
    x1: float
    y1: float
    printed: bool

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


Box = tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels, origin top-left


class _Page:
    """One rendered page with its text layer, in pixel coordinates."""

    def __init__(self, page: Any, number: int) -> None:
        import pypdfium2.raw as pdfium_c

        self.number = number
        bitmap = page.render(scale=SCALE, fill_color=(255, 255, 255, 255))
        self.img = np.ascontiguousarray(bitmap.to_numpy()[:, :, :3][:, :, ::-1])  # BGR
        self.h, self.w = self.img.shape[:2]
        self.gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
        page_h = page.get_height()
        tp = page.get_textpage()
        self._tp = tp
        self._page_h = page_h

        # the form's printed font is whatever font the "Csapó" label uses
        form_font = None
        hit = self._search("Csapó")
        if hit:
            form_font = self._font(pdfium_c, hit[0][0])
        self.chars: list[_Char] = []
        for i in range(tp.count_chars()):
            ch = tp.get_text_range(i, 1)
            if not ch or ch.isspace():
                if ch and self.chars:
                    self.chars.append(_Char(" ", *self._px(tp.get_charbox(i)), printed=self.chars[-1].printed))
                continue
            box = self._px(tp.get_charbox(i))
            self.chars.append(_Char(ch, *box, printed=form_font is not None and self._font(pdfium_c, i) == form_font))

    def _px(self, b: tuple[float, float, float, float]) -> Box:
        left, bottom, right, top = b
        return left * SCALE, (self._page_h - top) * SCALE, right * SCALE, (self._page_h - bottom) * SCALE

    def _font(self, pdfium_c: Any, index: int) -> str:
        import ctypes

        buf = ctypes.create_string_buffer(256)
        flags = ctypes.c_int()
        pdfium_c.FPDFText_GetFontInfo(self._tp.raw, index, buf, 256, ctypes.byref(flags))
        return buf.value.decode("utf-8", "replace")

    def _search(self, word: str) -> list[tuple[int, int]]:
        s = self._tp.search(word, match_case=True, match_whole_word=True)
        out = []
        while (m := s.get_next()) is not None:
            out.append(m)
        return out

    def label(self, word: str) -> list[Box]:
        """Pixel boxes of every occurrence of a printed label, top to bottom."""
        out = []
        for idx, cnt in self._search(word):
            boxes = [self._px(self._tp.get_charbox(i)) for i in range(idx, idx + cnt)]
            out.append((min(b[0] for b in boxes), min(b[1] for b in boxes),
                        max(b[2] for b in boxes), max(b[3] for b in boxes)))
        return sorted(out, key=lambda b: b[1])

    def text_in(self, box: Box, handwritten_only: bool = True) -> str:
        x0, y0, x1, y1 = box
        out = "".join(
            c.ch for c in self.chars
            if x0 <= c.cx < x1 and y0 <= c.cy < y1 and not (handwritten_only and c.printed)
        )
        return " ".join(out.split())

    def chars_in(self, box: Box) -> list[_Char]:
        x0, y0, x1, y1 = box
        return [c for c in self.chars if x0 <= c.cx < x1 and y0 <= c.cy < y1 and not c.printed and c.ch != " "]

    def handwriting(self) -> np.ndarray:
        """The page with the printed form (labels and ruling) painted white, so OCR and the
        circle checks see only what was written by hand."""
        img = self.img.copy()
        for c in self.chars:
            if c.printed and c.ch != " ":
                cv2.rectangle(img, (int(c.x0) - 2, int(c.y0) - 2), (int(c.x1) + 2, int(c.y1) + 2), (255, 255, 255), -1)
        ink = ((self.gray < 170) * 255).astype(np.uint8)
        span = int(min(self.w, self.h) * 0.08)
        ruling = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (span, 1)))
        ruling |= cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, span)))
        img[cv2.dilate(ruling, np.ones((3, 3), np.uint8)) > 0] = 255
        # bridge the gaps this leaves in strokes that crossed a line
        closed = cv2.morphologyEx(img, cv2.MORPH_ERODE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
        gap = cv2.dilate(ruling, np.ones((3, 3), np.uint8)) > 0
        img[gap] = closed[gap]
        return img


def _line_positions(mask: np.ndarray, axis: int, min_cover: float) -> list[int]:
    """Centres of straight lines in a binary mask: rows (axis=1) or columns (axis=0) whose
    ink covers at least `min_cover` of the mask's extent."""
    cover = mask.sum(axis=axis) / 255
    extent = mask.shape[axis]
    hits = np.where(cover >= extent * min_cover)[0]
    groups: list[list[int]] = []
    for v in hits:
        if groups and v - groups[-1][-1] <= 4:
            groups[-1].append(int(v))
        else:
            groups.append([int(v)])
    return [int(round(np.mean(g))) for g in groups]


@dataclass
class _Grid:
    ys: list[int]  # row boundaries of the take table (first = below the header row)
    xs: list[int]  # column boundaries: left, |take|note|time|, right


def _find_grid(pg: _Page, top: float, bottom: float) -> _Grid | None:
    """Row and column lines of the take table between the header labels and the KÉP box."""
    ink = ((pg.gray < 160) * 255).astype(np.uint8)
    y0, y1 = int(top), int(bottom)
    band = ink[y0:y1]
    if band.size == 0:
        return None
    w = pg.w
    horiz = cv2.morphologyEx(band, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (int(w * 0.4), 1)))
    ys = [y0 + y for y in _line_positions(horiz, axis=1, min_cover=0.6)]
    vert = cv2.morphologyEx(band, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, int(band.shape[0] * 0.5)))))
    xs = _line_positions(vert, axis=0, min_cover=0.6)
    if len(ys) < 3 or len(xs) < 4:
        return None
    if len(xs) > 4:  # keep the outer frame and the two inner lines closest to the labels' columns
        xs = [xs[0], *sorted(xs[1:-1], key=lambda x: x)[:2], xs[-1]]
    return _Grid(ys=ys, xs=xs)


# --------------------------------------------------------------------------- reading helpers


def _ocr_lines(ocr: OCRBackend | None, img: np.ndarray, box: Box) -> list[tuple[float, float, str]]:
    """OCR a region; returns (cx, cy, text) in page pixels."""
    if ocr is None:
        return []
    x0, y0, x1, y1 = (int(max(0, v)) for v in box)
    x1, y1 = min(x1, img.shape[1]), min(y1, img.shape[0])
    if x1 - x0 < 8 or y1 - y0 < 8:
        return []
    crop = img[y0:y1, x0:x1]
    pad = 24
    crop = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    try:
        lines: list[OCRLine] = ocr.recognize(crop)
    except Exception as e:  # noqa: BLE001  (an OCR failure must not stop the whole run)
        log.debug("OCR failed: %s", e)
        return []
    ch, cw = crop.shape[:2]
    return [(x0 - pad + ln.cx * cw, y0 - pad + ln.cy * ch, ln.text.strip()) for ln in lines if ln.text.strip()]


_CYRILLIC = str.maketrans({"А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P",
                           "С": "C", "Т": "T", "Х": "X", "а": "a", "е": "e", "о": "o", "р": "p", "с": "c",
                           "у": "y", "х": "x", "Л": "1", "л": "1", "п": "n", "к": "k", "и": "u", "ь": "b",
                           "г": "r", "з": "3", "Ф": "Ø", "ф": "Ø"})


# OCR without a Hungarian model: map stray accents to Hungarian ones, drop the rest
_ACCENTS = str.maketrans({"à": "á", "è": "é", "ì": "í", "ò": "ó", "ù": "ú", "â": "á", "ê": "é", "î": "í",
                          "ô": "ő", "õ": "ő", "û": "ű", "ũ": "ű", "À": "Á", "È": "É", "Ò": "Ó", "Ù": "Ú",
                          "Ô": "Ő", "Õ": "Ő", "Û": "Ű", "ø": "Ø", "⌀": "Ø"})
_KEEP = set("áéíóöőúüűÁÉÍÓÖŐÚÜŰäÄØ→←↑↓…–—“”„’×")


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text.translate(_CYRILLIC)).translate(_ACCENTS)
    text = "".join(c for c in text if c.isascii() or c in _KEEP)
    return " ".join(text.split()).strip(" ,;")


def _join(parts: list[str]) -> str:
    return _clean(" ".join(p for p in parts if p))


def _strip_label(text: str, label: str) -> str:
    """Drop a printed label OCR may have glued to the front of a value ("Roll: A101")."""
    t = text.strip()
    head = label.rstrip(":").lower()
    m = re.match(r"^\s*([^\s:]+)\s*:\s*", t)
    if m and _similar(m.group(1).lower(), head):
        return t[m.end():]
    return t


def _similar(a: str, b: str) -> bool:
    from rapidfuzz import fuzz

    return fuzz.ratio(_ascii(a), _ascii(b)) >= 60


def _ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def parse_take_cell(text: str) -> tuple[str | None, bool, bool, bool]:
    """(number, reliable, circled, pickup) from what was read in a take cell.

    Circled numbers come through as one glyph (⑦) or as a stray mark (&); the digits inside
    such glyphs are often wrong, so those numbers are marked unreliable.
    """
    t = text.strip()
    pickup = bool(_PICKUP.search(t))
    if pickup:
        t = _PICKUP.sub(" ", t)
    circled = any(c in _CIRCLED or c in _CIRCLE_MARKS for c in t) or bool(re.search(r"\(\s*\d+\s*\)?|\d+\s*\)", t))
    glyph = "".join(_CIRCLED[c] for c in t if c in _CIRCLED)
    if glyph:
        return glyph, False, True, pickup
    core = re.sub(r"[\s().,'\"&@©®○◯-]", "", t)
    if not core:
        return None, False, circled, pickup
    if core.isdigit():
        return str(int(core)), True, circled, pickup
    # mostly digits with a few look-alike letters: "2 O" -> 20, "Go" -> 60
    digits = sum(c.isdigit() for c in core)
    mapped = core.translate(_DIGIT_LIKE)
    if mapped.isdigit() and len(core) <= 3 and (digits >= 1 or (len(core) <= 2 and set(core) <= set("GOoIl|SZB"))):
        return str(int(mapped)), digits >= len(core) - 1 and len(core) > 1, circled, pickup
    return None, False, circled, pickup


def parse_duration(text: str) -> tuple[str, float | None]:
    """(normalised, seconds) for a take duration as written: 35", 1'05", 3'12", ~2', 4 42.

    Handwritten quote marks are often read as 1, i or another digit ("35\"" -> "351");
    unparseable text comes back cleaned, with seconds None.
    """
    t = _clean(text)
    if not t or not re.search(r"\d", t):
        return "", None
    m = re.search(r"(\d)\s*(?:['’′`]\s*|\s+)(\d{2})(?!\d)", t)  # 1'05, 4 ' 34, 4 42
    if m and int(m.group(2)) < 60:
        secs = int(m.group(1)) * 60 + int(m.group(2))
        return _fmt_duration(secs), float(secs)
    m = re.search(r"(\d{1,2})\s*['’′`](?!\s*\d)", t)  # ~2' (minutes), but 50' is 50"
    if m:
        v = int(m.group(1))
        secs = v * 60 if v < 10 else v
        return _fmt_duration(secs), float(secs)
    m = re.search(r"\d+", t)
    if m and not re.search(r"['’′`]", t):
        digits = m.group(0)
        v = int(digits[:2]) if len(digits) >= 3 else int(digits)  # 351 -> 35, 2511 -> 25
        if v < 60:
            return _fmt_duration(v), float(v)
    return t, None


def _fmt_duration(secs: int) -> str:
    return f"{secs // 60}'{secs % 60:02d}\"" if secs >= 60 else f'{secs}"'


def looks_like_duration(text: str) -> bool:
    t = text.strip()
    if not t:
        return False
    letters = sum(c.isascii() and c.isalpha() for c in t)
    return bool(re.search(r"\d", t)) and letters <= 2 and len(t) <= 16


def _is_word(text: str) -> bool:
    return sum(c.isalpha() for c in text) >= 3


def _ring_ink(ink: np.ndarray, box: Box) -> float:
    """Share of ink in a ring around a printed label: high when the label is circled."""
    x0, y0, x1, y1 = box
    h = y1 - y0
    m_in, m_out = 0.25 * h, 1.0 * h
    ox0, oy0, ox1, oy1 = int(x0 - m_out), int(y0 - m_out * 0.8), int(x1 + m_out), int(y1 + m_out * 0.8)
    ix0, iy0, ix1, iy1 = int(x0 - m_in), int(y0 - m_in), int(x1 + m_in), int(y1 + m_in)
    outer = ink[max(0, oy0):oy1, max(0, ox0):ox1].astype(np.float32)
    total = outer.sum()
    inner = ink[max(0, iy0):iy1, max(0, ix0):ix1].astype(np.float32).sum()
    area = max(1, outer.size - max(0, (iy1 - iy0) * (ix1 - ix0)))
    return float((total - inner) / 255 / area)


CIRCLE_BINS = 32
CIRCLE_MIN_BINS = 27  # directions around the number that must hit a stroke


def _take_column(pg: _Page, clean: np.ndarray, x0: int, x1: int, ys: list[int]) -> tuple[list[int], set[int]]:
    """Ink of digit-sized strokes per row in the take column, and the rows whose number is
    circled.

    Ink is counted per connected stroke, in the row its centre falls in; pieces of a circle
    count for the circled row, and tall strokes (arrows pointing at the row above) not at all,
    so neither is mistaken for a number written in the next row. A number is circled
    when strokes surround it: looking out from the centre of the row's ink, nearly every
    direction meets ink between half a row and a row away. (Circles are often drawn in
    pieces or crossing the ruling, so looking for one closed ring is not reliable.)
    """
    rh = int(np.median(np.diff(ys)))
    ya, yb = max(0, ys[0] - rh), min(pg.h, ys[-1] + rh)
    xa, xb = max(0, x0 - rh // 2), x1 - 4
    gray = cv2.cvtColor(clean[ya:yb, xa:xb], cv2.COLOR_BGR2GRAY)
    ink = ((gray < 170) * 255).astype(np.uint8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))

    bounds = [y - ya for y in ys]
    yy, xx = np.nonzero(ink)
    circled: dict[int, tuple[float, float]] = {}  # row -> centre of the circle
    for r, (a, b) in enumerate(zip(bounds, bounds[1:])):
        own = (yy >= a) & (yy < b)
        if own.sum() < 100:
            continue
        cx, cy = xx[own].mean(), yy[own].mean()
        dist = np.hypot(xx - cx, yy - cy) / rh
        ring = (dist >= 0.5) & (dist <= 1.0)
        angles = np.arctan2(yy[ring] - cy, xx[ring] - cx)
        bins = ((angles + np.pi) / (2 * np.pi) * CIRCLE_BINS).astype(int) % CIRCLE_BINS
        if len(set(bins.tolist())) >= CIRCLE_MIN_BINS:
            circled[r] = (cx, cy)

    # digit-sized strokes per row; pieces of a circle count for the circled row
    n, _, stats, cents = cv2.connectedComponentsWithStats(ink, connectivity=8)
    digit_rows = [0] * (len(ys) - 1)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 25:
            continue
        r = int(np.searchsorted(bounds, cents[i][1])) - 1
        near = [c for c, (cx, cy) in circled.items() if np.hypot(cents[i][0] - cx, cents[i][1] - cy) <= 1.0 * rh]
        if near:
            r = near[0]
        if not 0 <= r < len(digit_rows):
            continue
        a, b = bounds[r], bounds[r + 1]
        overlap = max(0, min(y + h, b + rh * 0.3) - max(y, a - rh * 0.3)) / max(1, h)
        if r in circled or (0.3 * rh <= h <= 1.05 * rh and w <= 1.5 * rh and overlap >= 0.7):
            digit_rows[r] += int(area)
    ink_rows = digit_rows
    return ink_rows, set(circled)


def _row_image(pg: _Page, hand: np.ndarray, xs: list[int], a: int, b: int) -> np.ndarray:
    """The handwritten row(s) of one take, compacted: the take and note columns up to where the
    writing ends, then the time column (and anything written right of it), so the strip stays
    short enough to read at thumbnail size."""
    def ink_end(x0: int, x1: int) -> int:
        cols = np.where((hand[a:b, x0:x1] < 140).sum(axis=0) > 0)[0]
        return x0 + int(cols[-1]) + 1 if cols.size else x0

    pad = 24
    left = pg.img[a:b, max(0, xs[0] - pad):min(xs[2], max(xs[1] + 3 * pad, ink_end(xs[1], xs[2]) + pad))]
    t_end = ink_end(xs[2], pg.w)
    parts = [left]
    if t_end > xs[2]:
        sep = np.full((b - a, 6, 3), 200, np.uint8)
        parts += [sep, pg.img[a:b, xs[2]:min(pg.w, t_end + pad)]]
    img = np.hstack(parts)
    if img.shape[1] > ROW_IMG_WIDTH:
        f = ROW_IMG_WIDTH / img.shape[1]
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return img


def _save(img: np.ndarray, path: Path, width: int) -> None:
    if img.shape[1] > width:
        f = width / img.shape[1]
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), img, JPEG_Q)


# --------------------------------------------------------------------------- page reader


@dataclass
class _Row:
    index: int  # 0-based table row
    y0: int
    y1: int
    take_text: str = ""  # text layer, take column
    take_ocr: str = ""  # OCR, take column
    note: str = ""
    time: str = ""
    take_ink: int = 0


def read_sheet(pg: _Page, ocr: OCRBackend | None, assets_dir: Path, rel: str) -> Sheet | None:
    csapo, ido = pg.label("Csapó"), pg.label("Idő")
    if not csapo or not ido:
        log.info("page %d: no take table (no 'Csapó'/'Idő' labels), skipped", pg.number)
        return None
    hdr = csapo[0]
    kep = [b for b in pg.label("KÉP") if b[1] > hdr[3]]
    bottom = kep[0][1] - 6 if kep else pg.h * 0.68
    grid = _find_grid(pg, hdr[1] - 8, bottom)
    if grid is None:
        log.warning("page %d: could not find the take table's ruling, skipped", pg.number)
        return None
    xs, ys = grid.xs, grid.ys
    clean = pg.handwriting()
    sheet = Sheet(page=pg.number)

    # ---- header
    setup_lbl = pg.label("KÉP/BEÁLLÍTÁS:")
    if setup_lbl:
        b = setup_lbl[0]
        nema = pg.label("NÉMA")
        y_end = nema[0][1] - 20 if nema else b[3] + (hdr[1] - b[3]) * 0.55
        box = (b[0] - 0.25 * (b[2] - b[0]), b[3] + 4, xs[-1] - 6, y_end)
        sheet.setup = _read_setup(pg.text_in(box), _join([t for _, _, t in _ocr_lines(ocr, clean, box)]))
    for lbl, key in HEADER_LABELS.items():
        found = pg.label(lbl)
        if not found:
            continue
        b = found[0]
        h = b[3] - b[1]
        right = _header_value_right(pg, b, xs[-1])
        box = (b[2] + 2, b[1] - 1.1 * h, right, b[3] + 0.9 * h)
        if key == "day":
            box = (b[2] + 2, b[1] - 1.6 * h, right, b[3] + 1.2 * h)
        if key == "stop":  # Blende: written over two lines
            box = (b[2] + 2, b[1] - 1.6 * h, right, b[3] + 0.9 * h)
        texts = [t for _, _, t in sorted(_ocr_lines(ocr, clean, box), key=lambda r: (round(r[1] / 40), r[0]))]
        value = _clean(_strip_label(_join(texts), lbl)) or _clean(pg.text_in(box))
        if key == "day":
            value = _read_day(value)
        elif key == "lens":
            m = re.search(r"\d{2,3}(?:\s*mm)?(?:\s*T\s*\d(?:[.,]\d)?)?", value)
            value = m.group(0) if m else value
        elif key == "date":
            value = _read_date(value)
        if value and not re.fullmatch(r"[-—–_~>→. ]+", value):
            sheet.header[key] = value
    ink = ((cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY) < 160) * 255).astype(np.uint8)
    for key, options in OPTION_GROUPS.items():
        scores = {}
        for lbl, value in options.items():
            found = [b for b in pg.label(lbl) if b[1] < hdr[1]]
            if found:
                scores[value] = _ring_ink(ink, found[0])
        if scores:
            best = max(scores, key=scores.get)
            rest = [v for k, v in scores.items() if k != best]
            if scores[best] >= 0.02 and (not rest or scores[best] >= 1.8 * max(rest)):
                sheet.header[key] = best

    # ---- take table
    rows: list[_Row] = []
    take_col = (xs[0] - 10, xs[1])
    ink_rows, circled_rows = _take_column(pg, clean, xs[0], xs[1], ys)
    clean_gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
    rh = int(np.median(np.diff(ys)))
    for i, (a, b) in enumerate(zip(ys, ys[1:])):
        r = _Row(index=i, y0=a, y1=b, take_ink=ink_rows[i])
        r.take_text = pg.text_in((take_col[0], a, take_col[1], b))
        if int((clean_gray[a:b, take_col[0]:pg.w - 10] < 140).sum()) > 120:
            # one OCR pass per written row (whole columns at once lose lines), split by column
            lines = _ocr_lines(ocr, clean, (take_col[0], a - 0.35 * rh, pg.w - 10, b + 0.35 * rh))
            mine = sorted((ln for ln in lines if a <= ln[1] < b), key=lambda ln: ln[0])
            r.take_ocr = _join([t for cx, _, t in mine if cx < xs[1]])
            r.note = _join([t for cx, _, t in mine if xs[1] <= cx < xs[2]])
            r.time = _join([t for cx, _, t in mine if cx >= xs[2]])
        r.note = r.note or pg.text_in((xs[1], a, xs[2], b))
        if not looks_like_duration(r.time):
            r.time = pg.text_in((xs[2], a, pg.w, b)) if looks_like_duration(pg.text_in((xs[2], a, pg.w, b))) else r.time
        r.time = r.time or pg.text_in((xs[2], a, pg.w, b))
        rows.append(r)

    current: TakeNote | None = None
    current_rows: list[_Row] = []
    gap = 0  # empty rows since the last written one
    takes: list[tuple[TakeNote, list[_Row]]] = []
    for r in rows:
        source = r.take_text or r.take_ocr
        number, reliable, circled, pickup = parse_take_cell(r.take_text)
        if number is None and r.take_ocr:
            n2, rel2, c2, p2 = parse_take_cell(r.take_ocr)
            number, reliable = n2, rel2 and number is None
            circled, pickup = circled or c2, pickup or p2
        dur_text = r.time if looks_like_duration(r.time) else ""
        extra_note = "" if dur_text else r.time
        has_ink = r.take_ink > (150 if source.strip() else 600)
        word_in_take_col = _is_word(source) and number is None
        is_take = number is not None or (
            not word_in_take_col and (has_ink and not _only_arrows(source) or bool(dur_text))
        ) or (bool(dur_text) and not word_in_take_col)
        if not is_take:
            if not (r.note or source or extra_note or r.take_ink):
                gap += 1
                continue
            if current is not None and gap <= 1:  # more than one empty row ends the take above
                cont = _join([source if word_in_take_col or _only_arrows(source) else "", r.note, extra_note])
                cont = cont.lstrip("↑↓←→ ").strip()
                if cont:
                    current.note = _join([current.note, cont])
                current_rows.append(r)
            gap = 0
            continue
        gap = 0
        current = TakeNote(take=number, pickup=pickup, row=r.index + 1, take_read=source,
                           inferred=not reliable)
        current.circled = circled or r.index in circled_rows
        current.note = _join([r.note, extra_note])
        if pickup:
            current.note = re.sub(r"^\W*P\s*[UV]\b\W*", "", current.note)
        current.duration, current.duration_s = parse_duration(dur_text)
        current_rows = [r]
        takes.append((current, current_rows))

    # ---- row images
    for t, trs in takes:
        a = max(0, trs[0].y0 - rh // 3)
        b = min(pg.h, trs[-1].y1 + rh // 3)
        name = f"script_p{pg.number:02d}_r{t.row:02d}.jpg"
        cv2.imwrite(str(assets_dir / name), _row_image(pg, clean_gray, xs, a, b), JPEG_Q)
        t.image = f"{rel}/{name}"
    sheet.takes = [t for t, _ in takes]

    # ---- boxes below the table
    hang = [b for b in pg.label("HANG") if b[1] > hdr[3]]
    megj = [b for b in pg.label("Megjegyzés") if b[1] > hdr[3] + 4 * rh]
    if kep:
        split_x = (hang[0][0] - 10) if hang else pg.w * 0.55
        top = kep[0][1] - 0.6 * rh
        mid = megj[0][1] - 8 if megj else top + 9 * rh
        end = min(pg.h, mid + 5 * rh)
        lower = _ocr_lines(ocr, clean, (0, top, pg.w, end))

        def box_text(x0: float, y0: float, x1: float, y1: float) -> str:
            got = [(cx, cy, t) for cx, cy, t in lower if x0 <= cx < x1 and y0 <= cy < y1]
            got.sort(key=lambda r: (round(r[1] / (rh * 0.6)), r[0]))
            return _join([t for _, _, t in got]) or _clean(pg.text_in((x0, y0, x1, y1)))

        sheet.picture = box_text(0, top, split_x, mid)
        sheet.sound_notes = box_text(split_x, top, pg.w, mid)
        sheet.remarks = box_text(0, mid, pg.w, end)

    name = f"script_p{pg.number:02d}.jpg"
    _save(pg.img, assets_dir / name, PAGE_IMG_WIDTH)
    sheet.image = f"{rel}/{name}"
    return sheet


def _only_arrows(text: str) -> bool:
    t = re.sub(r"[\s\-–—_]", "", text)
    return bool(t) and all(c in "↑↓←→↖↗↘↙⇡⇣|^Ll" for c in t)


def _header_value_right(pg: _Page, label: Box, frame_right: float) -> float:
    """Right edge of a header value: the next printed label on the same line, or the
    column where the KÉP/BEÁLLÍTÁS box starts."""
    cy = (label[1] + label[3]) / 2
    nxt = [c.x0 for c in pg.chars if c.printed and c.ch != " " and c.x0 > label[2] + 20 and abs(c.cy - cy) < 30]
    setup = pg.label("KÉP/BEÁLLÍTÁS:")
    limit = (setup[0][0] - 0.25 * (setup[0][2] - setup[0][0])) if setup else frame_right
    return min([limit, *nxt]) - 6


def _read_date(text: str) -> str:
    """'2026.11.21.' -> '2026-11-21' (the day keeps its last two digits: '2026.11.122' is the 22nd)."""
    m = re.search(r"(20\d\d)\D{1,3}(1[0-2]|0?[1-9])\D{1,3}(\d{1,3})", text.replace(" ", ""))
    if m and 1 <= int(m.group(3)[-2:]) <= 31:
        return f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)[-2:]):02d}"
    return text


def _read_day(text: str) -> str:
    """Shooting day: a number; a lone handwritten 1 is often read as A, I, L or 7."""
    t = re.sub(r"[\s.,:-]", "", text)
    if t.isdigit():
        return str(int(t))
    if len(t) == 1 and t in "AIl|/Λ":
        return "1"
    m = re.search(r"\d+", t)
    return m.group(0) if m else ""


def _read_setup(*texts: str) -> str | None:
    """'4/1', '10/2' from what was read in the KÉP/BEÁLLÍTÁS box (the slash is sometimes lost:
    '10 3')."""
    for t in texts:
        t = _clean(t).translate(str.maketrans({"|": "/", "\\": "/", ")": "/", "l": "1", "I": "1", "O": "0", "o": "0"}))
        m = re.search(r"(\d{1,3})\s*/\s*(\d{1,2})", t) or re.search(r"(?<!\d)(\d{1,3})\s+(\d{1,2})(?!\d)", t)
        if m:
            return f"{int(m.group(1))}/{int(m.group(2))}"
    return None


# --------------------------------------------------------------------------- document


def repair_take_numbers(sheets: list[Sheet]) -> None:
    """Fix misread take numbers using the running sequence (takes are numbered through the
    shoot, one after the other). A number is kept when it continues the sequence, repeats the
    previous take (a take carried over to the next sheet), or is confirmed by the next row;
    otherwise the expected number is used."""
    takes = [t for s in sheets for t in s.takes]
    prev: int | None = None
    for i, t in enumerate(takes):
        cand = int(t.take) if t.take and t.take.isdigit() else None
        nxt = next((int(n.take) for n in takes[i + 1:i + 2] if n.take and n.take.isdigit() and not n.inferred), None)
        if prev is None:
            if cand is None and nxt is not None:
                cand = nxt - 1
            t.take = None if cand is None else str(cand)
            prev = cand
            continue
        expected = prev + 1
        keep = cand is not None and not t.inferred and (
            cand in (expected, prev) or (nxt is not None and nxt == cand + 1 and cand > prev)
        )
        if keep:
            t.take, t.inferred = str(cand), False
        else:
            t.inferred = cand != expected
            t.take = str(expected)
            cand = expected
        prev = cand


def read_script(pdf: Path, ocr: OCRBackend | None, assets_dir: Path, progress: bool = False) -> list[Sheet]:
    """Read every continuity sheet in the PDF; images go to `assets_dir`."""
    import pypdfium2 as pdfium
    from tqdm import tqdm

    assets_dir.mkdir(parents=True, exist_ok=True)
    doc = pdfium.PdfDocument(str(pdf))
    sheets: list[Sheet] = []
    try:
        for i in tqdm(range(len(doc)), desc="reading script", unit="page", disable=not progress, leave=False):
            pg = _Page(doc[i], i + 1)
            sheet = read_sheet(pg, ocr, assets_dir, assets_dir.name)
            if sheet is not None:
                sheets.append(sheet)
    finally:
        doc.close()
    repair_take_numbers(sheets)
    for s in sheets:
        log.info("page %2d  setup %-5s takes %s", s.page, s.setup or "?",
                 " ".join(f"{t.take or '?'}{'*' if t.circled else ''}{'~' if t.inferred else ''}" for t in s.takes))
    return sheets


# --------------------------------------------------------------------------- matching


def _take_number(value: str | None) -> str | None:
    """'80B' -> '80', '07' -> '7'."""
    m = re.match(r"\s*0*(\d+)", value or "")
    return (m.group(1) or "0") if m else None


def _scene_key(value: str | None) -> str | None:
    if not value:
        return None
    m = re.match(r"\s*0*(\d+)\s*[/\-._ ]\s*0*(\d+)", value)
    return f"{m.group(1)}/{m.group(2)}" if m else value.strip().upper()


@dataclass
class MatchSummary:
    sheets: int
    takes: int
    matched_clips: int
    clips_without_notes: list[int]  # clip indices
    takes_without_clip: list[str]  # "setup take" of notes no clip was found for


def assign_notes(cutlist: CutList) -> MatchSummary:
    """Attach the stored sheets' take notes to the clips (Cut.script). Recomputed from scratch,
    so it can run again after scene/take values are corrected."""
    cuts = [c for c in cutlist.cuts if not c.skip]
    for c in cutlist.cuts:
        c.script = None
    data = cutlist.script or {}
    sheets = [Sheet.from_dict(s) for s in data.get("sheets", [])]
    entries = [(s, t) for s in sheets for t in s.takes if t.take]

    by_take: dict[str, list[tuple[Sheet, TakeNote]]] = {}
    for s, t in entries:
        by_take.setdefault(t.take or "", []).append((s, t))

    used: set[int] = set()
    # exact (setup == scene) matches first, then take number only
    for exact in (True, False):
        for c in cuts:
            if c.script is not None:
                continue
            tk = _take_number(c.field("take"))
            if tk is None:
                continue
            scene = _scene_key(c.field("scene"))
            cands = [(s, t) for s, t in by_take.get(tk, [])
                     if (_scene_key(s.setup) == scene) == exact and id(t) not in used]
            if not exact:
                # a note whose own setup matched another clip is not reused for a different scene
                cands = [(s, t) for s, t in cands if id(t) not in used]
                if any(_scene_key(s.setup) == scene for s, t in by_take.get(tk, [])):
                    cands = []
            if not cands:
                continue
            s, t = cands[0]
            c.script = _script_for_cut(s, t, exact)
            used.add(id(t))

    missing = [f"{s.setup or '?'} T{t.take}" for s, t in entries if id(t) not in used]
    return MatchSummary(
        sheets=len(sheets),
        takes=len(entries),
        matched_clips=sum(1 for c in cuts if c.script),
        clips_without_notes=[c.index for c in cuts if not c.script],
        takes_without_clip=missing,
    )


def _script_for_cut(s: Sheet, t: TakeNote, exact: bool) -> dict[str, Any]:
    return {
        "page": s.page,
        "setup": s.setup,
        "take": t.take,
        "circled": t.circled,
        "pickup": t.pickup,
        "note": t.note,
        "duration": t.duration,
        "duration_s": t.duration_s,
        "image": t.image,
        "page_image": s.image,
        "scene_matches": exact,
        "sheet": {
            **s.header,
            "picture": s.picture,
            "sound_notes": s.sound_notes,
            "remarks": s.remarks,
        },
    }


def store_sheets(cutlist: CutList, sheets: list[Sheet], pdf: Path) -> None:
    cutlist.script = {
        "source": pdf.name,
        "read": datetime.now().isoformat(timespec="seconds"),
        "sheets": [s.to_dict() for s in sheets],
    }


def apply_script(cutlist: CutList, pdf: Path, ocr: OCRBackend | None, assets_dir: Path, progress: bool) -> MatchSummary:
    """Read the PDF, store its sheets in the cut list and attach the notes to the clips."""
    if not pdf.is_file():
        raise FileNotFoundError(f"script notes not found: {pdf}")
    sheets = read_script(pdf, ocr, assets_dir, progress)
    if not sheets:
        raise ValueError(f"{pdf}: no continuity sheets found (expected the 'Csapó / Megjegyzés / Idő' form)")
    store_sheets(cutlist, sheets, pdf)
    summary = assign_notes(cutlist)
    log_summary(summary)
    return summary


def log_summary(s: MatchSummary) -> None:
    log.info("script: %d sheets, %d takes; notes attached to %d clips", s.sheets, s.takes, s.matched_clips)
    if s.clips_without_notes:
        log.info("clips without notes: %s", " ".join(f"#{i}" for i in s.clips_without_notes))
    if s.takes_without_clip:
        log.info("notes without a clip: %s", ", ".join(s.takes_without_clip))


# --------------------------------------------------------------------------- command line


def build_parser() -> "argparse.ArgumentParser":
    import argparse

    p = argparse.ArgumentParser(
        prog="clapsplit notes",
        description="Read the script supervisor's notes (PDF of continuity sheets) and attach them to "
                    "the clips of an output folder. Without a PDF, the notes already stored in cuts.json "
                    "are matched to the clips again (after correcting scene/take values by hand).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("folder", type=Path, help="output folder with cuts.json")
    p.add_argument("pdf", nargs="?", type=Path, help="the script notes PDF")
    p.add_argument("--ocr", choices=["auto", "vision", "paddle", "easyocr", "none"], default="auto",
                   help="OCR backend for the handwriting; 'none' uses only the PDF's own text layer")
    p.add_argument("--ocr-lang", default=DEFAULT_OCR_LANGS, help="comma-separated OCR language hints")
    p.add_argument("--source", type=Path, help="source video, if it has moved since the run")
    p.add_argument("--no-progress", action="store_true", help="hide progress bars")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return p


# Apple Vision has no Hungarian model; these cover its accented letters best
DEFAULT_OCR_LANGS = "de-DE,cs-CZ,en-US"


def get_ocr(name: str, langs: str | None) -> OCRBackend | None:
    from clapsplit.ocr import get_backend

    languages = [x.strip() for x in langs.split(",") if x.strip()] if langs else None
    try:
        return get_backend(name, languages)
    except (ValueError, RuntimeError) as e:
        if name != "auto":
            raise
        log.warning("no OCR backend (%s): reading the PDF's text layer only", e)
        return None


def main(argv: list[str]) -> int:
    from clapsplit.ffmpeg_utils import FFmpegError
    from clapsplit.serve import Project

    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    for noisy in ("PIL", "numba"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    try:
        project = Project(args.folder.resolve(), args.source)
        if args.pdf is not None:
            ocr = get_ocr(args.ocr, args.ocr_lang)
            log.info("reading %s (OCR: %s)", args.pdf, getattr(ocr, "name", "none"))
            apply_script(project.cutlist, args.pdf, ocr, project.outdir / "assets", not args.no_progress)
        elif project.cutlist.script:
            log_summary(assign_notes(project.cutlist))
        else:
            raise ValueError("no script notes in cuts.json yet: give the PDF")
        project.save()
    except (FFmpegError, OSError, ValueError, RuntimeError) as e:
        log.error("error: %s", e)
        return 1
    log.info("updated %s. Review it with: clapsplit serve %s", project.json_path, project.outdir)
    return 0
