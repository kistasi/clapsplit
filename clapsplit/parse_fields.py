"""Stage 3b: turn OCR lines from a slate into structured fields.

Slates follow a loose layout: some labels sit *above* their value (ROLL /
SCENE / TAKE boxes with a big handwritten number underneath), others sit to the
*left* (PROD., DIRECTOR, CAMERA, DATE). OCR of handwriting and blurred frames
is noisy, so labels are matched with rapidfuzz, values are found by geometry,
then cleaned per field (digit look-alikes, date formats) and scored.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from rapidfuzz import fuzz

from clapsplit.models import FIELD_NAMES, FieldValue
from clapsplit.ocr import OCRLine

LABELS: dict[str, list[str]] = {
    "production": ["PROD", "PRODUCTION", "PRODUKCIO", "TITLE", "PROJECT", "FILM"],
    "director": ["DIRECTOR", "DIR", "DIRECTED", "RENDEZO"],
    "camera": ["CAMERA", "CAM", "CAMERAMAN", "DOP", "DP", "CINEMATOGRAPHER", "OPERATOR", "OPERATOR"],
    "roll": ["ROLL", "REEL", "MAG", "CARD"],
    "scene": ["SCENE", "SC", "SCN", "JELENET"],
    "take": ["TAKE", "TK", "FELVETEL"],
    "date": ["DATE", "DATUM"],
}
# Words printed on slates that are not one of our fields. They count as slate
# evidence for detection and are never taken as values.
OTHER_SLATE_WORDS = ["DAY", "NIGHT", "INT", "EXT", "MOS", "FILTER", "SOUND", "SHOT", "SLATE", "FPS", "SYNC"]
# Used by the OCR-based detector. SYNC is left out: burned-in clip names often
# end in ".sync".
DETECTION_WORDS = sorted(
    {w for ws in LABELS.values() for w in ws if len(w) >= 4} | {"FILTER", "SOUND", "NIGHT"}
)

# Labels laid out above their value vs to the left of it.
VALUE_BELOW = {"scene", "take", "roll"}


def _norm(s: str) -> str:
    """Uppercase, fold accents, keep A-Z0-9."""
    table = str.maketrans("ÁÉÍÓÖŐÚÜŰáéíóöőúüű", "AEIOOOUUUaeiooouuu")
    return re.sub(r"[^A-Z0-9]", "", s.translate(table).upper())


def match_label(token: str, vocab: dict[str, list[str]] | None = None) -> tuple[str | None, float]:
    """Fuzzy-match a token to a field label. Returns (field, score 0..1)."""
    vocab = vocab or LABELS
    t = _norm(token)
    penalty = 0.0
    if any(c.isdigit() for c in t):
        # "DIRECT0R": digit look-alikes inside a long word; never for short tokens
        alpha = t.translate(str.maketrans("0158", "OISB"))
        if len(t) < 5 or not alpha.isalpha() or sum(c.isdigit() for c in t) > 1:
            return None, 0.0
        t, penalty = alpha, 0.05
    if len(t) < 2:
        return None, 0.0
    best: tuple[str | None, float] = (None, 0.0)
    for fname, variants in vocab.items():
        for v in variants:
            if len(v) <= 3 or len(t) <= 3:
                score = 1.0 if t == v else 0.0
            else:
                score = fuzz.ratio(t, v) / 100.0
                # "DIRECTOR:" glued with a few chars of value still starts with the label
                if t.startswith(v) and len(t) <= len(v) + 2:
                    score = max(score, 0.95)
            if score > best[1]:
                best = (fname, score)
    if best[1] < 0.75:
        return None, 0.0
    return best[0], best[1] - penalty


def is_other_slate_word(token: str) -> bool:
    t = _norm(token)
    if not t:
        return False
    for w in OTHER_SLATE_WORDS:
        if t == w or (len(t) >= 4 and fuzz.ratio(t, w) >= 80):
            return True
    return False


def keyword_hits(lines: list[OCRLine]) -> tuple[set[str], list[tuple[float, float, float, float]]]:
    """Distinct slate words found in OCR output, and the boxes of the lines holding them."""
    found: set[str] = set()
    boxes = []
    for ln in lines:
        hit = False
        for tok in re.split(r"[^0-9A-Za-zÀ-ž]+", ln.text):
            t = _norm(tok)
            if len(t) < 4:
                continue
            for w in DETECTION_WORDS:
                if fuzz.ratio(t, w) >= 80 or (t.startswith(w) and len(t) <= len(w) + 2):
                    found.add(w)
                    hit = True
        if hit:
            boxes.append(ln.box)
    return found, boxes


# --------------------------------------------------------------------------- tokens


@dataclass
class Token:
    text: str
    conf: float
    x0: float
    y0: float
    x1: float
    y1: float
    line: int
    pos: int
    label: str | None = None
    label_score: float = 0.0
    other: bool = False
    used: bool = False

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


def tokenize(lines: list[OCRLine]) -> list[Token]:
    """Split OCR lines into words, estimating each word's box from character offsets."""
    toks: list[Token] = []
    for li, ln in enumerate(lines):
        text = ln.text.replace(":", ": ")
        words = [(m.start(), m.end(), m.group()) for m in re.finditer(r"\S+", text)]
        n = max(1, len(text))
        x, y, w, h = ln.box
        for pi, (a, b, word) in enumerate(words):
            word_clean = word.strip(":;,")
            if not word_clean:
                continue
            toks.append(
                Token(
                    text=word_clean,
                    conf=ln.conf,
                    x0=x + w * a / n,
                    x1=x + w * b / n,
                    y0=y,
                    y1=y + h,
                    line=li,
                    pos=pi,
                )
            )
    for t in toks:
        t.label, t.label_score = match_label(t.text)
        if t.label is None:
            t.other = is_other_slate_word(t.text)
    return toks


# --------------------------------------------------------------------------- cleaning

_DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "Q": "0", "D": "0", "I": "1", "l": "1", "|": "1",
                            "i": "1", "!": "1", "Z": "2", "z": "2", "S": "5", "s": "5", "B": "8",
                            "G": "6", "g": "9", "q": "9", "T": "7", "A": "4", "ł": "1"})


def _fix_digits(s: str) -> str:
    """Map digit look-alikes to digits, keeping one trailing letter (12A)."""
    s = s.strip()
    if not s:
        return s
    suffix = ""
    if len(s) > 1 and s[-1].isalpha() and s[-2].isdigit():
        suffix, s = s[-1].upper(), s[:-1]
    return s.translate(_DIGIT_FIX) + suffix


def clean_scene(raw: str) -> tuple[str, float]:
    s = re.sub(r"\s+", "", raw)
    s = re.sub(r"[\\|]", "/", s) if re.search(r"\d[\\|]\d", s) else s
    s = re.sub(r"[^0-9A-Za-z/\-.]", "", s)
    parts = re.split(r"([/\-.])", s)
    fixed = "".join(p if p in "/-." else _fix_digits(p) for p in parts)
    fixed = fixed.strip("/-.")
    ok = re.fullmatch(r"\d{1,4}[A-Z]?([/\-.]\d{1,3}[A-Z]?)?", fixed) is not None
    return fixed, 1.0 if ok else 0.45


def clean_take(raw: str) -> tuple[str, float]:
    s = re.sub(r"[^0-9A-Za-z|!]", "", raw)
    fixed = _fix_digits(s)
    ok = re.fullmatch(r"\d{1,3}[A-Z]?", fixed) is not None
    return fixed, 1.0 if ok else 0.4


def clean_roll(raw: str) -> tuple[str, float]:
    s = re.sub(r"[^0-9A-Za-z]", "", raw).upper()
    # leading letters are camera/roll prefix, rest should be digits
    m = re.fullmatch(r"([A-Z]{0,3})(.*)", s)
    prefix, rest = (m.group(1), m.group(2)) if m else ("", s)
    if not rest and prefix:
        return prefix, 0.5
    fixed = prefix + _fix_digits(rest)
    ok = re.fullmatch(r"[A-Z]{0,3}\d{1,4}[A-Z]?", fixed) is not None
    return fixed, 1.0 if ok else 0.5


_DATE_PATTERNS = [
    (r"(20\d{2})\s*[./\-]\s*(\d{1,2})\s*[./\-]\s*(\d{1,2})", "ymd"),
    (r"(\d{1,2})\s*[./\-]\s*(\d{1,2})\s*[./\-]\s*(20\d{2})", "dmy"),
    (r"(\d{1,2})\s*[./\-]\s*(\d{1,2})\s*[./\-]\s*(\d{2})\b", "dmy2"),
]


def clean_date(raw: str) -> tuple[str, float]:
    s = raw.strip().translate(str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "ł": "1"}))
    for pat, kind in _DATE_PATTERNS:
        m = re.search(pat, s)
        if not m:
            continue
        a, b, c = (int(g) for g in m.groups())
        if kind == "ymd":
            y, mo, d = a, b, c
        elif kind == "dmy":
            d, mo, y = a, b, c
        else:
            d, mo, y = a, b, 2000 + c
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}", 1.0
        if 1 <= d <= 12 and 1 <= mo <= 31:  # month/day swapped
            return f"{y:04d}-{d:02d}-{mo:02d}", 0.7
    cleaned = re.sub(r"[^0-9A-Za-z./\- ]", "", raw).strip(" .-")
    return cleaned, 0.4 if re.search(r"\d", cleaned) else 0.2


def clean_name(raw: str) -> tuple[str, float]:
    s = re.sub(r"\s+", " ", raw).strip(" .:;,-_")
    letters = sum(c.isalpha() for c in s)
    if letters < 2:
        return s, 0.2
    return s, 1.0 if letters >= 0.6 * len(s.replace(" ", "")) else 0.6


CLEANERS = {
    "scene": clean_scene,
    "take": clean_take,
    "roll": clean_roll,
    "date": clean_date,
    "production": clean_name,
    "director": clean_name,
    "camera": clean_name,
}


# --------------------------------------------------------------------------- parsing


@dataclass
class ParseResult:
    fields: dict[str, FieldValue] = field(default_factory=dict)
    raw_text: str = ""
    # labels found, as (x0, y0, x1, y1) in the OCR'd image's normalised coords
    label_boxes: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)


def _value_from_same_line(label: Token, toks: list[Token]) -> list[Token]:
    after = sorted(
        (t for t in toks if t.line == label.line and t.pos > label.pos), key=lambda t: t.pos
    )
    out = []
    for t in after:
        if t.label is not None or t.other:
            break
        out.append(t)
    return out


def _value_by_geometry(label: Token, toks: list[Token], prefer_below: bool) -> tuple[list[Token], float]:
    """Nearest unlabeled text below or to the right of the label.

    Returns the tokens of the chosen line segment and a placement factor (1.0
    when found in the preferred direction).
    """
    lh = max(label.h, 1e-3)
    # text after another label on its own line belongs to that label ("CAMERA: ALEX SMITH")
    owned = {(t.line, t.pos) for lab in toks if (lab.label is not None or lab.other) and lab is not label
             for t in toks if t.line == lab.line and t.pos > lab.pos}
    best: tuple[float, int, float] | None = None  # cost, line, factor
    for t in toks:
        if t.used or t.label is not None or t.other or t.line == label.line:
            continue
        if (t.line, t.pos) in owned:
            continue
        # below: overlaps the label column, starts under it
        dy = t.y0 - label.y1
        col_overlap = min(t.x1, label.x1 + 1.5 * (label.x1 - label.x0)) - max(
            t.x0, label.x0 - 1.0 * (label.x1 - label.x0)
        )
        if -0.5 * lh < dy < 5.0 * lh and col_overlap > 0:
            cost = max(dy, 0) / lh + abs(t.cx - label.cx) / (3 * lh)
            factor = 1.0 if prefer_below else 0.85
            cost += 0.0 if prefer_below else 1.5
            if best is None or cost < best[0]:
                best = (cost, t.line, factor)
        # right: same row, after the label
        dx = t.x0 - label.x1
        # a handwritten value often starts a little left of where the label ends
        if -0.6 * lh < dx < 12 * lh and abs(t.cy - label.cy) < 0.9 * max(lh, t.h):
            cost = max(dx, 0.0) / lh * 0.5 + abs(t.cy - label.cy) / lh
            factor = 0.85 if prefer_below else 1.0
            cost += 1.5 if prefer_below else 0.0
            if best is None or cost < best[0]:
                best = (cost, t.line, factor)
    if best is None:
        return [], 0.0
    _, line, factor = best
    seg = sorted((t for t in toks if t.line == line and not t.used), key=lambda t: t.pos)
    # stop at the next label on that line
    out = []
    for t in seg:
        if t.label is not None or t.other:
            if out:
                break
            continue
        out.append(t)
    return out, factor


def parse_slate(lines: list[OCRLine]) -> ParseResult:
    toks = tokenize(lines)
    raw = "\n".join(ln.text for ln in lines)
    result = ParseResult(raw_text=raw)

    # best label token per field
    labels: dict[str, Token] = {}
    for t in toks:
        if t.label and (t.label not in labels or t.label_score > labels[t.label].label_score):
            labels[t.label] = t
    result.label_boxes = {f: (t.x0, t.y0, t.x1, t.y1) for f, t in labels.items()}

    # fields with strong labels pick first
    for fname in sorted(labels, key=lambda f: -labels[f].label_score):
        lab = labels[fname]
        prefer_below = fname in VALUE_BELOW
        value_toks = [] if prefer_below else _value_from_same_line(lab, toks)
        factor = 1.0
        if not value_toks:
            value_toks, factor = _value_by_geometry(lab, toks, prefer_below)
        if not value_toks and prefer_below:
            value_toks = _value_from_same_line(lab, toks)
            factor = 0.85
        if not value_toks:
            continue
        raw_val = " ".join(t.text for t in value_toks)
        value, validity = CLEANERS[fname](raw_val)
        if not value:
            continue
        if fname in VALUE_BELOW and validity < 0.5 and len(value) > 6:
            continue  # picked up a neighbouring line (e.g. a name), not a number
        for t in value_toks:  # claim only once accepted, so other labels can still use it
            t.used = True
        ocr_conf = min(t.conf for t in value_toks)
        # Vision reports coarse confidences (0.3/0.5/1.0), soften them
        conf = lab.label_score * ocr_conf**0.5 * validity * factor
        result.fields[fname] = FieldValue(value=value, confidence=round(conf, 3), source="ocr")

    if "date" not in result.fields:
        value, validity = clean_date(raw)
        if validity >= 0.7:
            result.fields["date"] = FieldValue(value=value, confidence=round(0.6 * validity, 3))

    for fname in FIELD_NAMES:
        result.fields.setdefault(fname, FieldValue())
    return result


# --------------------------------------------------------------------------- burn-in

DEFAULT_BURNIN_REGEX = r"SC(?P<scene>[0-9O]{1,4})_?SH(?P<shot>[0-9O]{1,4})_?T(?P<take>[0-9O]{1,4}[A-Z]?)"


@dataclass
class BurnIn:
    text: str
    scene: str | None
    take: str | None


def parse_burnin(lines: list[OCRLine], pattern: str) -> BurnIn | None:
    """Find a burned-in clip name such as SC01_SH01_T27 (from sync software) in OCR text."""
    if not pattern:
        return None
    rx = re.compile(pattern, re.IGNORECASE)
    for ln in lines:
        text = ln.text.replace(" ", "")
        m = rx.search(text)
        if not m:
            continue
        g = {k: (v or "").upper().replace("O", "0") for k, v in m.groupdict().items()}

        def num(s: str) -> str:
            m2 = re.fullmatch(r"0*(\d+)([A-Z]?)", s)
            return (m2.group(1) + m2.group(2)) if m2 else s

        scene = num(g["scene"]) if g.get("scene") else None
        if scene and g.get("shot"):
            scene = f"{scene}/{num(g['shot'])}"
        take = num(g["take"]) if g.get("take") else None
        return BurnIn(text=m.group(0).upper(), scene=scene, take=take)
    return None


def _digits(s: str | None) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", s or "")]


def _equivalent(slate: str, burn: str) -> bool:
    """Same value modulo typical handwriting OCR slips: a slash read as 1 or
    dropped ("811" / "81" for "8/1"), or a stray leading stroke ("180B" for "80B")."""
    if _digits(slate) == _digits(burn):
        return True
    a = re.sub(r"[^0-9A-Z]", "", slate.upper())
    b_parts = re.split(r"[/\-.]", burn.upper())
    if len(b_parts) > 1 and a in ("1".join(b_parts), "".join(b_parts)):
        return True
    b = "".join(b_parts)
    return len(a) == len(b) + 1 and a.endswith(b) and a[0] in "1I7"


def merge_burnin(fields: dict[str, FieldValue], burnin: BurnIn | None) -> None:
    """Cross-check slate scene/take with the burned-in name.

    Agreement raises confidence; a missing or weak slate value is filled from
    the burn-in; disagreement keeps the stronger source and lowers confidence so
    the field gets flagged for review.
    """
    if burnin is None:
        return
    for fname, bval in (("scene", burnin.scene), ("take", burnin.take)):
        if not bval:
            continue
        cur = fields.get(fname) or FieldValue()
        if cur.value and _equivalent(cur.value, bval):
            # agreement: take the burn-in spelling (machine text, consistent format)
            fields[fname] = FieldValue(bval, max(cur.confidence, 0.97), "ocr+burnin")
        elif not cur.value or cur.confidence < 0.5:
            fields[fname] = FieldValue(bval, 0.85, "burnin")
        else:
            # both plausible but different: machine-printed burn-in usually wins
            # over handwriting OCR, but flag it for review
            fields[fname] = FieldValue(bval, 0.5, f"burnin (slate read: {cur.value})")
