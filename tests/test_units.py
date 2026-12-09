"""Fast unit tests: parsing, naming, boundaries, JSON round-trip, OpenCV detector."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from clapsplit.audio import pick_peaks
from clapsplit.cutter import assign_boundaries, assign_filenames, sanitize
from clapsplit.models import Cut, CutList, FieldValue
from clapsplit.ocr import OCRLine
from clapsplit.parse_fields import (
    DEFAULT_BURNIN_REGEX,
    clean_date,
    clean_scene,
    clean_take,
    match_label,
    merge_burnin,
    parse_burnin,
    parse_slate,
)


def L(text: str, x: float, y: float, w: float, h: float = 0.05, conf: float = 1.0) -> OCRLine:
    return OCRLine(text=text, conf=conf, box=(x, y, w, h))


SLATE_LINES = [
    L("PROD.", 0.05, 0.10, 0.08, 0.04),
    L("NIGHTFALL", 0.18, 0.09, 0.20),
    L("ROLL", 0.10, 0.25, 0.08, 0.04),
    L("SCEN", 0.45, 0.25, 0.10, 0.04),  # OCR dropped a letter
    L("TAKF", 0.80, 0.25, 0.08, 0.04),  # and misread one here
    L("A1O1", 0.08, 0.33, 0.14, 0.08),
    L("4/1", 0.45, 0.33, 0.10, 0.09),
    L("l2", 0.80, 0.33, 0.06, 0.09),  # handwritten 12 read as l2
    L("DIRECTOR JANE DOE", 0.05, 0.50, 0.70),
    L("CAMERA: ALEX SMITH", 0.05, 0.60, 0.60),
    L("DATE: 2026.04.21", 0.05, 0.70, 0.40),
    L("Day.", 0.55, 0.70, 0.06),
]


def test_fuzzy_labels() -> None:
    assert match_label("SCEN")[0] == "scene"
    assert match_label("TAKF")[0] == "take"
    assert match_label("DIRECT0R")[0] == "director"
    assert match_label("NIGHTFALL")[0] is None
    assert match_label("SC")[0] == "scene"


def test_parse_slate_layout() -> None:
    fields = parse_slate(SLATE_LINES).fields
    assert fields["production"].value == "NIGHTFALL"
    assert fields["scene"].value == "4/1"
    assert fields["take"].value == "12"
    assert fields["roll"].value == "A101"
    assert fields["director"].value == "JANE DOE"
    assert fields["camera"].value == "ALEX SMITH"
    assert fields["date"].value == "2026-04-21"
    assert all(0 < fields[k].confidence <= 1 for k in fields)


def test_cleaners() -> None:
    assert clean_scene("12A")[0] == "12A"
    assert clean_scene("4 / l")[0] == "4/1"
    assert clean_take("O7")[0] == "07"
    assert clean_take("???")[1] < 0.6
    assert clean_date("21.04.2026")[0] == "2026-04-21"
    assert clean_date("2026-4-21")[0] == "2026-04-21"


def test_burnin_cross_check() -> None:
    bi = parse_burnin([L("SCO8_SH04_T80B.sync.01", 0.1, 0.05, 0.2)], DEFAULT_BURNIN_REGEX)
    assert bi is not None and bi.scene == "8/4" and bi.take == "80B"
    fields = {"scene": FieldValue("8/4", 0.7), "take": FieldValue(None, 0.0)}
    merge_burnin(fields, bi)
    assert fields["scene"].confidence >= 0.95 and fields["scene"].source == "ocr+burnin"
    assert fields["take"].value == "80B" and fields["take"].source == "burnin"
    # slash read as "1", stray leading stroke: still agreement
    fields = {"scene": FieldValue("811", 0.8), "take": FieldValue("180B", 0.8)}
    merge_burnin(fields, bi)
    assert fields["scene"].value == "8/4" or fields["scene"].source != "ocr+burnin"
    fields = {"scene": FieldValue("814", 0.8), "take": FieldValue("180B", 0.8)}
    merge_burnin(fields, bi)
    assert (fields["scene"].value, fields["scene"].source) == ("8/4", "ocr+burnin")
    assert (fields["take"].value, fields["take"].source) == ("80B", "ocr+burnin")


def test_pick_peaks_min_gap() -> None:
    z = np.zeros(10_000)
    z[[1000, 1300, 5000]] = [50, 80, 60]  # 1000 & 1300 are 3 s apart at 100 frames/s
    peaks = pick_peaks(z, threshold=30, min_gap=10)
    assert [round(p.time, 1) for p in peaks] == [13.0, 50.0]


def test_boundaries_and_names() -> None:
    cuts = [
        Cut(0, 50.0, 0, 0, fields={"scene": FieldValue("4/1", 1), "take": FieldValue("2", 1)}),
        Cut(0, 10.0, 0, 0, fields={"scene": FieldValue("12", 1), "take": FieldValue("3", 1)}),
        Cut(0, 30.0, 0, 0, skip=True),
        Cut(0, 80.0, 0, 0),
    ]
    out = assign_boundaries(cuts, duration=100.0, pre_roll=1.0)
    assert [c.index for c in out] == [1, 2, 3]
    assert [(c.start, c.end) for c in out] == [(9.0, 49.0), (49.0, 79.0), (79.0, 100.0)]
    assign_filenames(out)
    assert [c.filename for c in out] == ["S12_T3_001.mp4", "S4-1_T2_002.mp4", "clip_003.mp4"]
    assert sanitize("../é/ x:y") == "e-x-y"


def test_json_roundtrip_accepts_hand_edits(tmp_path: Path) -> None:
    cl = CutList("src.mp4", 100.0, 1.0, "now", [Cut(1, 10.0, 9.0, 100.0, fields={"take": FieldValue("3", 0.4)})])
    p = tmp_path / "cuts.json"
    cl.save(p)
    text = p.read_text().replace('"value": "3"', '"value": "4"')
    # a hand-written field as a bare string is accepted too
    text = text.replace('"director": {', '"director": "JANE DOE", "x": {')
    p.write_text(text)
    back = CutList.load(p)
    assert back.cuts[0].field("take") == "4"
    assert back.cuts[0].field("director") == "JANE DOE"
    assert back.cuts[0].fields["director"].source == "manual"


def test_opencv_detector_finds_synthetic_slate() -> None:
    import synth

    from clapsplit.slate_detect import OpenCVSlateDetector

    bg = np.full((720, 1280, 3), (70, 90, 110), np.uint8)
    slate = np.asarray(synth.render_slate(synth.TAKES[0]))[:, :, ::-1]
    frame = bg.copy()
    sh, sw = slate.shape[:2]
    frame[100 : 100 + sh, 300 : 300 + sw] = slate
    det = OpenCVSlateDetector()
    box = det.detect(frame)
    assert box is not None
    cx, cy = (box.x + box.w / 2) * 1280, (box.y + box.h / 2) * 720
    assert 300 < cx < 300 + sw and 100 < cy < 100 + sh
    assert det.detect(bg) is None


def test_value_left_of_label_end_and_line_ownership() -> None:
    # Vision output from a real slate: the director's name starts slightly left
    # of where "DIRECTOR" ends, and the camera line sits right below it.
    lines = [
        L("DIRECTOR", 0.139, 0.589, 0.182, 0.047),
        L("JANE DOE", 0.311, 0.549, 0.369, 0.067),
        L("CAMERA: ALEX SMITH", 0.134, 0.639, 0.425, 0.086),
    ]
    fields = parse_slate(lines).fields
    assert fields["director"].value == "JANE DOE"
    assert fields["camera"].value == "ALEX SMITH"


def test_empty_take_cell_does_not_steal_director() -> None:
    # real full-frame OCR where the handwritten take was not read at all
    lines = [
        L("TAKE", 0.594, 0.465, 0.047, 0.031),
        L("DIRECTOR", 0.292, 0.659, 0.108, 0.037),
        L("JANE DOE", 0.397, 0.618, 0.229, 0.067),
        L("CAMERA: ALEX SMITH", 0.292, 0.704, 0.258, 0.044),
        L("Filter 0.3 ND", 0.468, 0.802, 0.113, 0.043),
    ]
    fields = parse_slate(lines).fields
    assert fields["take"].value is None
    assert fields["director"].value == "JANE DOE"


def test_excel_text_keeps_slate_values_from_becoming_dates() -> None:
    from clapsplit.report import excel_text

    for v in ("2/1", "10/3", "4-1", "3.10", "007", "2:30"):
        assert excel_text(v) == f'="{v}"'
    for v in ("", "12", "80B", "A101", "T"):
        assert excel_text(v) == v
