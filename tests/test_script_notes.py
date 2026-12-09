"""Script supervisor's notes: parsing helpers, take-number repair, matching notes to clips,
and (when the real sheets are next to the repo) reading the PDF end to end."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from clapsplit.models import Cut, CutList, FieldValue
from clapsplit.report import script_summary, script_view
from clapsplit.script_notes import (
    Sheet,
    TakeNote,
    _read_date,
    _read_setup,
    assign_notes,
    parse_duration,
    parse_take_cell,
    repair_take_numbers,
    store_sheets,
)

# real continuity sheets, kept out of the repo: CLAPSPLIT_SCRIPT_PDF=/path/to/notes.pdf pytest
REAL_PDF = Path(os.environ.get("CLAPSPLIT_SCRIPT_PDF") or "/nonexistent.pdf")


def test_take_cell() -> None:
    assert parse_take_cell("12") == ("12", True, False, False)
    assert parse_take_cell("⑦") == ("7", False, True, False)  # circled glyph: digits unreliable
    assert parse_take_cell("25 PU") == ("25", True, False, True)
    assert parse_take_cell("⑭ py")[2:] == (True, True)
    assert parse_take_cell("&")[0] is None and parse_take_cell("&")[2]  # a circle without digits
    assert parse_take_cell("2 O")[0] == "20"
    assert parse_take_cell("Go")[0] == "60"
    assert parse_take_cell("59)")[2]
    assert parse_take_cell("egglen")[0] is None  # a word, not a number
    assert parse_take_cell("gg")[0] is None


def test_duration() -> None:
    assert parse_duration('35"') == ('35"', 35.0)
    assert parse_duration("1'05'") == ("1'05\"", 65.0)
    assert parse_duration("4 ' 34i") == ("4'34\"", 274.0)
    assert parse_duration("4 42") == ("4'42\"", 282.0)
    assert parse_duration("351") == ('35"', 35.0)  # the closing quote read as a 1
    assert parse_duration("50'") == ('50"', 50.0)  # no 50-minute takes
    assert parse_duration("~2'") == ("2'00\"", 120.0)
    assert parse_duration("1'891")[1] is None  # unreadable: kept as written
    assert parse_duration("") == ("", None)


def test_setup_and_date() -> None:
    assert _read_setup("4/1") == "4/1"
    assert _read_setup("3) I") == "3/1"
    assert _read_setup("10 3") == "10/3"
    assert _read_setup("3/Л") == "3/1"  # Cyrillic look-alike from OCR
    assert _read_setup("nothing") is None
    assert _read_date("2026.11.21.") == "2026-11-21"
    assert _read_date("2026.11.122.") == "2026-11-22"


def _sheet(page: int, setup: str, takes: list[str | None], inferred: tuple[int, ...] = ()) -> Sheet:
    return Sheet(page=page, setup=setup,
                 takes=[TakeNote(take=t, row=i + 1, inferred=i in inferred) for i, t in enumerate(takes)])


def test_repair_take_numbers() -> None:
    sheets = [
        _sheet(1, "5/3", ["22", "23", None, "25"]),  # unread number
        _sheet(2, "5/4", ["2", "27"]),  # "26" read as "2"
        _sheet(3, "1/1", ["27", "28", "29", "30", "31"]),  # take carried over to the next sheet
        _sheet(4, "9/1", ["34", "33", "34"]),  # misread, contradicted by the next row
        _sheet(5, "7/2", ["11", "36"], inferred=(0,)),  # circled glyph ㉟ read as 11
        _sheet(6, "8/1", ["40", "41"]),  # takes 37-39 noted elsewhere: confirmed by the next row
    ]
    repair_take_numbers(sheets)
    got = [[t.take for t in s.takes] for s in sheets]
    assert got == [["22", "23", "24", "25"], ["26", "27"], ["27", "28", "29", "30", "31"], ["32", "33", "34"],
                   ["35", "36"], ["40", "41"]]
    assert sheets[0].takes[2].inferred and not sheets[0].takes[3].inferred


def _cut(index: int, scene: str, take: str) -> Cut:
    return Cut(index=index, clap_time=float(index), start=0, end=0,
               fields={"scene": FieldValue(scene, 1.0), "take": FieldValue(take, 1.0)})


def test_assign_notes_prefers_matching_setup(tmp_path: Path) -> None:
    sheets = [_sheet(1, "5/4", ["26", "27"]), _sheet(2, "1/1", ["27", "28"]), _sheet(3, "10/1", ["81"]),
              _sheet(4, "3/2", ["57"])]
    sheets[1].takes[0].note = "Léna elöl"
    sheets[1].takes[0].circled = True
    cuts = [_cut(1, "1/1", "27"), _cut(2, "5/4", "26"), _cut(3, "9/1", "81"), _cut(4, "10/1", "81"),
            _cut(5, "3/1", "57"), _cut(6, "8/4", "80B")]
    cl = CutList("v.mp4", 100, 1.0, "", cuts)
    store_sheets(cl, sheets, Path("notes.pdf"))
    s = assign_notes(cl)

    assert cuts[0].script["note"] == "Léna elöl" and cuts[0].script["setup"] == "1/1"
    assert cuts[1].script["take"] == "26"
    assert cuts[2].script is None  # 81 belongs to the clip slated 10/1
    assert cuts[3].script["setup"] == "10/1" and cuts[3].script["scene_matches"]
    assert cuts[4].script["setup"] == "3/2" and not cuts[4].script["scene_matches"]  # slate was wrong
    assert cuts[5].script is None
    assert s.clips_without_notes == [3, 6]
    assert s.takes_without_clip == ["5/4 T27", "1/1 T28"]

    # notes survive the cuts.json round trip, and re-matching after a correction moves them
    cl.save(tmp_path / "cuts.json")
    cl2 = CutList.load(tmp_path / "cuts.json")
    assert cl2.cuts[0].script == cuts[0].script
    cl2.cuts[2].fields["take"] = FieldValue("28", 1.0, "manual")
    cl2.cuts[2].fields["scene"] = FieldValue("1/1", 1.0, "manual")
    assign_notes(cl2)
    assert cl2.cuts[2].script["take"] == "28"

    view = script_view(cuts[0])
    assert view["circled"] and view["note"] == "Léna elöl"
    summary = script_summary(cl.script, cuts)
    assert summary["matched"] == 4 and summary["circled"] == 1 and summary["sheets"] == 4


@pytest.mark.skipif(not REAL_PDF.exists(), reason="real script notes not available")
def test_reads_real_sheets(tmp_path: Path) -> None:
    from clapsplit.script_notes import get_ocr, read_script

    sheets = read_script(REAL_PDF, get_ocr("none", None), tmp_path)  # text layer only: no OCR needed
    takes = [t for s in sheets for t in s.takes]
    assert [s.setup for s in sheets[1:3]] == ["6/1", "5/1"]  # page 1's "4/1" needs OCR
    assert [int(t.take) for t in takes] == sorted([*range(1, 85), 27])
    circled = {int(t.take) for t in takes if t.circled}
    assert circled == {7, 10, 20, 21, 23, 24, 43, 46, 47, 51, 59, 66, 68, 71, 78, 79, 83}
    assert all((tmp_path / Path(t.image).name).is_file() for t in takes)
