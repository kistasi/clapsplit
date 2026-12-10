"""The review page served by `clapsplit serve` (Jinja2), and the CSV export for the editor."""

from __future__ import annotations

import csv
import io
import os
import re
from datetime import datetime
from functools import lru_cache
from importlib.resources import files
from typing import Any

from jinja2 import Environment, PackageLoader, Template, select_autoescape
from markupsafe import Markup

from clapsplit.models import FIELD_NAMES, Cut, SourceInfo
from clapsplit.pipeline import fmt_tc

DISPLAY_FIELDS = ("scene", "take", "roll", "date", "production", "director", "camera")


def fmt_duration(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


SHEET_LABELS = (
    ("location", "Location"), ("lens", "Lens"), ("filter", "Filter"), ("stop", "Stop"),
    ("int_ext", "Int/Ext"), ("time_of_day", "Time"), ("sound", "Sound"), ("date", "Date"), ("day", "Day"),
)


def script_view(c: Cut) -> dict[str, Any] | None:
    """The script supervisor's notes for one clip, ready for the template and the CSV."""
    sc = c.script
    if not sc:
        return None
    sheet = sc.get("sheet") or {}
    return {
        "setup": sc.get("setup") or "",
        "take": sc.get("take") or "",
        "circled": bool(sc.get("circled")),
        "pickup": bool(sc.get("pickup")),
        "note": sc.get("note") or "",
        "duration": sc.get("duration") or "",
        "image": sc.get("image") or "",
        "page_image": sc.get("page_image") or sc.get("image") or "",
        "page": sc.get("page"),
        "scene_matches": sc.get("scene_matches", True),
        "picture": sheet.get("picture") or "",
        "sound_notes": sheet.get("sound_notes") or "",
        "remarks": sheet.get("remarks") or "",
        "sheet": [(label, sheet[k]) for k, label in SHEET_LABELS if sheet.get(k)],
    }


def script_summary(script: dict[str, Any] | None, cuts: list[Cut]) -> dict[str, Any] | None:
    if not script:
        return None
    sheets = script.get("sheets") or []
    matched = {(c.script.get("page"), c.script.get("take")) for c in cuts if c.script}
    unmatched = [f"{s.get('setup') or '?'} T{t.get('take')}" for s in sheets for t in s.get("takes", [])
                 if t.get("take") and (s.get("page"), t.get("take")) not in matched]
    return {
        "source": script.get("source") or "",
        "sheets": len(sheets),
        "takes": sum(1 for s in sheets for t in s.get("takes", []) if t.get("take")),
        "matched": sum(1 for c in cuts if c.script),
        "circled": sum(1 for c in cuts if c.script and c.script.get("circled")),
        "unmatched": unmatched,
    }


def clip_rows(cuts: list[Cut], fps: float, low_conf: float, clips_rel: str) -> list[dict[str, Any]]:
    rows = []
    for c in cuts:
        sv = script_view(c)
        fields = {}
        for k in FIELD_NAMES:
            fv = c.fields.get(k)
            fields[k] = {
                "value": fv.value if fv and fv.value else "",
                "confidence": round(fv.confidence, 2) if fv else 0.0,
                "source": fv.source if fv else "",
                "low": bool(fv is None or not fv.value or fv.confidence < low_conf),
            }
        rows.append(
            {
                "index": c.index,
                "filename": c.filename,
                "href": f"{clips_rel}/{c.filename}" if c.filename else "",
                "fields": fields,
                "start": round(c.start, 3),
                "clap": round(c.clap_time, 3),
                "start_tc": fmt_tc(c.start, fps),
                "clap_tc": fmt_tc(c.clap_time, fps),
                "duration": round(c.duration, 3),
                "duration_str": fmt_duration(c.duration),
                "confidence": c.confidence,
                "low": c.confidence < low_conf,
                "low_fields": [k for k in DISPLAY_FIELDS if fields[k]["low"]],
                "burnin": c.burnin or "",
                "raw_ocr": c.raw_ocr,
                "slate": c.slate_jpg,
                "slate_crop": c.slate_crop_jpg or c.slate_jpg,
                "strip": c.strip_jpg,
                "audio_strength": round(c.audio_strength, 1),
                "script": sv,
                "rating": c.rating or "",
                "notes": c.notes,
                "reviewed": c.reviewed,
                "search": " ".join(
                    [c.filename, fmt_tc(c.start, fps), c.burnin or "", c.notes]
                    + [fields[k]["value"] for k in FIELD_NAMES]
                    + ([sv["note"], sv["picture"], sv["sound_notes"], sv["remarks"]] if sv else [])
                ).lower(),
            }
        )
    return rows


@lru_cache(maxsize=1)
def _template() -> Template:
    env = Environment(
        loader=PackageLoader("clapsplit", "templates"),
        autoescape=select_autoescape(["html", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return env.get_template("index.html.j2")


@lru_cache(maxsize=1)
def _css() -> Markup:
    # Tailwind output, prebuilt from templates/report.tw.css and inlined so the page works offline
    return Markup(files("clapsplit").joinpath("templates/report.css").read_text(encoding="utf-8"))


def _context(
    cuts: list[Cut], info: SourceInfo, low_conf: float, clips_rel: str, dry_run: bool,
    script: dict[str, Any] | None = None,
) -> dict[str, Any]:
    summary = script_summary(script, cuts)
    return {
        "script": summary,
        "has_script": bool(summary) or any(c.script for c in cuts),
        "source": os.path.basename(info.path),
        "duration": fmt_duration(info.duration),
        "clip_count": len(cuts),
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "rows": clip_rows(cuts, info.fps, low_conf, clips_rel),
        "fields": DISPLAY_FIELDS,
        "low_conf": low_conf,
        "dry_run": dry_run,
        "css": _css(),
    }


def render_html(
    cuts: list[Cut],
    info: SourceInfo,
    low_conf: float,
    clips_rel: str = "clips",
    dry_run: bool = False,
    script: dict[str, Any] | None = None,
) -> str:
    """The whole review page. `script` is CutList.script, for the summary of the script
    supervisor's notes."""
    return _template().render(_context(cuts, info, low_conf, clips_rel, dry_run, script))


def render_row(
    cuts: list[Cut],
    index: int,
    info: SourceInfo,
    low_conf: float,
    clips_rel: str = "clips",
    dry_run: bool = False,
    script: dict[str, Any] | None = None,
) -> str:
    """One <tr> of the index table, for swapping in after an edit."""
    ctx = _context(cuts, info, low_conf, clips_rel, dry_run, script)
    row = next(r for r in ctx["rows"] if r["index"] == index)
    ctx["rows"] = []
    return str(_template().make_module(ctx).row(row))


EDITOR_CSV_HEADER = ("Clip", "Scene", "Take", "Rating", "Notes")


# Excel turns slate values such as 2/1, 4-1, 3.10 or 007 into dates or numbers when it opens a CSV
_EXCEL_MANGLES = re.compile(r"[\d\s/\-.:,]*\d[\d\s/\-.:,]*|\d+\s*[ap]m?", re.I)


def excel_text(value: str) -> str:
    """`value` as an ="..." formula when Excel would misread it, so it shows exactly as written.
    Plain whole numbers (12) stay as they are."""
    if not value or re.fullmatch(r"[1-9]\d{0,14}", value) or not _EXCEL_MANGLES.fullmatch(value):
        return value
    return '="' + value.replace('"', '""') + '"'


def editor_csv(cuts: list[Cut], info: SourceInfo) -> str:
    """The clips as a CSV for the editor: file name, scene, take, the reviewer's rating and notes.
    Rows keep the given order."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(EDITOR_CSV_HEADER)
    for c in cuts:
        w.writerow([
            c.filename,
            *(excel_text(c.field(k) or "") for k in ("scene", "take")),
            c.rating or "",
            c.notes,
        ])
    # with a BOM so Excel picks up accents
    return "\ufeff" + buf.getvalue()
