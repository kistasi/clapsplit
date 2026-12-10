"""Shared data structures and the cuts.json (de)serialisation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

FIELD_NAMES: tuple[str, ...] = (
    "production",
    "director",
    "camera",
    "roll",
    "scene",
    "take",
    "date",
)

JSON_VERSION = 1

RATINGS: tuple[str, ...] = ("like", "dislike")


@dataclass
class FieldValue:
    value: str | None = None
    confidence: float = 0.0
    source: str = "ocr"  # ocr | burnin | ocr+burnin | manual

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_any(cls, data: Any) -> "FieldValue":
        """Accept either a full dict or a bare string (hand-edited JSON)."""
        if data is None:
            return cls()
        if isinstance(data, dict):
            return cls(
                value=None if data.get("value") in (None, "") else str(data.get("value")),
                confidence=float(data.get("confidence", 1.0 if data.get("value") else 0.0)),
                source=str(data.get("source", "manual")),
            )
        text = str(data).strip()
        return cls(value=text or None, confidence=1.0 if text else 0.0, source="manual")


@dataclass
class Cut:
    index: int
    clap_time: float  # seconds in source where the clap transient is
    start: float  # clip start in source (clap - pre-roll, clamped)
    end: float  # clip end in source (next clip start, or end of file)
    audio_strength: float = 0.0  # robust z-score of the onset envelope
    slate_score: float = 0.0  # visual detector score (0 if not verified)
    slate_frame_time: float | None = None  # time of the frame used for OCR
    slate_box: list[float] | None = None  # [x, y, w, h] normalised to the frame
    fields: dict[str, FieldValue] = field(default_factory=dict)
    burnin: str | None = None  # burned-in clip name, if one was read
    raw_ocr: str = ""
    filename: str = ""
    slate_jpg: str = ""
    slate_crop_jpg: str = ""
    strip_jpg: str = ""
    skip: bool = False  # set true in a hand-edited cuts.json to drop this clip
    script: dict[str, Any] | None = None  # script supervisor's notes for this take (script_notes.py)
    rating: str | None = None  # the reviewer's verdict in `clapsplit serve`: one of RATINGS, or None
    notes: str = ""  # the reviewer's own notes, written in `clapsplit serve`
    reviewed: bool = False  # ticked off by the reviewer in `clapsplit serve`

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def confidence(self) -> float:
        """Overall OCR confidence: mean of scene and take (the fields that name the file)."""
        vals = [self.fields[k].confidence for k in ("scene", "take") if k in self.fields]
        return round(sum(vals) / len(vals), 3) if vals else 0.0

    def field(self, name: str) -> str | None:
        fv = self.fields.get(name)
        return fv.value if fv else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "timestamp": round(self.clap_time, 3),
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "skip": self.skip,
            "confidence": self.confidence,
            "audio_strength": round(self.audio_strength, 2),
            "slate_score": round(self.slate_score, 3),
            "slate_frame_time": None
            if self.slate_frame_time is None
            else round(self.slate_frame_time, 3),
            "slate_box": self.slate_box,
            "fields": {k: self.fields.get(k, FieldValue()).to_dict() for k in FIELD_NAMES},
            "burnin": self.burnin,
            "raw_ocr": self.raw_ocr,
            "filename": self.filename,
            "assets": {
                "slate": self.slate_jpg,
                "slate_crop": self.slate_crop_jpg,
                "strip": self.strip_jpg,
            },
            "rating": self.rating,
            "notes": self.notes,
            "reviewed": self.reviewed,
            **({"script": self.script} if self.script else {}),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Cut":
        assets = d.get("assets") or {}
        clap = float(d.get("timestamp", d.get("clap_time", 0.0)))
        return cls(
            index=int(d["index"]),
            clap_time=clap,
            start=float(d.get("start", clap)),
            end=float(d.get("end", 0.0)),
            audio_strength=float(d.get("audio_strength", 0.0)),
            slate_score=float(d.get("slate_score", 0.0)),
            slate_frame_time=d.get("slate_frame_time"),
            slate_box=d.get("slate_box"),
            fields={k: FieldValue.from_any((d.get("fields") or {}).get(k)) for k in FIELD_NAMES},
            burnin=d.get("burnin"),
            raw_ocr=d.get("raw_ocr", ""),
            filename=d.get("filename", ""),
            slate_jpg=assets.get("slate", ""),
            slate_crop_jpg=assets.get("slate_crop", ""),
            strip_jpg=assets.get("strip", ""),
            skip=bool(d.get("skip", False)),
            script=d.get("script") or None,
            rating=d.get("rating") if d.get("rating") in RATINGS else None,
            notes=str(d.get("notes") or ""),
            reviewed=bool(d.get("reviewed", False)),
        )


@dataclass
class SourceInfo:
    path: str
    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool
    size_bytes: int


@dataclass
class CutList:
    source: str
    duration: float
    pre_roll: float
    generated: str
    cuts: list[Cut]
    settings: dict[str, Any] = field(default_factory=dict)
    script: dict[str, Any] | None = None  # sheets read from the script supervisor's PDF

    def save(self, path: Path) -> None:
        data = {
            "version": JSON_VERSION,
            "source": self.source,
            "duration": round(self.duration, 3),
            "pre_roll": self.pre_roll,
            "generated": self.generated,
            "settings": self.settings,
            **({"script": self.script} if self.script else {}),
            "cuts": [c.to_dict() for c in self.cuts],
        }
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CutList":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            source=data["source"],
            duration=float(data.get("duration", 0.0)),
            pre_roll=float(data.get("pre_roll", 1.0)),
            generated=data.get("generated", ""),
            settings=data.get("settings", {}),
            cuts=[Cut.from_dict(c) for c in data.get("cuts", [])],
            script=data.get("script") or None,
        )
