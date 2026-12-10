"""End-to-end tests on the synthetic 2-minute recording (tests/synth.py)."""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

import synth
from clapsplit import audio
from clapsplit.cli import main
from clapsplit.ffmpeg_utils import probe

TOL = 0.1  # seconds


def test_audio_claps_within_100ms(synthetic_video: Path) -> None:
    info = probe(synthetic_video)
    cands, _ = audio.detect_candidates(synthetic_video, info.duration, threshold=30, min_gap=5, progress=False)
    times = [audio.refine_onset(synthetic_video, c.time) for c in cands]
    for tk in synth.TAKES:
        err = min(abs(t - tk.clap) for t in times)
        assert err <= TOL, f"clap at {tk.clap}s found {err * 1000:.0f} ms off"
    # distractor clicks are audio hits too: they must be removed by the visual check
    for d in synth.DISTRACTORS:
        assert min(abs(t - d) for t in times) <= TOL


class _Links(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.refs: set[str] = set()
        self.rows = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if tag == "tr" and "clip" in (a.get("class") or ""):
            self.rows += 1
        for key in ("src", "href", "poster", "data-full"):
            if a.get(key):
                self.refs.add(a[key] or "")


@pytest.fixture(scope="module")
def full_run(synthetic_video: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("out")
    assert main([str(synthetic_video), "-o", str(out), "--no-progress", "--no-serve"]) == 0
    return out


def test_full_pipeline_detects_every_take(full_run: Path) -> None:
    cuts = json.loads((full_run / "cuts.json").read_text())["cuts"]
    assert len(cuts) == len(synth.TAKES), "distractors without a slate must be dropped"
    for c, tk in zip(cuts, synth.TAKES):
        assert abs(c["timestamp"] - tk.clap) <= TOL
        assert c["start"] == pytest.approx(max(0, c["timestamp"] - 1.0), abs=1e-3)


def test_scene_and_take_parsed(full_run: Path, ocr_available: bool) -> None:
    if not ocr_available:
        pytest.skip("no OCR backend installed")
    cuts = json.loads((full_run / "cuts.json").read_text())["cuts"]
    for c, tk in zip(cuts, synth.TAKES):
        assert c["fields"]["scene"]["value"] == tk.scene
        assert c["fields"]["take"]["value"] == tk.take
        assert c["fields"]["roll"]["value"] == tk.roll
        assert c["filename"] == f"S{tk.scene}_T{tk.take}_{c['index']:03d}.mp4"


def test_page_lists_every_clip_and_links_exist(full_run: Path) -> None:
    from clapsplit.serve import Project

    # the page is served, not written: no static index.html or clips.csv
    assert not (full_run / "index.html").exists() and not (full_run / "clips.csv").exists()
    html = Project(full_run).page()
    p = _Links()
    p.feed(html)
    assert p.rows == len(synth.TAKES)
    clips = sorted((full_run / "clips").glob("*.mp4"))
    assert len(clips) == len(synth.TAKES)
    for clip in clips:
        assert f"clips/{clip.name}" in p.refs
    local = [r for r in p.refs if not re.match(r"^(https?:|#|data:)", r)]
    assert local
    for ref in local:
        assert (full_run / ref).is_file(), f"broken link {ref}"
    # self-contained: no external resources
    assert "http://" not in html and "https://" not in html


def test_dry_run_then_edited_json(synthetic_video: Path, tmp_path: Path) -> None:
    out = tmp_path / "review"
    assert main([str(synthetic_video), "-o", str(out), "--dry-run", "--no-progress", "--no-serve"]) == 0
    assert (out / "cuts.json").is_file()
    assert not (out / "clips").exists() or not any((out / "clips").iterdir())

    data = json.loads((out / "cuts.json").read_text())
    data["cuts"][0]["fields"]["take"] = "99"  # hand fix, bare string
    data["cuts"][1]["skip"] = True  # drop a cut
    (out / "cuts.json").write_text(json.dumps(data))

    data["cuts"][2]["rating"] = "like"
    data["cuts"][2]["notes"] = "best one"
    (out / "cuts.json").write_text(json.dumps(data))

    assert main(["--from-json", str(out / "cuts.json"), "--no-progress", "--no-serve"]) == 0
    names = sorted(p.name for p in (out / "clips").glob("*.mp4"))
    assert len(names) == len(synth.TAKES) - 1
    assert any(n.endswith("_T99_001.mp4") for n in names)
    # the rewritten cuts.json keeps the skipped entry, so the edit can be undone
    after = json.loads((out / "cuts.json").read_text())["cuts"]
    assert len(after) == len(synth.TAKES) and sum(c["skip"] for c in after) == 1
    # the reviewer's rating and notes survive the round-trip
    assert [(c["rating"], c["notes"]) for c in after if c["rating"]] == [("like", "best one")]


def test_serve_edits_cuts_json_and_renames_clip(full_run: Path, tmp_path: Path) -> None:
    import http.client
    import shutil
    import threading

    from clapsplit.serve import Project, make_server

    out = tmp_path / "out"
    shutil.copytree(full_run, out)
    server = make_server(Project(out), port=0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def request(method: str, path: str, body: str | None = None, headers: dict[str, str] | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request(method, path, body=body, headers=headers or {})
        res = conn.getresponse()
        return res.status, dict(res.getheaders()), res.read()

    try:
        status, _, page = request("GET", "/")
        assert status == 200 and b'contenteditable="plaintext-only"' in page

        before = json.loads((out / "cuts.json").read_text())["cuts"][0]
        json_hdr = {"Content-Type": "application/json"}
        status, _, row = request("PATCH", "/api/cuts/1", json.dumps({"fields": {"scene": "99", "director": "Ann"}}), json_hdr)
        assert status == 200, row
        assert b'data-scene="99"' in row and b"<tr" in row

        after = json.loads((out / "cuts.json").read_text())["cuts"][0]
        assert after["fields"]["scene"] == {"value": "99", "confidence": 1.0, "source": "manual"}
        assert after["fields"]["director"]["value"] == "Ann"
        assert after["filename"].startswith("S99_") and after["filename"] != before["filename"]
        assert (out / "clips" / after["filename"]).is_file()
        assert not (out / "clips" / before["filename"]).exists()
        assert not (out / "index.html").exists()  # nothing static is written

        # rating and notes
        status, _, row = request("PATCH", "/api/cuts/2", json.dumps({"rating": "like", "notes": " nice, focus ok "}), json_hdr)
        assert status == 200 and b'data-rating="like"' in row and b"nice, focus ok</textarea>" in row
        status, _, _ = request("PATCH", "/api/cuts/3", json.dumps({"rating": "dislike"}), json_hdr)
        assert status == 200
        saved = json.loads((out / "cuts.json").read_text())["cuts"]
        assert (saved[1]["rating"], saved[1]["notes"]) == ("like", "nice, focus ok")
        assert (saved[2]["rating"], saved[2]["notes"]) == ("dislike", "")
        assert request("PATCH", "/api/cuts/3", json.dumps({"rating": "meh"}), json_hdr)[0] == 400
        assert request("PATCH", "/api/cuts/3", json.dumps({"notes": 5}), json_hdr)[0] == 400
        assert request("PATCH", "/api/cuts/3", json.dumps({"rating": None}), json_hdr)[0] == 200
        assert json.loads((out / "cuts.json").read_text())["cuts"][2]["rating"] is None

        # reviewed flag
        status, _, row = request("PATCH", "/api/cuts/3", json.dumps({"reviewed": True}), json_hdr)
        assert status == 200 and b"data-reviewed" in row and b'data-review-toggle aria-pressed="true"' in row
        assert json.loads((out / "cuts.json").read_text())["cuts"][2]["reviewed"] is True
        assert request("PATCH", "/api/cuts/3", json.dumps({"reviewed": "yes"}), json_hdr)[0] == 400

        # CSV export for the editor: the requested clips, in that order; all without ?clips
        status, hdrs, data = request("GET", "/api/export.csv?clips=2,1")
        assert status == 200 and hdrs["Content-Type"].startswith("text/csv")
        assert 'attachment; filename="synthetic_editor.csv"' == hdrs["Content-Disposition"]
        import csv
        table = list(csv.DictReader(data.decode("utf-8-sig").splitlines()))
        assert [r["Clip"] for r in table] == [saved[1]["filename"], after["filename"]]
        assert (table[0]["Rating"], table[0]["Notes"], table[1]["Scene"]) == ("like", "nice, focus ok", "99")
        assert list(table[0]) == ["Clip", "Scene", "Take", "Rating", "Notes"]
        status, _, data = request("GET", "/api/export.csv")
        assert len(list(csv.DictReader(data.decode("utf-8-sig").splitlines()))) == len(synth.TAKES)
        assert request("GET", "/api/export.csv?clips=x")[0] == 400

        # clearing a value
        status, _, _ = request("PATCH", "/api/cuts/1", json.dumps({"fields": {"director": ""}}), json_hdr)
        assert status == 200
        assert json.loads((out / "cuts.json").read_text())["cuts"][0]["fields"]["director"]["value"] is None

        # bad input and cross-site requests are refused, nothing changes
        assert request("PATCH", "/api/cuts/1", json.dumps({"fields": {"nope": "x"}}), json_hdr)[0] == 400
        assert request("PATCH", "/api/cuts/999", json.dumps({"fields": {"scene": "1"}}), json_hdr)[0] == 400
        assert request("PATCH", "/api/cuts/1", "{}", {"Content-Type": "text/plain"})[0] == 415
        evil = {**json_hdr, "Origin": "https://evil.example"}
        assert request("PATCH", "/api/cuts/1", json.dumps({"fields": {"scene": "1"}}), evil)[0] == 403
        assert request("GET", "/", headers={"Host": "evil.example"})[0] == 403
        assert json.loads((out / "cuts.json").read_text())["cuts"][0]["fields"]["scene"]["value"] == "99"

        # byte ranges, so the browser can seek in clips
        clip = f"/clips/{after['filename']}"
        size = (out / "clips" / after["filename"]).stat().st_size
        status, hdrs, data = request("GET", clip, headers={"Range": "bytes=10-19"})
        assert status == 206 and len(data) == 10 and hdrs["Content-Range"] == f"bytes 10-19/{size}"
        assert request("GET", clip, headers={"Range": f"bytes={size + 5}-"})[0] == 416
    finally:
        server.shutdown()
        server.server_close()
