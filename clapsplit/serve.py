"""`clapsplit serve`: review an output folder in the browser.

A small local web server (standard library only). It serves the folder's files and the review
page, where every slate field is editable and each clip can be liked or disliked and given
notes and ticked off as reviewed. Every change is written straight to cuts.json (corrected values with source "manual");
the clip is renamed when scene/take change. /api/export.csv gives the editor's CSV.
"""

from __future__ import annotations

import argparse
import errno
import json
import logging
import mimetypes
import os
import re
import threading
import webbrowser
from email.utils import formatdate
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import parse_qs, urlsplit

from clapsplit.cutter import assign_filenames
from clapsplit.ffmpeg_utils import FFmpegError, probe
from clapsplit.models import FIELD_NAMES, RATINGS, Cut, CutList, FieldValue, SourceInfo
from clapsplit.report import editor_csv, render_html, render_row
from clapsplit.script_notes import assign_notes

log = logging.getLogger("clapsplit")

MAX_VALUE_LEN = 200
MAX_NOTES_LEN = 10_000
LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]", "::1"}


class EditError(ValueError):
    """A request that cannot be applied (bad field, unknown clip, name clash)."""


def resolve_source(cutlist: CutList, outdir: Path, override: Path | None) -> Path:
    """The source video named in cuts.json, looked up where clapsplit usually leaves it."""
    if override is not None:
        candidates = [override]
    else:
        src = Path(cutlist.source)
        candidates = [src] if src.is_absolute() else [src, outdir.parent / src, outdir.parent / src.name]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        f"source video {cutlist.source!r} not found (needed for frame rate and timecodes); "
        "pass it with --source"
    )


class Project:
    """An output folder: cuts.json plus the clips, assets and reports generated from it."""

    def __init__(self, outdir: Path, source: Path | None = None) -> None:
        self.outdir = outdir
        self.json_path = outdir / "cuts.json"
        if not self.json_path.is_file():
            raise FileNotFoundError(f"no cuts.json in {outdir}: run clapsplit on a video first")
        self.cutlist = CutList.load(self.json_path)
        self.info: SourceInfo = probe(resolve_source(self.cutlist, outdir, source))
        self.low_conf = float(self.cutlist.settings.get("low_confidence") or 0.6)
        self.lock = threading.Lock()

    @property
    def cuts(self) -> list[Cut]:
        return [c for c in self.cutlist.cuts if not c.skip]

    @property
    def dry_run(self) -> bool:
        """True until the clips have been cut (a --dry-run folder)."""
        clips = self.outdir / "clips"
        return not any((clips / c.filename).is_file() for c in self.cuts if c.filename)

    def page(self) -> str:
        with self.lock:
            return render_html(self.cuts, self.info, self.low_conf, dry_run=self.dry_run, script=self.cutlist.script)

    def export_csv(self, order: list[int] | None = None) -> str:
        """The editor's CSV: the clips numbered in `order` (the page's filtered, sorted view), or all."""
        with self.lock:
            cuts = self.cuts
            if order is not None:
                by_index = {c.index: c for c in cuts}
                cuts = [by_index[i] for i in dict.fromkeys(order) if i in by_index]
            return editor_csv(cuts, self.info)

    @property
    def export_name(self) -> str:
        return f"{Path(self.cutlist.source).stem or 'clips'}_editor.csv"

    def save(self) -> None:
        tmp = self.json_path.with_suffix(".json.tmp")
        self.cutlist.save(tmp)
        tmp.replace(self.json_path)

    def update(self, index: int, body: Any) -> str:
        """Apply a change to clip `index`, persist it, return the new table row. `body` holds any of
        {"fields": {name: value}}, {"rating": "like" | "dislike" | null}, {"notes": text}, {"reviewed": bool}."""
        keys = {"fields", "rating", "notes", "reviewed"}
        if not isinstance(body, dict) or not (keys & body.keys()):
            raise EditError('expected "fields", "rating", "notes" or "reviewed"')
        unknown = body.keys() - keys
        if unknown:
            raise EditError(f"unknown key {sorted(unknown)[0]!r}")
        fields = body.get("fields", {})
        if not isinstance(fields, dict):
            raise EditError('"fields" must be {name: value}')
        clean: dict[str, str] = {}
        for k, v in fields.items():
            if k not in FIELD_NAMES:
                raise EditError(f"unknown field {k!r}")
            if v is not None and not isinstance(v, str):
                raise EditError(f"{k}: value must be a string")
            clean[k] = " ".join((v or "").split())[:MAX_VALUE_LEN]
        if "rating" in body and body["rating"] not in (None, "", *RATINGS):
            raise EditError(f"rating must be one of {', '.join(RATINGS)} or null")
        if "notes" in body and body["notes"] is not None and not isinstance(body["notes"], str):
            raise EditError("notes must be a string")
        if "reviewed" in body and not isinstance(body["reviewed"], bool):
            raise EditError("reviewed must be true or false")

        with self.lock:
            cuts = self.cuts
            cut = next((c for c in cuts if c.index == index), None)
            if cut is None:
                raise EditError(f"no clip #{index}")
            dry_run = self.dry_run
            for k, v in clean.items():
                cut.fields[k] = FieldValue(value=v or None, confidence=1.0 if v else 0.0, source="manual")
            if "rating" in body:
                cut.rating = body["rating"] or None
            if "notes" in body:
                cut.notes = (body["notes"] or "").strip()[:MAX_NOTES_LEN]
            if "reviewed" in body:
                cut.reviewed = body["reviewed"]
            if self.cutlist.script and {"scene", "take"} & clean.keys():
                assign_notes(self.cutlist)  # the script notes follow the corrected take

            try:
                old_names = {c.index: c.filename for c in cuts}
                assign_filenames(cuts)
                if not dry_run:
                    self._rename_clips(cuts, old_names)
                self.save()
            except Exception:
                self.cutlist = CutList.load(self.json_path)  # drop the half-applied edit
                raise
            changes = [f"{k}={v!r}" for k, v in clean.items()]
            changes += [f"{k}={body[k]!r}" for k in ("rating", "notes", "reviewed") if k in body]
            log.info("clip %03d: %s", index, ", ".join(changes))
            return render_row(cuts, index, self.info, self.low_conf, dry_run=dry_run, script=self.cutlist.script)

    def _rename_clips(self, cuts: list[Cut], old_names: dict[int, str]) -> None:
        clips = self.outdir / "clips"
        moves = [
            (clips / old_names[c.index], clips / c.filename)
            for c in cuts
            if old_names[c.index] and c.filename != old_names[c.index] and (clips / old_names[c.index]).is_file()
        ]
        if not moves:
            return
        leaving = {src.name.lower() for src, _ in moves}
        for _, dst in moves:
            if dst.exists() and dst.name.lower() not in leaving:
                raise EditError(f"clips/{dst.name} already exists")
        # two steps, so swapping names between clips cannot overwrite one
        staged = []
        for i, (src, dst) in enumerate(moves):
            tmp = src.with_name(f".renaming-{i}-{src.name}")
            src.rename(tmp)
            staged.append((tmp, dst))
        for tmp, dst in staged:
            tmp.rename(dst)
            log.info("renamed clip -> %s", dst.name)


class Handler(SimpleHTTPRequestHandler):
    """Static files with byte ranges (video seeking), the editable index and the edit API."""

    project: Project

    def __init__(self, *args: Any, project: Project, **kwargs: Any) -> None:
        self.project = project
        self._range_len: int | None = None
        super().__init__(*args, directory=str(project.outdir), **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        log.debug("%s %s", self.address_string(), format % args)

    def _local_request(self) -> bool:
        # refuse other host names (DNS rebinding) and cross-site writes
        host = (self.headers.get("Host") or "").lower()
        hostname = host.rsplit(":", 1)[0] if not host.startswith("[") else host.split("]")[0] + "]"
        if hostname not in LOCAL_HOSTS:
            return False
        origin = self.headers.get("Origin")
        return origin is None or urlsplit(origin).netloc.lower() == host

    def _send_text(
        self, status: int, body: str, ctype: str = "text/plain; charset=utf-8", download: str | None = None
    ) -> None:
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def do_GET(self) -> None:
        if not self._local_request():
            return self._send_text(HTTPStatus.FORBIDDEN, "forbidden")
        url = urlsplit(self.path)
        if url.path in ("/", "/index.html"):
            return self._send_text(HTTPStatus.OK, self.project.page(), "text/html; charset=utf-8")
        if url.path == "/api/export.csv":
            # ?clips=3,1,2 exports those clips in that order (what the page shows); none = all
            raw = parse_qs(url.query).get("clips", [None])[0]
            try:
                order = None if raw is None else [int(x) for x in raw.split(",") if x.strip()]
            except ValueError:
                return self._send_text(HTTPStatus.BAD_REQUEST, "clips must be comma-separated numbers")
            name = re.sub(r'[^\w.-]+', "_", self.project.export_name)
            return self._send_text(HTTPStatus.OK, self.project.export_csv(order), "text/csv; charset=utf-8", name)
        super().do_GET()

    def do_HEAD(self) -> None:
        if not self._local_request():
            return self._send_text(HTTPStatus.FORBIDDEN, "forbidden")
        super().do_HEAD()

    def do_PATCH(self) -> None:
        if not self._local_request():
            return self._send_text(HTTPStatus.FORBIDDEN, "forbidden")
        m = re.fullmatch(r"/api/cuts/(\d+)", urlsplit(self.path).path)
        if not m:
            return self._send_text(HTTPStatus.NOT_FOUND, "not found")
        if not (self.headers.get("Content-Type") or "").startswith("application/json"):
            return self._send_text(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send application/json")
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(min(length, 64 * 1024)) or b"{}")
            row = self.project.update(int(m[1]), body)
        except (EditError, json.JSONDecodeError, ValueError) as e:
            return self._send_text(HTTPStatus.BAD_REQUEST, str(e))
        except OSError as e:
            log.exception("saving clip %s failed", m[1])
            return self._send_text(HTTPStatus.INTERNAL_SERVER_ERROR, f"could not save: {e}")
        self._send_text(HTTPStatus.OK, row, "text/html; charset=utf-8")

    def end_headers(self) -> None:
        if self.command in ("GET", "HEAD"):
            self.send_header("Accept-Ranges", "bytes")
        super().end_headers()

    def send_head(self) -> BinaryIO | None:  # type: ignore[override]
        """Answer `Range: bytes=...` with 206 so browsers can seek in the clips."""
        self._range_len = None
        rng = self.headers.get("Range")
        path = self.translate_path(self.path)
        if not rng or not os.path.isfile(path):
            return super().send_head()
        size = os.path.getsize(path)
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
        if not m or (not m[1] and not m[2]):
            return super().send_head()  # multi-range or junk: send the whole file
        if m[1]:
            start, end = int(m[1]), min(int(m[2]) if m[2] else size - 1, size - 1)
        else:
            start, end = max(0, size - int(m[2])), size - 1
        if start >= size or start > end:
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        f = open(path, "rb")  # noqa: SIM115  (closed by the base handler)
        f.seek(start)
        self._range_len = end - start + 1
        self.send_response(HTTPStatus.PARTIAL_CONTENT)
        self.send_header("Content-Type", mimetypes.guess_type(path)[0] or "application/octet-stream")
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(self._range_len))
        self.send_header("Last-Modified", formatdate(os.path.getmtime(path), usegmt=True))
        self.end_headers()
        return f

    def copyfile(self, source: BinaryIO, outputfile: BinaryIO) -> None:  # type: ignore[override]
        try:
            if self._range_len is None:
                return super().copyfile(source, outputfile)
            left = self._range_len
            while left > 0:
                buf = source.read(min(256 * 1024, left))
                if not buf:
                    break
                outputfile.write(buf)
                left -= len(buf)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the browser stopped reading (seek, pause, closed tab)


def make_server(project: Project, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """Bind to `port`, or the next free one (up to +20); port 0 picks any free port."""
    handler = partial(Handler, project=project)
    last: OSError | None = None
    for p in [port] if port == 0 else range(port, port + 21):
        try:
            return ThreadingHTTPServer((host, p), handler)
        except OSError as e:
            if e.errno != errno.EADDRINUSE:
                raise
            last = e
    raise OSError(f"ports {port}-{port + 20} are all in use") from last


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="clapsplit serve",
        description="Review an output folder in the browser: fix slate values, rate clips, take notes, export a CSV for the editor.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("folder", nargs="?", type=Path, default=Path("."), help="output folder with cuts.json")
    p.add_argument("--source", type=Path, help="source video, if it has moved since the run")
    p.add_argument("--port", type=int, default=8000, help="port (the next free one is used if taken)")
    p.add_argument("--no-open", action="store_true", help="don't open a browser")
    p.add_argument("-v", "--verbose", action="store_true", help="log every request")
    return p


def run_server(project: Project, port: int = 8000, open_browser: bool = True) -> int:
    """Serve `project` until Ctrl-C."""
    try:
        server = make_server(project, port=port)
    except OSError as e:
        log.error("error: %s", e)
        return 1
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    log.info("reviewing %s at %s  (Ctrl-C to stop)", project.outdir, url)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("stopped")
    finally:
        server.server_close()
    return 0


def main(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    try:
        project = Project(args.folder.resolve(), args.source)
    except (FFmpegError, OSError, ValueError, RuntimeError) as e:
        log.error("error: %s", e)
        return 1
    return run_server(project, args.port, open_browser=not args.no_open)
