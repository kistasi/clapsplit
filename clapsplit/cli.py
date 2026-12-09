"""Command-line entry point."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from tqdm.contrib.logging import logging_redirect_tqdm

from clapsplit import __version__
from clapsplit.cutter import DEFAULT_ENCODER, DiskSpaceError, cut_clips
from clapsplit.ffmpeg_utils import FFmpegError, HWAccel, probe, require_ffmpeg
from clapsplit.models import CutList
from clapsplit.parse_fields import DEFAULT_BURNIN_REGEX

log = logging.getLogger("clapsplit")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="clapsplit",
        description="Split long recordings at each clapperboard, read the slates, review them in the browser.",
        epilog="To review an output folder again later: clapsplit serve OUTPUT_FOLDER. "
               "To attach the script supervisor's notes later: clapsplit notes OUTPUT_FOLDER NOTES.pdf",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input", nargs="?", type=Path, help="source video (optional with --from-json)")
    p.add_argument("-o", "--output", type=Path, help="output folder (default: <input stem>_clips)")

    g = p.add_argument_group("review")
    g.add_argument("--dry-run", action="store_true", help="detect and read slates, write cuts.json, cut nothing")
    g.add_argument("--from-json", type=Path, metavar="CUTS_JSON", help="cut using a (hand-edited) cuts.json")

    g = p.add_argument_group("audio")
    g.add_argument("--onset-threshold", type=float, default=30.0,
                   help="clap sensitivity: robust z-score of the onset envelope. Lower = more candidates")
    g.add_argument("--min-gap", type=float, default=10.0, help="minimum seconds between two claps")

    g = p.add_argument_group("slate detection / OCR")
    g.add_argument("--audio-only", action="store_true", help="keep every audio hit, even without a visible slate")
    g.add_argument("--detector", choices=["auto", "text", "opencv", "yolo"], default="auto",
                   help="slate detector; auto = OCR-based 'text' when an OCR backend exists, else 'opencv'")
    g.add_argument("--yolo-model", type=Path, help="weights for --detector yolo")
    g.add_argument("--window", type=float, default=2.0, help="seconds around each clap searched for the slate")
    g.add_argument("--ocr", choices=["auto", "vision", "paddle", "easyocr", "none"], default="auto",
                   help="OCR backend; auto = Apple Vision on macOS, else PaddleOCR, then EasyOCR")
    g.add_argument("--ocr-lang", default=None,
                   help="comma-separated OCR language hints, e.g. en-US,hu-HU")
    g.add_argument("--low-confidence", type=float, default=0.6, help="fields below this are flagged")
    g.add_argument("--burnin-regex", default=DEFAULT_BURNIN_REGEX,
                   help="regex for a burned-in clip name used to cross-check scene/take "
                        "(named groups scene, shot, take); '' to disable")

    g = p.add_argument_group("script notes")
    g.add_argument("--script", type=Path, metavar="PDF",
                   help="script supervisor's notes (PDF of continuity sheets) to attach to the takes")
    g.add_argument("--script-ocr-lang", default=None,
                   help="OCR language hints for the handwritten notes (default: de-DE,cs-CZ,en-US)")

    g = p.add_argument_group("cutting")
    g.add_argument("--pre-roll", type=float, default=None,
                   help="seconds kept before each clap (default 1.0, or the value in --from-json)")
    g.add_argument("--accurate", action="store_true", help="re-encode for frame-accurate cuts (default: stream copy)")
    g.add_argument("--encoder", default=DEFAULT_ENCODER, help="video encoder for --accurate")
    g.add_argument("--no-hwaccel", action="store_true", help="disable VideoToolbox hardware decoding")

    g = p.add_argument_group("review page")
    g.add_argument("--no-serve", action="store_true",
                   help="don't start the review server when done (run `clapsplit serve FOLDER` later)")
    g.add_argument("--port", type=int, default=8000, help="review server port (the next free one if taken)")
    g.add_argument("--no-open", action="store_true", help="don't open a browser")

    g = p.add_argument_group("output")
    g.add_argument("-v", "--verbose", action="store_true", help="debug logging on the console")
    g.add_argument("--no-progress", action="store_true", help="hide progress bars")
    g.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def setup_logging(outdir: Path, verbose: bool) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    logfile = outdir / "clapsplit.log"
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    for h in list(root.handlers):
        root.removeHandler(h)
    fh = logging.FileHandler(logfile, mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    ch = logging.StreamHandler(sys.stderr)
    ch.setLevel(logging.DEBUG if verbose else logging.INFO)
    ch.setFormatter(logging.Formatter("%(levelname)s %(message)s" if verbose else "%(message)s"))
    root.addHandler(fh)
    root.addHandler(ch)
    for noisy in ("numba", "PIL", "matplotlib", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return logfile


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["serve"]:
        from clapsplit.serve import main as serve_main

        return serve_main(argv[1:])
    if argv[:1] == ["notes"]:
        from clapsplit.script_notes import main as notes_main

        return notes_main(argv[1:])
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except (FFmpegError, DiskSpaceError, FileNotFoundError, ValueError, RuntimeError) as e:
        log.error("error: %s", e)
        return 1
    except KeyboardInterrupt:
        log.error("interrupted")
        return 130


def run(args: argparse.Namespace) -> int:
    require_ffmpeg()
    HWAccel.enabled = not args.no_hwaccel

    cutlist: CutList | None = None
    if args.from_json:
        cutlist = CutList.load(args.from_json)
        src = args.input or Path(cutlist.source)
    elif args.input:
        src = args.input
    else:
        raise ValueError("give an input video, or --from-json cuts.json")
    if not src.exists():
        raise FileNotFoundError(f"input not found: {src}")
    if args.script is not None and not args.script.is_file():
        raise FileNotFoundError(f"script notes not found: {args.script}")

    outdir = args.output or (args.from_json.parent if args.from_json else src.with_name(src.stem + "_clips"))
    logfile = setup_logging(outdir, args.verbose)
    progress = not args.no_progress
    log.info("clapsplit %s: %s -> %s", __version__, src, outdir)
    t0 = time.time()

    info = probe(src)
    log.info("source: %.1f s, %dx%d @ %.3f fps, %.2f GB", info.duration, info.width, info.height,
             info.fps, info.size_bytes / 1e9)
    if not info.has_audio and not args.from_json:
        raise ValueError("source has no audio track: clap detection needs audio")

    # imported late so `--help` stays fast (librosa/numba import is slow)
    from clapsplit.pipeline import Analyzer, Settings, prepare_from_json

    assets_dir = outdir / "assets"
    clips_dir = outdir / "clips"
    low_conf = args.low_confidence

    with logging_redirect_tqdm():
        if cutlist is not None:
            if cutlist.settings.get("low_confidence") is not None and args.low_confidence == 0.6:
                low_conf = float(cutlist.settings["low_confidence"])
            cuts = prepare_from_json(cutlist, src, info, assets_dir, args.pre_roll, progress)
            log.info("from %s: %d clips", args.from_json, len(cuts))
            pre_roll = cutlist.pre_roll if args.pre_roll is None else args.pre_roll
            # skipped entries stay in the file (after the active ones) so the edit can be undone
            skipped = [c for c in cutlist.cuts if c.skip]
            cutlist = CutList(
                str(src), info.duration, pre_roll, cutlist.generated, cuts + skipped, cutlist.settings,
                script=cutlist.script,
            )
            if cutlist.script and args.script is None:
                from clapsplit.script_notes import assign_notes

                assign_notes(cutlist)  # scene/take may have been edited
            cutlist.save(outdir / "cuts.json")
        else:
            from clapsplit.ocr import get_backend
            from clapsplit.slate_detect import get_detector

            langs = [s.strip() for s in args.ocr_lang.split(",")] if args.ocr_lang else None
            ocr = get_backend(args.ocr, langs)
            detector = None
            try:
                detector = get_detector(args.detector, args.yolo_model, ocr)
            except (ValueError, RuntimeError) as e:
                if not args.audio_only:
                    raise
                log.warning("no slate detector (%s); continuing audio-only", e)
            log.info("detector: %s, OCR: %s", getattr(detector, "name", "none"), getattr(ocr, "name", "none"))
            settings = Settings(
                onset_threshold=args.onset_threshold,
                min_gap=args.min_gap,
                pre_roll=1.0 if args.pre_roll is None else args.pre_roll,
                window=args.window,
                audio_only=args.audio_only,
                burnin_regex=args.burnin_regex,
                low_confidence=low_conf,
                progress=progress,
            )
            cutlist = Analyzer(src, info, settings, detector, ocr).run(assets_dir)
            cuts = cutlist.cuts
            cutlist.save(outdir / "cuts.json")
            log.info("wrote %s (%d clips)", outdir / "cuts.json", len(cuts))

        if not cuts:
            log.warning("no claps found. Try a lower --onset-threshold, or --audio-only.")

        if args.script is not None:
            from clapsplit.script_notes import DEFAULT_OCR_LANGS, apply_script, get_ocr

            notes_ocr = get_ocr(args.ocr, args.script_ocr_lang or DEFAULT_OCR_LANGS)
            log.info("reading script notes %s", args.script)
            apply_script(cutlist, args.script, notes_ocr, assets_dir, progress)
            cutlist.save(outdir / "cuts.json")

        if args.dry_run:
            log.info("dry run: nothing cut. Review the slates, fix %s, then rerun with --from-json %s",
                     outdir / "cuts.json", outdir / "cuts.json")
        elif cuts:
            cut_clips(src, info, cuts, clips_dir, accurate=args.accurate, encoder=args.encoder, progress=progress)
            log.info("wrote %d clips to %s", len(cuts), clips_dir)

    flagged = sum(1 for c in cuts if c.confidence < low_conf)
    log.info("done in %.0f s. %d clip(s) with low OCR confidence. Log: %s", time.time() - t0, flagged, logfile)
    if args.no_serve:
        log.info("review with: clapsplit serve %s", outdir)
        return 0
    from clapsplit.serve import Project, run_server

    return run_server(Project(outdir.resolve(), src), args.port, open_browser=not args.no_open)


if __name__ == "__main__":
    raise SystemExit(main())
