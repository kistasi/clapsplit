#!/usr/bin/env bash
# Start clapsplit: set up the environment if needed, then run.
#
#   ./start.sh                      review the most recent *_clips folder (or the only one)
#   ./start.sh FOLDER               review an output folder (one with cuts.json)
#   ./start.sh VIDEO.mp4 [opts]     split a recording, then open the review page
#   ./start.sh serve|notes ...      any clapsplit command, passed through as is
#
# Extra options are passed to clapsplit (e.g. ./start.sh FOLDER --port 8080).
set -euo pipefail

cd "$(dirname "$0")"
VENV=.venv
PY="$VENV/bin/python"
STAMP="$VENV/.requirements.sha"

die() { echo "start.sh: $*" >&2; exit 1; }

command -v ffmpeg >/dev/null || die "ffmpeg not found (brew install ffmpeg)"
command -v ffprobe >/dev/null || die "ffprobe not found (brew install ffmpeg)"

# Virtualenv: create it on first run, reinstall when requirements.txt changes.
if [[ ! -x "$PY" ]]; then
    echo "Creating $VENV ..."
    if command -v uv >/dev/null; then
        uv venv --python 3.12 "$VENV"
    else
        python3 -m venv "$VENV"
    fi
fi

want=$(shasum requirements.txt pyproject.toml | shasum | cut -d' ' -f1)
if [[ ! -f "$STAMP" || "$(cat "$STAMP")" != "$want" ]]; then
    echo "Installing dependencies ..."
    if command -v uv >/dev/null; then
        uv pip install --python "$PY" -q -r requirements.txt -e .
    else
        "$PY" -m pip install -q -r requirements.txt -e .
    fi
    echo "$want" > "$STAMP"
fi

run() { exec "$PY" -m clapsplit "$@"; }

# No arguments: review the most recently modified output folder.
if [[ $# -eq 0 ]]; then
    latest=$(ls -td -- */cuts.json 2>/dev/null | head -n1 || true)
    [[ -n "$latest" ]] || { "$PY" -m clapsplit --help; exit 1; }
    run serve "$(dirname "$latest")"
fi

case "$1" in
    serve|notes|-*) run "$@" ;;
esac

if [[ -d "$1" ]]; then
    [[ -f "$1/cuts.json" ]] || die "$1 has no cuts.json"
    run serve "$@"
fi

[[ -f "$1" ]] || die "no such file or folder: $1"
run "$@"
