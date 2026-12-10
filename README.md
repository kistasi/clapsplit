# clapsplit

Split long recordings (2 h+ MP4s of concatenated takes) at every clapperboard,
read what is written on the slate, and review the takes in the browser: fix
slate values, like or dislike takes, write notes, and export a CSV for the editor.

```
shoot_clips/
├── cuts.json           # editable cut list (see "Fixing OCR errors")
│                       #   + the script supervisor's notes, with --script / clapsplit notes
├── clapsplit.log
├── clips/S4-1_T2_019.mp4 …
└── assets/slate_019.jpg, slate_crop_019.jpg, strip_019.jpg …
```

When a run finishes, the review page opens at `http://127.0.0.1:8000/` (see
"Reviewing in the browser"); `clapsplit serve FOLDER` brings it back later.

## How it works

1. **Audio**: ffmpeg streams mono 16 kHz PCM in 60 s chunks (the file is never
   loaded into RAM) into a librosa onset-strength envelope. Peaks above
   `--onset-threshold` (a robust z-score, see below) become clap candidates.
2. **Visual verification**: for each candidate, frames from ±2 s are piped
   out of ffmpeg at 4 fps, downscaled to 960 px. A `SlateDetector` looks for a
   slate. Candidates without one are dropped (unless `--audio-only`).
   Candidates are checked strongest first, and anything within `--min-gap`
   (10 s) of an accepted clap is skipped without decoding.
3. **OCR**: the sharpest frame (Laplacian variance) showing the slate *before*
   the clap is decoded at full resolution. The slate is cropped, deskewed,
   contrast-boosted and run through OCR. Labels (SCENE, TAKE, ROLL, PROD,
   DIRECTOR, CAMERA/DOP, DATE) are fuzzy-matched with rapidfuzz, then values
   are found by layout: below the label for roll/scene/take, to the right
   for the others. Each field gets a confidence score.
4. **Burn-in cross-check** (optional): if the picture carries a burned-in clip
   name such as `SC04_SH01_T02.sync.01`, it is matched with `--burnin-regex`
   and used to confirm, fill or flag scene and take.
5. **Cutting** at `clap − pre-roll` (1 s), so every clip opens on its slate.
   `ffmpeg -c copy` by default; `--accurate` re-encodes with
   `h264_videotoolbox`.
6. **Review**: per clip, the slate frame, a slate crop and a 5-frame preview strip are
   saved, and a local web server shows the review page (Jinja2, inline CSS/JS, dark mode).

## Setup (Apple Silicon, native arm64)

```bash
brew install ffmpeg uv
cd clapsplit
uv venv --python 3.12          # 3.11–3.13; librosa/numba lag behind the newest Python
source .venv/bin/activate
uv pip install -r requirements.txt
```

Or let `./start.sh` do it: it creates `.venv` on first run, reinstalls when
`requirements.txt` or `pyproject.toml` change, and then runs clapsplit:

```bash
./start.sh                          # review the most recent output folder
./start.sh shoot_clips     # review this folder
./start.sh shoot.mp4 -v    # split a recording (any clapsplit options)
```

Check that you're on arm64 Python: `python -c "import platform; print(platform.machine())"`
should print `arm64`.

On Linux/Windows, uncomment `paddleocr` + `paddlepaddle` (or `easyocr`) in
`requirements.txt`. Apple Vision (`ocrmac`) is macOS only.

## Usage

```bash
# everything in one go: detect, read, cut, then open the review page  ->  shoot_clips/
python -m clapsplit shoot.mp4
python -m clapsplit shoot.mp4 --no-serve     # just cut; review later with `clapsplit serve`

# review first (recommended for long shoots)
python -m clapsplit shoot.mp4 --dry-run -o out   # slate images + what was read; nothing cut yet
$EDITOR out/cuts.json                 # fix mistakes (or fix them on the review page)
python -m clapsplit --from-json out/cuts.json

# frame-accurate cuts (re-encode with VideoToolbox), or pick another encoder
python -m clapsplit in.mp4 --accurate
python -m clapsplit in.mp4 --accurate --encoder libx264

# no slate visible (e.g. sound-only claps, or slate out of frame): trust the audio
python -m clapsplit in.mp4 --audio-only

# more output
python -m clapsplit in.mp4 -v
```

After `uv pip install -e .` the command is also available as `clapsplit`.

Useful options (`--help` lists all):

| option | default | meaning |
|---|---|---|
| `--onset-threshold` | 30 | clap sensitivity (robust z-score) |
| `--min-gap` | 10 | minimum seconds between claps |
| `--pre-roll` | 1.0 | seconds kept before the clap |
| `--window` | 2.0 | ± seconds searched for the slate around a clap |
| `--detector` | auto | `text` (OCR keywords), `opencv`, `yolo` |
| `--ocr` | auto | `vision` (macOS), `paddle`, `easyocr`, `none` |
| `--ocr-lang` | – | language hints, e.g. `en-US,hu-HU` |
| `--low-confidence` | 0.6 | fields below this are highlighted |
| `--burnin-regex` | `SC..._SH..._T...` | burned-in clip name pattern; `''` disables |
| `--no-hwaccel` | off | disable VideoToolbox decoding |
| `--no-serve` | off | don't start the review server when done |
| `--port` / `--no-open` | 8000 / off | review server port; don't open a browser |

## Tuning the onset threshold

The detector computes an onset-strength envelope (spectral flux, 10 ms hops)
and normalises it as a robust z-score: `(value − median) / MAD`. A clap is a
broadband transient far above the room tone, so on a typical shoot claps
score 40–130, while speech and footsteps mostly stay under 30.

* **Claps missed?** Run with `-v` and look in `clapsplit.log`. Every candidate
  is logged as `clap at …` or `reject … no slate` with its z-score. If a clap
  is not in the list at all, lower `--onset-threshold` (20, then 15). If it is
  listed as rejected, the problem is visual: increase `--window`, or use
  `--audio-only`.
* **Too many false clips?** Only happens with `--audio-only` (otherwise the
  slate check filters them). Raise the threshold (40–60), or raise `--min-gap`
  if two claps land close together (e.g. a second sticks).
* Lower thresholds cost time, not accuracy: each extra candidate is one
  short decode plus OCR (~0.5 s). Candidates near an accepted clap are free.

## Reviewing in the browser

```bash
clapsplit serve shoot_clips     # opens http://127.0.0.1:8000/
```

A run ends by starting this server (Ctrl-C stops it). No `index.html` or CSV is
written into the folder: the page is generated from `cuts.json` on every load.

**Two modes**, switched at the left of the toolbar (the browser remembers the
choice; a dry run starts in Scan):

* **Scan slates** is for checking the OCR: slate image, scene, take, roll, date,
  details (production, director, camera, preview strip, raw OCR), start
  timecode, duration, OCR confidence and the clip. **Tab** steps through the
  slate values, selecting each so typing replaces it. *Low confidence only*
  filters here.
* **Review clips** is for watching and rating: only scene, take, duration,
  script notes, the clip and the Review column. The rating filters live here.

**Rating and notes.** Each clip has 👍 / 👎 buttons (click again to clear) and a
notes box that saves as you type. Both go into `cuts.json` (`"rating"`:
`"like"`/`"dislike"`/`null`, `"notes"`) and survive `--from-json`. *Liked only*
and *Hide disliked* filter the list; the search box also finds notes.

**Reviewing with the keyboard.** In Review mode the Review column (last) has ▶ play/pause,
👍, 👎 and ✓ *Reviewed*, with the notes box below. These are the only things in
the table that **Tab** / **Shift+Tab** reach, clip by clip; slate values and video
controls are reached by clicking. The arrow keys move around them as a grid:
**←** / **→** step like Shift+Tab / Tab, **↓** goes from the buttons to the notes
and on to the next clip's buttons (back on the button you last used), **↑** the
other way. In the notes the arrows move the caret as usual and only leave the box
from its very start (← / ↑) or end (→ / ↓).
**Space** presses the focused button. One clip plays at a time. The clip you clicked
or tabbed into is highlighted as selected. Rating a clip also marks it reviewed;
`"reviewed": true` is saved in `cuts.json`. *Hide reviewed* filters them out, but
the selected clip stays on screen until you move on.

**Export CSV** downloads `<source>_editor.csv` for the editor: the clips currently
shown, in the order shown (so filter to *Liked only* first to send just the
selects). Columns: clip file name, scene, take, rating, notes. UTF-8 with BOM so
Excel reads accents; scenes like `2/1` are kept as text, not dates.

**Fixing OCR errors.** Every slate value (scene, take, roll, date, production, director, camera) is
editable in Scan mode: click it (or Tab to it), type, **Enter** or **Tab** saves, **Esc** cancels; clear a
value to mark it as not read. Each change is written immediately:

* `cuts.json` gets the value with `"source": "manual"` and confidence 1.0;
* if scene or take changed, the clip in `clips/` is renamed
  (`S{scene}_T{take}_{index}.mp4`), nothing is re-cut;

The server only listens on 127.0.0.1 and refuses requests from other sites.
It reads the source video's frame rate for timecodes; if the video has moved
since the run, pass `--source path/to/video.mp4`. Use `--port` to change the
port and `--no-open` to skip opening the browser.

Skipping or adding claps and moving cut points still go through `cuts.json`
(below), since those need the clips re-cut.

## Script supervisor's notes

```bash
clapsplit notes shoot_clips script_notes.pdf   # on an existing output folder
clapsplit shoot.mp4 --script script_notes.pdf  # or as part of a run
```

Reads the continuity sheets (the Hungarian form: one page per setup, *KÉP/BEÁLLÍTÁS*,
with a *Csapó / Megjegyzés / Idő* table) and attaches each take's notes to its clip.
Per sheet: setup, day, date, location, roll, lens, filter, stop, the circled
INT/EXT, time of day and sync/MOS, and the *KÉP*, *HANG* and *Megjegyzés* boxes.
Per take: number, **circled** (the take to use), pick-up (`PU`), note and duration.

* **Take numbers** come from the PDF's own handwriting-recognition text layer
  (iPad sheets carry one), which reads lone digits far better than OCR. Takes are
  numbered through the shoot, so misreads are repaired from the sequence; a number
  that was inferred rather than read is marked `"inferred": true`.
* **Circles** are found from the text layer (⑦) and from the ink: a number is
  circled when strokes surround it.
* **Notes and header values** are OCR'd per cell with Apple Vision (it has no
  Hungarian model, so `de-DE,cs-CZ,en-US` hints are used, `--ocr-lang` to change).
  Handwriting OCR is rough, so every take also gets an image of its handwritten row:
  the report shows it next to the text, and clicking it opens the whole sheet.
* **Matching**: by take number, preferring the clip whose slate scene equals the
  sheet's setup. When they differ the report says so (*sheet says 3/2*): usually a
  wrong slate. Notes with no clip (false takes, takes without a clap) and clips
  without notes are listed in the log and the report header.

The review page gets a *Script notes* column and a *Circled takes only* filter; the
editor CSV gets `Circled` and `Script note` columns. In `cuts.json` the sheets are stored
under `script` and each clip's notes under its own `script`. After correcting a scene
or take (`clapsplit serve` re-matches automatically, or edit `cuts.json` and run
`clapsplit notes FOLDER` without a PDF) the notes follow the corrected take.

Needs a PDF with a text layer for the printed form (exported from an iPad/PDF form);
plain scans of paper sheets are not supported yet.

## Fixing OCR errors (JSON round-trip)

`--dry-run` writes `cuts.json` and every slate image, and opens the review page. Each cut looks like:

```json
{
  "index": 3,
  "timestamp": 241.53,        // clap time in seconds: the cut is timestamp − pre_roll
  "skip": false,              // true = this was not a real clap; the previous clip runs through
  "confidence": 0.71,
  "fields": {
    "scene": {"value": "2/1", "confidence": 0.97, "source": "ocr+burnin"},
    "take":  {"value": "35",  "confidence": 0.42, "source": "ocr"},
    ...
  },
  "raw_ocr": "PROD.\nNIGHTFALL\nROLL\nA101 ...",
  ...
}
```

Edit freely, then run `--from-json cuts.json`:

* change a value: `"take": {"value": "36", ...}`, or simply `"take": "36"`;
* drop a false clap: `"skip": true` (or delete the entry);
* add a missed clap: append `{"index": 99, "timestamp": 1234.5}` with the
  fields you know (the list is re-sorted and renumbered);
* shift a cut: change `timestamp`. `start`/`end` are recomputed from the
  timestamps, so editing them has no effect;
* change the pre-roll for all clips: `"pre_roll"` at the top, or `--pre-roll`.

Filenames are regenerated from the fields (`S{scene}_T{take}_{index}.mp4`,
or `clip_{index}.mp4` if scene/take is missing), and the assets and HTML are
rebuilt.

## Slate detectors

`SlateDetector` is a small interface (`detect(frame) -> SlateBox | None`):

* **`text`** (default when OCR is available): reads the frame with the OCR
  backend and accepts it when ≥ 2 printed slate words (SCENE, TAKE, ROLL,
  PROD, DIRECTOR, CAMERA, DATE, …) are present. With Apple Vision this costs
  ~45 ms per frame. On the test footage it had no false positives, and it
  copes with white walls, mixed light and partly hidden boards.
* **`opencv`**: classic CV (no OCR needed). It finds bright regions full of
  dark strokes (black-hat transform), fits rotated rectangles, and scores
  them for the striped clapper bar along the top edge. It works well on clean,
  high-contrast slates (the synthetic test), but on real handheld footage
  white walls behind the board and mixed lighting make it unreliable. That's
  why `text` is the default.
* **`yolo`**: `--detector yolo --yolo-model slate.pt` loads an ultralytics
  model with a `slate` class and runs it on `mps` (Apple GPU) or CPU. The
  slate frames in `assets/` are a ready-made start for a training set.

## Performance (MacBook Air M4, 16 GB)

* ffmpeg decodes with `-hwaccel videotoolbox`; only low-fps, downscaled frames
  are piped into Python, and full-resolution frames are decoded only for the
  frame chosen for OCR.
* Audio is processed in 60 s chunks with 1 s context on each side, so peak RAM
  stays far below the 4 GB budget regardless of file length.
* Free disk space is checked before cutting. Stream copy needs roughly the
  size of the source.

## Tests

```bash
pytest -q
```

`tests/synth.py` renders a 2-minute video with ffmpeg: PIL-drawn slates
(SCENE 12 / TAKE 3, …) shown before sharp clicks at known times, plus clicks
*without* a slate that must be rejected. The tests check that claps are found
within ±100 ms, that scene, take and roll are read correctly, that a
dry-run → edit → `--from-json` round-trip works, that the review page lists
every clip and links only to files that exist, and that edits, ratings, notes
and the CSV export work through the server. Run `python tests/synth.py
out.mp4` to get the video for manual testing.

## Known limitations

* **Handwriting**: OCR engines are trained mostly on print. Clear block
  capitals read well; joined-up writing, small digits and fat markers less
  so. `1`/`7`, `4`/`9` and `0`/`6` are the usual confusions. Check the
  highlighted fields, or rely on a burned-in clip name when there is one.
* **Digital (timecode) slates**: the LED timecode is not read, and the
  board may not carry printed labels the `text` detector can find. Use
  `--audio-only` and fix names in JSON.
* **Motion blur**: the sharpest frame before the clap is chosen, but a slate
  swung through the frame may never be sharp. Such fields come out empty or
  low-confidence.
* **Tail slates / upside-down boards**: the clap marks the start of the clip
  that follows it, so a tail slate becomes a short clip of its own (skip it in
  JSON). Upside-down text is not read.
* **Stream copy cuts at keyframes**: with `-c copy` a clip starts at the
  keyframe at or before `clap − pre-roll` (up to one GOP earlier). Use
  `--accurate` for exact frames.
* Material before the first clap is not exported.
* Several claps within `--min-gap` (second sticks) count as one.
