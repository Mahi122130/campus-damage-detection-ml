"""Turn the triage log into a sorted review queue and picture sheets for a person to check.

Reads   data/processed/triage/triage_log.csv    (never modified)
Writes, next to the log (rebuilt on every run):
    review_queue.csv     what to look at first
    sheets/sheet_001.jpg ...  the same photos in the same order, with boxes drawn

Order: high_confidence, then review (both by max_confidence, highest first), then a small
sample of no_detection photos, because this model misses damage. Photos whose review_status
is filled in are left out.

Write your verdict in the review_status column of triage_log.csv, NOT in review_queue.csv.
"log_row" is the row number to go to in Excel.

draft_severity_score (0-100) is a DRAFT for sorting ideas only. It is not an inspection
result: it uses made-up weights, and box size depends on how close the camera was.

Run from the project root:  .venv\\Scripts\\python scripts\\make_review_sheets.py
Exit codes: 0 OK | 2 wrong arguments, or log missing or unusable
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import infer_damage as base

QUEUE_FIELDS = ["queue_number", "log_row", "triage_bucket", "max_confidence",
                "draft_severity_score", "detection_count", "has_crack", "has_hole",
                "needs_human_review", "sheet", "image_path", "sha256"]

# Draft only: a hole counts more than a crack. Agree on real values with ASTU maintenance.
CLASS_WEIGHT = {"hole": 1.0, "crack": 0.6}

GRID, TILE, CAPTION = 3, 420, 46
COLOURS = {"crack": (0, 0, 255), "hole": (255, 160, 0)}      # BGR: red, blue


def draft_severity(detections, width, height):
    """0-100 for the worst detection: class weight x sqrt(share of photo) x confidence.

    The square root keeps thin cracks, whose boxes are small, from all scoring near zero.
    Returns "" when nothing was found: that means unknown, not harmless.
    """
    if not detections or not width or not height:
        return ""
    scores = []
    for d in detections:
        x1, y1, x2, y2 = d["xyxy"]
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1) / (width * height)
        scores.append(CLASS_WEIGHT[d["class"]] * min(area, 1.0) ** 0.5 * d["confidence"])
    return round(100 * max(scores), 1)


def load_rows(log_path):
    """Latest log row for each photo, with parsed values."""
    fields, raw, numbers = base.read_log(log_path)
    missing = [c for c in base.LOG_FIELDS if c not in fields]
    if missing:
        raise base.LogFileError(f"{log_path} is from an older version (no {missing[0]} column). "
                                "Run infer_damage.py with --log once to upgrade it.")
    latest = {}
    for number, r in zip(numbers, raw):
        try:
            row = {**r, "log_row": number, "found": json.loads(r["detections"]),
                   "conf": float(r["max_confidence"] or 0)}
            row["draft_severity_score"] = draft_severity(
                row["found"], float(r["width"] or 0), float(r["height"] or 0))
        except (ValueError, KeyError, TypeError) as e:
            raise base.LogFileError(f"{log_path}, row {number}: unreadable value ({e})") from e
        latest[r["sha256"] or r["image_path"]] = row          # --force adds newer rows
    return list(latest.values())


def build_queue(rows, no_detection=9):
    todo = [r for r in rows if not r["review_status"].strip()]
    queue = []
    for bucket in ("high_confidence", "review"):
        queue += sorted((r for r in todo if r["triage_bucket"] == bucket),
                        key=lambda r: (-r["conf"], r["log_row"]))
    # File hashes are as good as random, so the lowest ones are a fair sample that stays the
    # same between runs and moves on to new photos as these get reviewed.
    queue += sorted((r for r in todo if r["triage_bucket"] == "no_detection"),
                    key=lambda r: r["sha256"])[:no_detection]
    return queue, todo


def local_path(text):
    """The log may hold Windows paths and WSL paths; use whichever fits this system."""
    if sys.platform == "win32":
        m = re.match(r"/mnt/([a-z])/(.*)", text)
        return Path(f"{m[1].upper()}:/{m[2]}" if m else text)
    m = re.match(r"([A-Za-z]):[\\/](.*)", text)
    return Path(f"/mnt/{m[1].lower()}/" + m[2].replace("\\", "/") if m else text)


def write_text(img, text, x, y, scale=0.45, colour=(255, 255, 255), back=None):
    text = text.encode("ascii", "replace").decode()           # OpenCV cannot draw Amharic
    (w, h), low = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    if back is not None:
        x = int(np.clip(x, 0, max(0, img.shape[1] - w - 4)))  # keep the tag inside the photo
        y = int(np.clip(y, h + 4, img.shape[0] - low - 1))
        cv2.rectangle(img, (x, y - h - 4), (x + w + 4, y + low), back, -1)
    cv2.putText(img, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def draw_tile(row, number):
    """One photo with its boxes and a caption. Returns (tile, True if the photo was found)."""
    tile = np.full((TILE + CAPTION, TILE, 3), 30, np.uint8)
    path = local_path(row["image_path"])
    try:
        img = base.read_image(path)
    except (OSError, ValueError):
        img = None
        write_text(tile, "photo not found or unreadable", 60, CAPTION + TILE // 2)
    if img is not None:
        h, w = img.shape[:2]
        scale = min((TILE - 6) / w, (TILE - 6) / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        boxes = [(d, *(round(v * scale) for v in d["xyxy"])) for d in row["found"]]
        for d, x1, y1, x2, y2 in boxes:
            cv2.rectangle(img, (x1, y1), (x2, y2), COLOURS[d["class"]], 2)
        for d, x1, y1, x2, y2 in sorted(boxes, key=lambda b: b[0]["confidence"]):   # best tag on top
            write_text(img, f"{d['class']} {d['confidence']:.2f} {d['band'].upper()}", x1, y1,
                       back=COLOURS[d["class"]])
        x, y = (TILE - nw) // 2, CAPTION + (TILE - nh) // 2
        tile[y:y + nh, x:x + nw] = img
    severity = row["draft_severity_score"]
    write_text(tile, f"#{number}  log row {row['log_row']}  {row['triage_bucket']}"
               + (f"  draft sev {severity}" if severity != "" else ""), 2, 18)
    name = path.name if len(path.name) <= 48 else "..." + path.name[-45:]
    write_text(tile, name, 2, 38, 0.42, (170, 170, 170))
    return tile, img is not None


def write_outputs(queue, out):
    sheets = out / "sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    for old in sheets.glob("sheet_*.jpg"):                    # only files this script made
        old.unlink()
    per_sheet, unreadable = GRID * GRID, 0
    for page in range(0, len(queue), per_sheet):
        canvas = np.zeros((GRID * (TILE + CAPTION), GRID * TILE, 3), np.uint8)
        name = f"sheet_{page // per_sheet + 1:03d}.jpg"
        for k, row in enumerate(queue[page:page + per_sheet]):
            row["queue_number"], row["sheet"] = page + k + 1, name
            tile, found = draw_tile(row, page + k + 1)
            unreadable += not found
            y, x = (k // GRID) * (TILE + CAPTION), (k % GRID) * TILE
            canvas[y:y + TILE + CAPTION, x:x + TILE] = tile
        cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(sheets / name)
    with open(out / "review_queue.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, QUEUE_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(queue)
    return -(-len(queue) // per_sheet), unreadable


def count(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return value


def main(argv=None):
    ap = argparse.ArgumentParser(description="Make a review queue and picture sheets.")
    ap.add_argument("--log", type=Path, default=base.LOG_PATH, metavar="CSV")
    ap.add_argument("--out", type=Path, help="output folder (default: the folder of the log)")
    ap.add_argument("--no-detection", type=count, default=9, metavar="N",
                    help="how many no_detection photos to include (default 9)")
    args = ap.parse_args(argv)
    out = args.out or args.log.parent
    try:
        rows = load_rows(args.log)
        queue, todo = build_queue(rows, args.no_detection)
        pages, unreadable = write_outputs(queue, out)
    except base.LogFileError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"ERROR: cannot write to {out}: {e}\nIf review_queue.csv is open in Excel, close it "
              "first.", file=sys.stderr)
        return 2
    counts = Counter(r["triage_bucket"] for r in queue)
    waiting = sum(r["triage_bucket"] == "no_detection" for r in todo)
    print(f"{len(rows)} photos in the log, {len(rows) - len(todo)} already reviewed")
    print(f"Queue: {counts['high_confidence']} high_confidence, {counts['review']} review, "
          f"{counts['no_detection']} of {waiting} no_detection")
    if unreadable:
        print(f"WARNING: {unreadable} photo(s) could not be opened; were they moved?", file=sys.stderr)
    print(f"Wrote {out / 'review_queue.csv'} and {pages} sheet(s) in {out / 'sheets'}")
    print("Write verdicts in the review_status column of", args.log)
    print(base.BANNER, file=sys.stderr)
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(main())
