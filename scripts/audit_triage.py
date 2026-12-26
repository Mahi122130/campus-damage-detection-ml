"""Check the triage log and measure accuracy. Read-only: prints a report, writes nothing.

    .venv\\Scripts\\python scripts\\audit_triage.py log                      your triage log
    .venv\\Scripts\\python scripts\\audit_triage.py benchmark --split test   labelled dataset photos

"log" checks the CSV and review_queue.csv, then scores the photos that have a verdict.
"benchmark" runs the model on labelled photos. They are NOT ASTU photos.

VERDICT CODES for review_status (count boxes; separate with ; or spaces; *2 means two)
    tp_crack  tp_hole        box is right
    fp_crack  fp_hole        box marked crack / hole, but there is no damage there
    fn_crack  fn_hole        damage that has no box
    crack_called_hole  hole_called_crack     damage is there, but the name is wrong
    ok_empty                 no boxes, and really no damage
    unsure                   cannot tell; the photo is left out of the scores
TAGS (optional)
    close mid far | dry wet mud | dark glare blur | sev_minor sev_moderate sev_major
Example:  tp_hole*2; fn_crack; far; wet; sev_major

Exit codes: 0 no problems | 1 problems found in the log or queue | 2 wrong arguments or no log
            3, 4, 5 as in infer_damage.py (benchmark only)
"""
import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import infer_damage as base
import make_review_sheets as sheets

CLASSES = list(base.CLASS_NAMES.values())
CODES = {"tp_crack", "tp_hole", "fp_crack", "fp_hole", "fn_crack", "fn_hole",
         "crack_called_hole", "hole_called_crack", "ok_empty", "unsure"}
TAGS = {"close", "mid", "far", "dry", "wet", "mud", "dark", "glare", "blur",
        "sev_minor", "sev_moderate", "sev_major"}
DATA = base.ROOT / "data/processed/crack_clean"
TOP_K = (5, 10, 20, 50)


# --- Small statistics helpers ---

def ratio(a, b):
    return a / b if b else None


def show(x):
    return "  n/a" if x is None else f"{x:5.2f}"


def wilson(k, n, z=1.96):
    """95% range for a share k/n; stays sensible for small n."""
    if not n:
        return "n/a"
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / d
    return f"{p:.0%} (95% range {max(0, mid - half):.0%}-{min(1, mid + half):.0%})"


def class_metrics(c):
    """Counts of verdict codes -> precision, recall, F1 per class.

    A wrong name counts twice: a miss for the true class, a false alarm for the named one.
    """
    out = {}
    for cls, other in (("crack", "hole"), ("hole", "crack")):
        tp = c.get(f"tp_{cls}", 0)
        fp = c.get(f"fp_{cls}", 0) + c.get(f"{other}_called_{cls}", 0)
        fn = c.get(f"fn_{cls}", 0) + c.get(f"{cls}_called_{other}", 0)
        out[cls] = {"tp": tp, "fp": fp, "fn": fn, "precision": ratio(tp, tp + fp),
                    "recall": ratio(tp, tp + fn), "f1": ratio(2 * tp, 2 * tp + fp + fn)}
    return out


def print_metrics(per_photo):
    """per_photo: one Counter of codes per photo. The range comes from resampling photos."""
    keys = sorted(CODES)
    table = np.array([[c.get(k, 0) for k in keys] for c in per_photo], float).reshape(-1, len(keys))
    total = class_metrics(dict(zip(keys, table.sum(0))))
    rng, samples = np.random.default_rng(0), defaultdict(list)
    for _ in range(1000):
        m = class_metrics(dict(zip(keys, table[rng.integers(0, len(table), len(table))].sum(0))))
        for cls in CLASSES:
            for name in ("precision", "recall"):
                if m[cls][name] is not None:
                    samples[cls, name].append(m[cls][name])
    print("    class   right  false  missed  precision (95% range)  recall (95% range)     F1")
    for cls, m in total.items():
        rng_text = {n: "-".join(f"{v:.2f}" for v in np.percentile(samples[cls, n], [2.5, 97.5]))
                    if samples[cls, n] else "n/a" for n in ("precision", "recall")}
        print(f"    {cls:<6}{m['tp']:7.0f}{m['fp']:7.0f}{m['fn']:8.0f}     {show(m['precision'])} "
              f"({rng_text['precision']})     {show(m['recall'])} ({rng_text['recall']})  {show(m['f1'])}")


def print_top_k(title, orders, is_hit):
    print(f"  {title}")
    for name, order in orders.items():
        print(f"    {name:<24}" + "  ".join(
            f"top {k}: {sum(map(is_hit, order[:k]))}/{min(k, len(order))}"
            for k in TOP_K if k == TOP_K[0] or len(order) > k // 2))


# --- Mode 1: the log ---

def parse_status(text):
    """'tp_hole*2; far' -> (Counter of codes, set of tags, list of unknown words)."""
    counts, tags, unknown = Counter(), set(), []
    for word in re.split(r"[;,\s]+", text.strip().lower()):
        name, _, times = word.partition("*")
        if name in CODES and (not times or times.isdigit()):
            counts[name] += int(times or 1)
        elif word in TAGS:
            tags.add(word)
        elif word:
            unknown.append(word)
    return counts, tags, unknown


def check_verdict(row, counts, unknown):
    """Problems with one verdict, for example fewer verdicts than boxes."""
    problems = [f"unknown word '{w}'" for w in unknown]
    if "unsure" in counts:
        return problems
    if "ok_empty" in counts and (row["found"] or len(counts) > 1):
        problems.append("ok_empty is only for photos without boxes and without damage")
    boxes = Counter(d["class"] for d in row["found"])
    for cls, other in (("crack", "hole"), ("hole", "crack")):
        judged = counts[f"tp_{cls}"] + counts[f"fp_{cls}"] + counts[f"{other}_called_{cls}"]
        if judged != boxes[cls]:
            problems.append(f"{boxes[cls]} {cls} box(es) but {judged} judged")
    if not counts:
        problems.append("no verdict code")
    return problems


def check_log(path):
    """Return (rows with parsed values, list of problems, list of warnings)."""
    fields, raw, numbers = base.read_log(path)
    problems, warnings, rows = [], [], []
    missing = [c for c in base.LOG_FIELDS if c not in fields]
    if missing:
        raise base.LogFileError(f"{path} is an older version without {missing}; run "
                                "infer_damage.py with --log once to upgrade it.")
    if Path(path).read_bytes()[:3] != b"\xef\xbb\xbf" and any(not r["image_path"].isascii() for r in raw):
        warnings.append("no UTF-8 mark at the start: Excel will show Amharic as garbage")
    for n, r in zip(numbers, raw):
        def bad(text):
            problems.append(f"row {n}: {text}")
        try:
            found = json.loads(r["detections"])
            w, h = float(r["width"] or 0), float(r["height"] or 0)
            row = {**r, "found": found, "log_row": n, "conf": float(r["max_confidence"] or 0),
                   "draft_severity_score": sheets.draft_severity(found, w, h)}
            triage, banded = base.add_bands(found, float(r["high_conf"]))
            top = max((d["confidence"] for d in found), default=0)
            classes = {d["class"] for d in found}
            if not r["triage"] == r["triage_bucket"] == triage or banded != found:
                bad("triage, triage_bucket and the boxes do not agree")
            if (float(r["detection_count"]) != len(found) or row["conf"] != top
                    or any((r[f"has_{c}"].lower() == "true") != (c in classes) for c in CLASSES)):
                bad("summary columns do not match the boxes")
            if any(not (0 <= x1 <= x2 <= w and 0 <= y1 <= y2 <= h)
                   for x1, y1, x2, y2 in (d["xyxy"] for d in found)) and w:
                bad("a box lies outside the photo")
        except (ValueError, KeyError, TypeError) as e:
            bad(f"damaged value ({e})")
            continue
        if r["needs_human_review"].lower() != "true":
            bad("needs_human_review is not True")
        if not re.fullmatch(r"[0-9a-f]{64}", r["sha256"]):
            bad("sha256 is missing or damaged")
        photo = sheets.local_path(r["image_path"])
        try:
            if hashlib.sha256(photo.read_bytes()).hexdigest() != r["sha256"]:
                bad(f"{photo.name} has changed since it was logged")
        except OSError:
            bad(f"photo cannot be opened: {r['image_path']}"
                + ("  <- '?': the file name was destroyed by a non-UTF-8 save"
                   if "?" in r["image_path"] else ""))
        rows.append(row)
    times = [r["logged_at"] for r in rows]
    if times != sorted(times):
        warnings.append("rows are not in time order (sorted by hand?). For photos logged twice, the "
                        "lowest row is treated as the newest")
    return rows, problems, warnings


def check_queue(path, rows):
    """Compare review_queue.csv with the log."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        queue = list(csv.DictReader(f))
    by_row = {r["log_row"]: r for r in rows}
    wrong = [q["queue_number"] for q in queue
             if by_row.get(int(q["log_row"]), {}).get("sha256") != q["sha256"]]
    problems = [f"queue numbers {wrong[:10]} point to the wrong log row"] if wrong else []
    print(f"  Queue: {len(queue) - len(wrong)} of {len(queue)} log_row pointers are right")
    latest = {r["sha256"]: r for r in rows}
    fresh, _ = sheets.build_queue(list(latest.values()),
                                  sum(q["triage_bucket"] == "no_detection" for q in queue))
    if [q["sha256"] for q in queue] != [r["sha256"] for r in fresh]:
        problems.append("the queue is out of date: run make_review_sheets.py again")
    return problems


def report_log(args):
    rows, problems, warnings = check_log(args.log)
    print(f"LOG {args.log}\n  {len(rows)} readable rows, {len({r['sha256'] for r in rows})} photos, "
          f"settings used: {dict(Counter((r['model'], 'conf ' + r['conf_threshold']) for r in rows))}")
    queue_path = args.log.parent / "review_queue.csv"
    if queue_path.exists():
        problems += check_queue(queue_path, rows)
    judged = {}
    for r in rows:
        if r["review_status"].strip():
            counts, r["tags"], unknown = parse_status(r["review_status"])
            faults = check_verdict(r, counts, unknown)
            problems += [f"row {r['log_row']}: verdict: {p}" for p in faults]
            if not faults and "unsure" not in counts:
                judged[r["sha256"]] = (r, counts)             # newest verdict per photo
    for title, items in (("PROBLEM", problems), ("warning", warnings)):
        for text in items[:25]:
            print(f"  {title}: {text}")
        if len(items) > 25:
            print(f"  ... and {len(items) - 25} more")
    print(f"  {len(problems)} problem(s), {len(warnings)} warning(s)")
    score_verdicts(rows, judged)
    return 1 if problems else 0


def score_verdicts(rows, judged):
    print(f"\nACCURACY FROM VERDICTS: {len(judged)} photos usable")
    if not judged:
        print("  Nothing to score yet. Fill in review_status (codes: see the top of this script).")
        return
    if len({(r["model"], r["conf_threshold"]) for r, _ in judged.values()}) > 1:
        print("  WARNING: verdicts mix several models or --conf values; the scores mix them too")
    print_metrics([c for _, c in judged.values()])
    latest = {r["sha256"]: r for r in rows}
    total = Counter(r["triage_bucket"] for r in latest.values())
    seen, weighted = Counter(r["triage_bucket"] for r, _ in judged.values()), Counter()
    for r, c in judged.values():
        for k, v in c.items():
            weighted[k] += v * total[r["triage_bucket"]] / seen[r["triage_bucket"]]
    print("  Reviewed: " + ", ".join(f"{seen[b]} of {n} {b}" for b, n in total.items()))
    if any(seen[b] < n for b, n in total.items()):
        print("  Recall above is too high if few no_detection photos were reviewed. Scaled up to the "
              "whole log:\n    " + ", ".join(f"{c} recall {show(m['recall'])}"
                                              for c, m in class_metrics(weighted).items()))
        if any(0 < seen[b] < total[b] for b in ("high_confidence", "review")):
            print("    (rough: the photos with boxes were reviewed best-first, not at random)")
    empty = [c for r, c in judged.values() if r["triage_bucket"] == "no_detection"]
    missed = sum(bool(c["fn_crack"] + c["fn_hole"]) for c in empty)
    print(f"  no_detection photos that did have damage: {missed}/{len(empty)} = {wilson(missed, len(empty))}")
    for tag in sorted({t for r, _ in judged.values() for t in r["tags"]}):
        m = class_metrics(sum((c for r, c in judged.values() if tag in r["tags"]), Counter()))
        print(f"    tag {tag:<13}" + "  ".join(
            f"{c}: precision {show(v['precision'])} recall {show(v['recall'])}" for c, v in m.items()))
    boxed = [r for r, _ in judged.values() if r["found"]]
    orders = {"by confidence (queue)": sorted(boxed, key=lambda r: -r["conf"]),
              "by draft severity": sorted(boxed, key=lambda r: -(r["draft_severity_score"] or 0))}
    right = {s for s, (_, c) in judged.items() if c["tp_crack"] + c["tp_hole"]}
    print_top_k("Photos with at least one right box:", orders, lambda r: r["sha256"] in right)
    if any("sev_major" in r["tags"] for r in boxed):
        print_top_k("Photos rated sev_major by a person:", orders, lambda r: "sev_major" in r["tags"])


# --- Mode 2: labelled photos ---

def overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (area(a) + area(b) - w * h)


def match(found, truth, need):
    """Judge boxes against labels, best confidence first. Returns (codes, right/wrong per box)."""
    codes, left, hits, spare = Counter(), list(truth), [], []
    for d in sorted(found, key=lambda d: -d["confidence"]):
        best = max((t for t in left if t[0] == d["class"]),
                   key=lambda t: overlap(d["xyxy"], t[1]), default=None)
        hit = best is not None and overlap(d["xyxy"], best[1]) >= need
        if hit:
            left.remove(best)
            codes[f"tp_{d['class']}"] += 1
        else:
            spare.append(d)
        hits.append((d["confidence"], hit))
    for d in spare:
        other = max(left, key=lambda t: overlap(d["xyxy"], t[1]), default=None)
        if other is not None and other[0] != d["class"] and overlap(d["xyxy"], other[1]) >= need:
            left.remove(other)
            codes[f"{other[0]}_called_{d['class']}"] += 1
        else:
            codes[f"fp_{d['class']}"] += 1
    codes.update(f"fn_{t[0]}" for t in left)
    return codes, hits


def report_benchmark(args):
    folder = DATA / "images" / args.split
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} not found; run prepare_crack_yolo.py first")
    engine, _ = base.get_engine("auto")
    floor, photos = min(args.conf), []
    for path in sorted(folder.iterdir()):
        data = path.read_bytes()
        img = base.decode_image(data, path)
        h, w = img.shape[:2]
        truth = []
        for line in (DATA / "labels" / args.split / f"{path.stem}.txt").read_text().splitlines():
            c, x, y, bw, bh = map(float, line.split())
            truth.append((base.CLASS_NAMES[int(c)],
                          ((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h)))
        photos.append((path, hashlib.sha256(data).hexdigest(), w, h, truth,
                       base.predict_array(img, conf=floor)))
    damaged = sum(bool(p[4]) for p in photos)
    print(f"BENCHMARK {args.split}: {len(photos)} labelled photos, {damaged} with damage; engine "
          f"{engine}; a box is right if its overlap (IoU) is at least {args.iou_match}\n"
          "These are dataset photos, not ASTU photos.")
    for conf in args.conf:
        print(f"\n--conf {conf}")
        per_photo, all_hits, rows, right = [], [], [], set()
        for path, sha, w, h, truth, found in photos:
            triage, boxes = base.add_bands([d for d in found if d["confidence"] >= conf])
            codes, hits = match(boxes, truth, args.iou_match)
            per_photo.append(codes)
            all_hits += hits
            if codes["tp_crack"] + codes["tp_hole"]:
                right.add(sha)
            rows.append({"sha256": sha, "log_row": len(rows), "triage_bucket": triage, "damaged": bool(truth),
                         "review_status": "", "conf": max((d["confidence"] for d in boxes), default=0),
                         "draft_severity_score": sheets.draft_severity(boxes, w, h)})
        print_metrics(per_photo)
        swaps = sum(c["crack_called_hole"] + c["hole_called_crack"] for c in per_photo)
        flagged = [r for r in rows if r["triage_bucket"] != "no_detection"]
        empty = [r for r in rows if r["triage_bucket"] == "no_detection"]
        print(f"  Wrong class name: {swaps}")
        print(f"  Damaged photos flagged: {wilson(sum(r['damaged'] for r in flagged), damaged)}")
        print(f"  Undamaged photos flagged: {wilson(sum(not r['damaged'] for r in flagged), len(rows) - damaged)}")
        print(f"  no_detection photos that do have damage: {sum(r['damaged'] for r in empty)}/{len(empty)}"
              f" = {wilson(sum(r['damaged'] for r in empty), len(empty))}")
        for n in (9, 30, 50):
            sample = [r for r in sheets.build_queue(rows, n)[0] if r["triage_bucket"] == "no_detection"]
            print(f"    reviewing --no-detection {n}: finds {sum(r['damaged'] for r in sample)}"
                  f" damaged photos in {len(sample)}")
        print("  Boxes by confidence:")
        edges = [e for e in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 1.01) if e >= conf]
        for lo, hi in zip(edges, edges[1:]):
            part = [(c, ok) for c, ok in all_hits if lo <= c < hi]
            if part:
                print(f"    {lo:.2f}-{min(hi, 1):.2f}: {len(part):4} boxes, right "
                      f"{wilson(sum(ok for _, ok in part), len(part))}, mean confidence "
                      f"{np.mean([c for c, _ in part]):.2f}")
        orders = {"by confidence (queue)": sheets.build_queue(rows, 0)[0],
                  "by draft severity": sorted(flagged, key=lambda r: -r["draft_severity_score"])}
        print_top_k("Photos with at least one right box:", orders, lambda r: r["sha256"] in right)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Check the triage log and measure accuracy (read-only).")
    sub = ap.add_subparsers(dest="mode", required=True)
    log = sub.add_parser("log", help="check a triage log and score its verdicts")
    log.add_argument("--log", type=Path, default=base.LOG_PATH, metavar="CSV")
    bench = sub.add_parser("benchmark", help="run the model on labelled dataset photos")
    bench.add_argument("--split", choices=("val", "test"), default="test")
    bench.add_argument("--conf", type=float, nargs="+", default=[0.10, 0.25])
    bench.add_argument("--iou-match", type=float, default=0.5)
    args = ap.parse_args(argv)
    try:
        return report_log(args) if args.mode == "log" else report_benchmark(args)
    except base.LogFileError as e:
        code, msg = 2, e
    except base.ModelFileError as e:
        code, msg = 3, e
    except base.EngineError as e:
        code, msg = 4, e
    except (OSError, ValueError) as e:
        code, msg = 5, e
    print(f"ERROR: {msg}", file=sys.stderr)
    return code


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(main())
