"""Clean the crack/hole dataset and write a YOLO-ready copy. No training.

Reads   data/extracted/crack_hole_normal/   (never modified)
Writes  data/processed/crack_clean/

Why the original train and test folders are treated differently
    The class numbers in the original TEST folder are unreliable: 0, 1 and 2 are
    all used for cracks, depending on the batch. The TRAIN folder is consistent
    (0 normal, 1 crack, 2 hole). So:
      * train folder labels are used;
      * test folder images with a full-frame "normal" box are used as background;
      * other test folder images wait in review/needs_review.csv for a person.
    New train/val/test splits are then made from the usable images.

Reviewing
    Look at review/sheet_*.png, fill the "decision" column of needs_review.csv,
    and run this script again. Decisions are kept between runs. Allowed values:
      crack        every box is a crack
      hole         every box is a hole
      0=crack 1=hole   translate the numbers shown on the boxes
      background   no damage in the image
      drop         leave the image out
      (empty)      no decision: keep the "status" shown in the file

Run from the project root:  .venv\\Scripts\\python scripts\\prepare_crack_yolo.py
"""
import csv
import hashlib
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/extracted/crack_hole_normal"
OUT = ROOT / "data/processed/crack_clean"
REVIEW = OUT / "review"

NAMES = ["crack", "hole"]             # new class IDs: 0, 1
TRAIN_MAP = {1: 0, 2: 1}              # original train ID -> new ID (0 "normal" is dropped)
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42
FULL_FRAME = 0.95                     # box wider and taller than this = whole image
SIMILAR_BITS = 4                      # damage photos this alike must share a split


def read_boxes(path):
    return [(int(p[0]), *map(float, p[1:]))
            for p in (line.split() for line in path.read_text().splitlines()) if p]


def fingerprints(path):
    """Exact pixel hash (finds copies) and a 64-bit 'dHash' (finds look-alikes)."""
    with Image.open(path) as im:
        gray = im.convert("L")
    exact = hashlib.sha256(repr(gray.size).encode() + gray.tobytes()).hexdigest()
    px = gray.resize((9, 8)).tobytes()
    look = sum((px[r * 9 + c] > px[r * 9 + c + 1]) << (r * 8 + c)
               for r in range(8) for c in range(8))
    return exact, look


def load_items():
    items = []
    for folder in ("train", "test"):              # train first, so its copy is kept
        for img in sorted((SRC / "images" / folder).iterdir()):
            boxes = read_boxes(SRC / "labels" / folder / f"{img.stem}.txt")
            exact, look = fingerprints(img)
            items.append(dict(key=f"{folder}/{img.name}", folder=folder, img=img,
                              boxes=boxes, ids=sorted({b[0] for b in boxes}),
                              exact=exact, look=look))
    return items


def remove_duplicates(items):
    first, dup_rows, conflicts = {}, [], set()
    for it in items:
        kept = first.setdefault(it["exact"], it)
        if kept is not it:
            differ = kept["ids"] != it["ids"]
            dup_rows.append([it["key"], kept["key"], it["ids"], kept["ids"], differ])
            if differ:
                conflicts.add(kept["key"])
    return list(first.values()), dup_rows, conflicts


def default_label(it, conflicts):
    """Return (new boxes or None if excluded, review reason or None)."""
    normal = [b for b in it["boxes"] if b[0] == 0]
    only_normal = len(normal) == len(it["boxes"])
    if only_normal and all(b[3] > FULL_FRAME and b[4] > FULL_FRAME for b in normal):
        return [], None                           # plain background
    if it["folder"] == "test":
        return None, "test_folder_numbering"
    if only_normal:
        return None, "normal_box_on_part_of_image"
    boxes = [(TRAIN_MAP[b[0]], *b[1:]) for b in it["boxes"] if b[0] in TRAIN_MAP]
    return boxes, "duplicate_conflict" if it["key"] in conflicts else None


def apply_decision(it, text):
    text = text.strip().lower()
    if text == "drop":
        return None
    if text == "background":
        return []
    if text in NAMES:
        return [(NAMES.index(text), *b[1:]) for b in it["boxes"]]
    try:
        mapping = {int(k): NAMES.index(v) for k, v in (p.split("=") for p in text.split())}
        return [(mapping[b[0]], *b[1:]) for b in it["boxes"]]
    except (ValueError, KeyError):
        raise SystemExit(f"needs_review.csv: cannot use decision '{text}' for {it['key']} "
                         f"(its box numbers are {it['ids']})")


def group_similar(items):
    """Group look-alike images so that no group is spread over two splits."""
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i, a in enumerate(items):
        for j in range(i):
            b = items[j]
            # Plain concrete all looks alike, so background needs an exact match.
            limit = SIMILAR_BITS if a["new"] and b["new"] else 0
            if (a["look"] ^ b["look"]).bit_count() <= limit:
                parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i, it in enumerate(items):
        groups[find(i)].append(it)
    return list(groups.values())


def kind(it):
    return "+".join(NAMES[c] for c in sorted({b[0] for b in it["new"]})) or "background"


def assign_splits(items):
    rng = random.Random(SEED)
    strata = defaultdict(list)
    for g in group_similar(items):
        strata[Counter(map(kind, g)).most_common(1)[0][0]].append(g)
    for name in sorted(strata):
        groups = strata[name]
        rng.shuffle(groups)
        groups.sort(key=len, reverse=True)        # place big groups first
        total, filled = sum(map(len, groups)), Counter()
        for g in groups:
            split = max(SPLITS, key=lambda s: SPLITS[s] * total - filled[s])
            filled[split] += len(g)
            for it in g:
                it["split"] = split


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def draw_sheets(items, per_page=20):
    colours = ["lime", "red", "cyan"]
    for old in REVIEW.glob("sheet_*.png"):
        old.unlink()
    for page in range(0, len(items), per_page):
        sheet = Image.new("RGB", (5 * 300, 4 * 300), "black")
        pen = ImageDraw.Draw(sheet)
        for n, it in enumerate(items[page:page + per_page]):
            x0, y0 = (n % 5) * 300, (n // 5) * 300
            with Image.open(it["img"]) as im:
                im = im.convert("RGB")
            im.thumbnail((294, 278))
            w, h = im.size
            d = ImageDraw.Draw(im)
            for c, x, y, bw, bh in it["boxes"]:
                left, top = (x - bw / 2) * w, (y - bh / 2) * h
                d.rectangle((left, top, (x + bw / 2) * w - 1, (y + bh / 2) * h - 1),
                            outline=colours[c], width=2)
                d.text((left + 4, top + 2), str(c), fill=colours[c], font_size=16)
            sheet.paste(im, (x0, y0 + 18))
            pen.text((x0 + 2, y0 + 3), f"#{page + n + 1} {it['key']}", fill="white")
        sheet.save(REVIEW / f"sheet_{page // per_page + 1:02d}.png")


def main():
    REVIEW.mkdir(parents=True, exist_ok=True)
    review_csv = REVIEW / "needs_review.csv"
    decisions = {}
    if review_csv.exists():
        with open(review_csv, newline="", encoding="utf-8-sig") as f:
            decisions = {r["file"]: r["decision"].strip() for r in csv.DictReader(f)}

    items = load_items()
    unique, dup_rows, conflicts = remove_duplicates(items)

    usable, review = [], []
    for it in unique:
        it["new"], reason = default_label(it, conflicts)
        if reason:
            decision = decisions.get(it["key"], "")
            if decision:
                it["new"] = apply_decision(it, decision)
            it["reason"], it["decision"] = reason, decision
            review.append(it)
        if it["new"] is not None:
            usable.append(it)
    assign_splits(usable)

    # Rebuild only the folders this script creates.
    for sub in ("images", "labels"):
        shutil.rmtree(OUT / sub, ignore_errors=True)
        for split in SPLITS:
            (OUT / sub / split).mkdir(parents=True)
    for it in usable:
        name = f"{it['folder']}_{it['img'].name}"  # prefix keeps names unique
        shutil.copyfile(it["img"], OUT / "images" / it["split"] / name)
        lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in it["new"]]
        (OUT / "labels" / it["split"] / f"{Path(name).stem}.txt").write_text("".join(lines))

    (OUT / "data.yaml").write_text(
        "# No 'path:' on purpose: YOLO then uses the folder holding this file,\n"
        "# so the same file works on Windows and on Colab.\n"
        "train: images/train\nval: images/val\ntest: images/test\n\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))

    review.sort(key=lambda it: (it["reason"], it["key"]))
    write_csv(review_csv, ["number", "file", "reason", "original_ids", "status", "decision"],
              [[n, it["key"], it["reason"], " ".join(map(str, it["ids"])),
                "excluded" if it["new"] is None else "used", it["decision"]]
               for n, it in enumerate(review, 1)])
    write_csv(REVIEW / "duplicates_removed.csv",
              ["removed", "kept", "removed_ids", "kept_ids", "ids_differ"], dup_rows)
    draw_sheets(review)

    print(f"Read {len(items)} images; removed {len(dup_rows)} exact duplicates "
          f"({sum(r[-1] for r in dup_rows)} with different class numbers)")
    kinds = ["background", "crack", "hole", "crack+hole"]
    print(f"{'split':<7}{'images':>7}" + "".join(f"{k:>12}" for k in kinds)
          + f"{'crack boxes':>13}{'hole boxes':>12}")
    for split in SPLITS:
        part = [it for it in usable if it["split"] == split]
        seen, boxes = Counter(map(kind, part)), Counter(b[0] for it in part for b in it["new"])
        print(f"{split:<7}{len(part):>7}" + "".join(f"{seen[k]:>12}" for k in kinds)
              + f"{boxes[0]:>13}{boxes[1]:>12}")
    print("Review queue:", dict(Counter(it["reason"] for it in review)),
          f"| decided: {sum(bool(it['decision']) for it in review)}"
          f" | excluded for now: {sum(it['new'] is None for it in review)}")
    print("Output:", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
