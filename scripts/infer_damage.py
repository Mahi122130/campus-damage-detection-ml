"""Find cracks and holes in a photo with the trained YOLOv8 model (ONNX file, CPU only).

Engines
    onnxruntime   used only if a separate test process can run the model with it.
                  A native Windows crash (0xC0000005) cannot be caught with
                  try/except, so it must never be tried first in this process.
    opencv        the fallback: cv2.dnn. Needs nothing beyond opencv-python.
torch and ultralytics are never imported here.

Command line (from any folder):
    .venv\\Scripts\\python scripts\\infer_damage.py                one sample test image
    .venv\\Scripts\\python scripts\\infer_damage.py photo.jpg
    .venv\\Scripts\\python scripts\\infer_damage.py --check        load and run on a blank image
    .venv\\Scripts\\python scripts\\infer_damage.py photo.jpg --log --conf 0.10
        also adds a row to the review log (a CSV with an empty review_status column)
    .venv\\Scripts\\python scripts\\infer_damage.py C:\\photos --log --conf 0.10
        every photo in a folder; run it again to continue, photos already logged are skipped
Then run make_review_sheets.py to get a sorted review queue and picture sheets.

The result goes to stdout as JSON; notes and warnings go to stderr.

Exit codes: 0 OK | 2 wrong arguments (or unusable --log file) | 3 model file missing or unusable
            4 no engine can run the model | 5 image missing or unreadable (in a folder: at least one;
              the others are still processed)

From Python (for example the backend):
    from infer_damage import predict_damage
    predict_damage("photo.jpg")  ->  [{"class", "confidence", "xyxy"}, ...]
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models/crack_baseline_v1/best.onnx"
SAMPLE_DIR = ROOT / "data/processed/crack_clean/images/test"
SAMPLE_NAME = "train_55626822401.png"      # the model finds damage here
CLASS_NAMES = {0: "crack", 1: "hole"}
IMGSZ = 640
ENGINES = ("auto", "onnxruntime", "opencv")

# True: resize without distortion and pad with grey to 640x640, as YOLO does in training.
# False: stretch the photo to 640x640 (scored slightly lower in our comparison).
LETTERBOX = True

# Confidence bands: "high" from this value up, "review" below it. For v1 this only helps
# to sort the queue: precision hardly rises with confidence, so "high" is not "confirmed".
HIGH_CONF = 0.50

LOG_PATH = ROOT / "data/processed/triage/triage_log.csv"      # ignored by Git
V1_FIELDS = ["logged_at", "image_path", "model", "engine", "conf_threshold", "high_conf",
             "triage", "detections", "review_status"]
LOG_FIELDS = V1_FIELDS + ["sha256", "width", "height", "detection_count", "max_confidence",
                          "has_crack", "has_hole", "triage_bucket", "needs_human_review"]
# .heic (iPhone) is listed so that such photos are reported as unreadable, not silently ignored.
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic", ".heif"}

# Measured on the 260 test images with padding, conf 0.25, overlap (IoU) 0.5.
BANNER = """\
NOTE: v1 baseline model with LOW RECALL. At conf 0.25 it finds only about 17% of labelled
damage. "No detection" does NOT mean "no damage". A person must review every photo."""


class ModelFileError(RuntimeError):
    """The model file is missing or is not a usable ONNX file."""


class EngineError(RuntimeError):
    """No engine could load or run the model."""


def check_model_file(path=MODEL_PATH):
    path = Path(path)
    if not path.is_file():
        raise ModelFileError(
            f"Model not found: {path}\n"
            "How to get it:\n"
            "  1. In Colab, after training:  YOLO('best.pt').export(format='onnx', imgsz=640)\n"
            "  2. Download best.onnx (the .onnx file, not best.pt).\n"
            f"  3. Put it here: {path}")
    if path.stat().st_size < 1_000_000:
        raise ModelFileError(f"{path} is only {path.stat().st_size} bytes. The download was "
                             "probably cut short; copy best.onnx again.")
    return path


# --- Engines: each returns a function that maps a 1x3x640x640 array to the raw output ---

PROBE = """
import sys, numpy as np, onnxruntime as ort
s = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])
s.run(None, {s.get_inputs()[0].name: np.zeros((1, 3, int(sys.argv[2]), int(sys.argv[2])), np.float32)})
"""


def onnxruntime_problem(model_path):
    """Try onnxruntime in a separate process. Return None if it works, else the reason."""
    if importlib.util.find_spec("onnxruntime") is None:
        return "not installed"
    try:
        done = subprocess.run([sys.executable, "-c", PROBE, str(model_path), str(IMGSZ)],
                              capture_output=True, text=True, errors="replace", timeout=60)
    except subprocess.TimeoutExpired:
        return "test process did not finish within 60 s"
    if done.returncode == 0:
        return None
    last_line = (done.stderr.strip().splitlines() or ["no error text"])[-1]
    return f"test process failed with exit code {done.returncode & 0xFFFFFFFF:#010x}: {last_line}"


def load_onnxruntime(model_path):
    import onnxruntime as ort
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    return lambda tensor: session.run(None, {name: tensor})[0]


def load_opencv(model_path):
    hint = ("Either the file is damaged (copy it again), or OpenCV does not support its ONNX "
            "version (opset) or one of its operations. In that case export it again in Colab: "
            "YOLO('best.pt').export(format='onnx', imgsz=640, opset=12)")
    try:
        net = cv2.dnn.readNetFromONNX(str(model_path))
    except cv2.error as e:
        raise EngineError(f"OpenCV {cv2.__version__} could not load {model_path}.\n{hint}\n{e}") from e
    lock = threading.Lock()              # one cv2 network must not run in two threads at once

    def run(tensor):
        try:
            with lock:
                net.setInput(tensor)
                return net.forward().copy()
        except cv2.error as e:
            raise EngineError(f"OpenCV {cv2.__version__} could not run the model.\n{hint}\n{e}") from e
    return run


def check_output(raw):
    rows = 4 + len(CLASS_NAMES)
    if raw.ndim != 3 or raw.shape[:2] != (1, rows):
        raise EngineError(f"Unexpected model output {raw.shape}; expected (1, {rows}, N) for the "
                          f"classes {list(CLASS_NAMES.values())}. Is this the right best.onnx, "
                          "exported without built-in NMS?")
    return raw


_loaded = {}
_load_lock = threading.Lock()


def get_engine(engine="auto", model_path=MODEL_PATH):
    """Load an engine once and reuse it. Returns (engine name, run function)."""
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}")
    model_path = check_model_file(model_path)
    key = (engine, str(model_path))
    with _load_lock:
        if key not in _loaded:
            name = engine
            if engine != "opencv":
                problem = onnxruntime_problem(model_path)
                if problem and engine == "onnxruntime":
                    raise EngineError(f"onnxruntime: {problem}")
                if problem:
                    print(f"[infer_damage] onnxruntime skipped ({problem}); using OpenCV",
                          file=sys.stderr)
                name = "opencv" if problem else "onnxruntime"
            run = {"onnxruntime": load_onnxruntime, "opencv": load_opencv}[name](model_path)
            check_output(run(np.zeros((1, 3, IMGSZ, IMGSZ), np.float32)))
            _loaded[key] = (name, run)
        return _loaded[key]


# --- Image in, detections out ---

def decode_image(data, path):
    """Image bytes -> BGR array, turned upright if the phone stored it sideways."""
    try:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    except cv2.error as e:               # e.g. a damaged header that claims a gigantic size
        raise ValueError(f"Not a readable image: {path} ({e.err or 'OpenCV error'})") from e
    if img is None:
        raise ValueError(f"Not a readable image: {path}")
    return img


def read_image(path):
    # Reading the bytes ourselves: cv2.imread fails on Amharic file names on Windows.
    return decode_image(Path(path).read_bytes(), path)


def preprocess(img, letterbox=None):
    """Return the model input and (scale x, scale y, pad x, pad y) to undo the resize."""
    h, w = img.shape[:2]
    if LETTERBOX if letterbox is None else letterbox:
        scale = min(IMGSZ / w, IMGSZ / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        px, py = (IMGSZ - nw) // 2, (IMGSZ - nh) // 2
        canvas = np.full((IMGSZ, IMGSZ, 3), 114, np.uint8)
        canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        back = (nw / w, nh / h, px, py)
    else:
        canvas = cv2.resize(img, (IMGSZ, IMGSZ), interpolation=cv2.INTER_LINEAR)
        back = (IMGSZ / w, IMGSZ / h, 0, 0)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]), back


def postprocess(raw, back, width, height, conf=0.25, iou=0.45):
    """Raw output (1, 4 + classes, N) -> detections in original image pixels."""
    preds = check_output(raw)[0].T
    scores, ids = preds[:, 4:].max(axis=1), preds[:, 4:].argmax(axis=1)
    keep = scores >= conf
    (cx, cy, w, h), scores, ids = preds[keep, :4].T, scores[keep], ids[keep]
    if not len(scores):
        return []
    sx, sy, px, py = back
    x1, y1 = (cx - w / 2 - px) / sx, (cy - h / 2 - py) / sy
    x2, y2 = (cx + w / 2 - px) / sx, (cy + h / 2 - py) / sy
    order = cv2.dnn.NMSBoxes(np.stack([x1, y1, x2 - x1, y2 - y1], 1).tolist(),
                             scores.tolist(), conf, iou)
    boxes = np.stack([x1.clip(0, width), y1.clip(0, height),
                      x2.clip(0, width), y2.clip(0, height)], 1)
    return [{"class": CLASS_NAMES[int(ids[i])],
             "confidence": round(float(scores[i]), 3),
             "xyxy": [round(float(v), 1) for v in boxes[i]]}
            for i in np.array(order, dtype=int).flatten()]


def predict_array(img, conf=0.25, iou=0.45, engine="auto", model_path=MODEL_PATH):
    _, run = get_engine(engine, model_path)
    tensor, back = preprocess(img)
    return postprocess(run(tensor), back, img.shape[1], img.shape[0], conf, iou)


def predict_damage(image_path, conf=0.25, iou=0.45, engine="auto", model_path=MODEL_PATH):
    return predict_array(read_image(image_path), conf, iou, engine, model_path)


def add_bands(detections, high_conf=HIGH_CONF):
    """Return (image triage value, detections with a "band" added)."""
    banded = [{**d, "band": "high" if d["confidence"] >= high_conf else "review"}
              for d in detections]
    if not banded:
        return "no_detection", banded
    return ("high_confidence" if any(d["band"] == "high" for d in banded) else "review"), banded


class LogFileError(RuntimeError):
    """The review log cannot be read or written."""


def summary_columns(detections, width, height):
    """Log columns that can be worked out from the banded detections."""
    classes = {d["class"] for d in detections}
    return {"width": width, "height": height, "detection_count": len(detections),
            "max_confidence": max((d["confidence"] for d in detections), default=""),
            "has_crack": "crack" in classes, "has_hole": "hole" in classes,
            "needs_human_review": True}


def read_log(path):
    """Return (column names, rows as dicts, spreadsheet row number of each row).

    Empty rows are left out but still counted, so the numbers match what Excel shows.
    Raises LogFileError if it is not a review log.
    """
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            records = list(csv.reader(f))
    except OSError as e:
        raise LogFileError(f"cannot open log file {path}: {e.strerror}") from e
    except (ValueError, csv.Error) as e:
        raise LogFileError(f"cannot read log file {path}: {e}\nIt must be saved as UTF-8. "
                           "Excel 2010 and older cannot do that; use LibreOffice or VS Code.") from e
    fields = records[0] if records else []
    used = [(n, r) for n, r in enumerate(records[1:], 2) if any(cell.strip() for cell in r)]
    rows = [dict(zip(fields, r + [""] * (len(fields) - len(r)))) for _, r in used]
    missing = [c for c in V1_FIELDS if c not in fields]
    if missing:
        raise LogFileError(f"{path} is not a review log: columns {missing} are missing. Excel may "
                           "have saved it in another format. Rename it, or use another --log path.")
    return fields, rows, [n for n, _ in used]


def upgrade_log(path, fields, rows):
    """Add the newer columns to an older log. The old file is kept as a backup."""
    for row in rows:
        try:
            data = Path(row["image_path"]).read_bytes()
            height, width = decode_image(data, row["image_path"]).shape[:2]
            sha = hashlib.sha256(data).hexdigest()
        except (OSError, ValueError):
            sha = width = height = ""            # photo moved: leave blank rather than guess
        new = {"sha256": sha, "triage_bucket": row["triage"],
               **summary_columns(json.loads(row["detections"]), width, height)}
        for name, value in new.items():
            if not row.get(name):
                row[name] = value
    fields = fields + [c for c in LOG_FIELDS if c not in fields]
    temp = path.with_name(path.name + ".tmp")
    with open(temp, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)
    backup = path.with_name(f"{path.stem}.backup-{datetime.now():%Y%m%d-%H%M%S}{path.suffix}")
    shutil.copy2(path, backup)
    os.replace(temp, path)
    print(f"Upgraded {path.name} with new columns; the old version is {backup.name}", file=sys.stderr)
    return fields, rows


class ReviewLog:
    """The triage CSV. Only adds rows, so your review_status entries are never changed."""

    def __init__(self, path):
        self.path = path = Path(path)
        if path.suffix.lower() != ".csv":
            raise LogFileError(f"log file {path} must end in .csv. To use the default log, put the "
                               "photo or folder before --log.")
        try:
            if path.exists() and path.stat().st_size:
                self.fields, rows, _ = read_log(path)
                if any(c not in self.fields for c in LOG_FIELDS):
                    self.fields, rows = upgrade_log(path, self.fields, rows)
                with open(path, "rb+") as f:      # make sure the last row is finished
                    f.seek(-1, 2)
                    if f.read(1) not in b"\r\n":
                        f.write(b"\r\n")
                self.file = open(path, "a", newline="", encoding="utf-8")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                self.fields, rows = LOG_FIELDS, []
                # -sig writes a mark that makes Excel show Amharic correctly
                self.file = open(path, "w", newline="", encoding="utf-8-sig")
                csv.writer(self.file).writerow(LOG_FIELDS)
        except (OSError, ValueError, KeyError) as e:
            raise LogFileError(self._message(e)) from e
        self.seen = {r["sha256"]: r for r in rows if r["sha256"]}

    def _message(self, e):
        return f"cannot use log file {self.path}: {e}\nIf it is open in Excel, close it first."

    def add(self, record):
        row = {**record, "detections": json.dumps(record["detections"], ensure_ascii=False),
               "review_status": ""}
        try:
            csv.DictWriter(self.file, self.fields, restval="").writerow(row)
            self.file.flush()                    # an interrupted batch keeps what is done
        except OSError as e:
            raise LogFileError(self._message(e)) from e
        self.seen[record["sha256"]] = {k: str(v) for k, v in row.items()}


def add_options(ap):
    """Options shared with infer_damage_wsl.py."""
    def fraction(text):
        value = float(text)
        if not 0 <= value <= 1:
            raise argparse.ArgumentTypeError("must be between 0 and 1")
        return value
    ap.add_argument("image", nargs="?", help="photo, or folder of photos (default: a sample test image)")
    ap.add_argument("--conf", type=fraction, default=0.25, help="lowest confidence to report")
    ap.add_argument("--iou", type=fraction, default=0.45, help="overlap at which boxes are merged")
    ap.add_argument("--high-conf", type=fraction, default=HIGH_CONF,
                    help="confidence from which a detection is in the 'high' band")
    ap.add_argument("--log", nargs="?", type=Path, const=LOG_PATH, metavar="CSV",
                    help=f"add the result to a review log (default: {LOG_PATH.relative_to(ROOT)})")
    ap.add_argument("--force", action="store_true",
                    help="with --log: also run photos that are already in the log (adds new rows)")
    ap.add_argument("--check", action="store_true", help="only test that the model loads and runs")


def find_images(folder):
    """Image files directly inside a folder, in name order."""
    files = sorted(p for p in folder.iterdir() if p.is_file())
    images = [p for p in files if p.suffix.lower() in IMAGE_TYPES]
    if len(files) > len(images):
        print(f"Ignored {len(files) - len(images)} file(s) that are not photos", file=sys.stderr)
    if any(p.is_dir() for p in folder.iterdir()):
        print("Subfolders are not searched; run them one by one", file=sys.stderr)
    if not images:
        raise FileNotFoundError(f"No photos in folder: {folder}")
    return images


def run_and_report(args, model_path, predict):
    """Handle one photo or a folder: predict, log if asked, print JSON. Returns the exit code.

    predict(image array) returns (engine, detections).
    """
    target = Path(args.image or sample_image()).resolve()
    batch = target.is_dir()
    images = find_images(target) if batch else [target]
    try:
        log = ReviewLog(args.log) if args.log else None    # before predicting: fail early
    except LogFileError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    model = f"{Path(model_path).parent.name}/{Path(model_path).name}"
    results, failed, skipped, differs = [], [], 0, 0

    print(BANNER, file=sys.stderr)
    if batch and not log:
        print("Results are not being saved. Add --log to save them and to be able to resume.",
              file=sys.stderr)
    try:
        for n, path in enumerate(images, 1):
            try:
                data = path.read_bytes()
                sha = hashlib.sha256(data).hexdigest()
                old = log.seen.get(sha) if log and not args.force else None
                if old:
                    skipped += 1
                    differs += (old["conf_threshold"], old["model"]) != (str(args.conf), model)
                    results.append({"image": str(path), "sha256": sha, "skipped": "already logged",
                                    "triage": old["triage"]})
                    continue
                img = decode_image(data, path)
            except (OSError, ValueError) as e:
                if not batch:
                    raise
                failed.append(str(path))
                print(f"[{n}/{len(images)}] {path.name}: ERROR: {e}", file=sys.stderr)
                continue
            engine, found = predict(img)
            triage, found = add_bands(found, args.high_conf)
            record = {"image_path": str(path), "model": model, "engine": engine,
                      "conf_threshold": args.conf, "high_conf": args.high_conf, "triage": triage,
                      "triage_bucket": triage, "detections": found, "sha256": sha,
                      "logged_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                      **summary_columns(found, img.shape[1], img.shape[0])}
            if log:
                log.add(record)
            results.append({"image": str(path), **{k: record[k] for k in (
                "engine", "conf_threshold", "triage", "needs_human_review", "detections",
                "sha256", "width", "height")}})
            if batch:
                print(f"[{n}/{len(images)}] {path.name}: {triage} ({len(found)})", file=sys.stderr)
    except LogFileError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    finally:
        if log:
            log.file.close()

    done = [r for r in results if "skipped" not in r]
    if batch:
        output = {"folder": str(target), "processed": len(done), "skipped": skipped,
                  "failed": failed, "needs_human_review": True,
                  "triage_counts": dict(Counter(r["triage"] for r in done)), "results": results}
    else:
        output = results[0]
    print(json.dumps(output, indent=2, ensure_ascii=False))
    if skipped:
        print(f"Skipped {skipped} photo(s) already in the log. Use --force to run them again.",
              file=sys.stderr)
    if differs:
        print(f"  {differs} of them were logged with another --conf or model.", file=sys.stderr)
    if log:
        print(f"Added {len(done)} row(s) to {args.log}", file=sys.stderr)
    if failed:
        print(f"ERROR: {len(failed)} photo(s) could not be read. iPhone .heic photos must be "
              "converted to .jpg first.", file=sys.stderr)
        return 5
    return 0


def sample_image():
    if (SAMPLE_DIR / SAMPLE_NAME).is_file():
        return SAMPLE_DIR / SAMPLE_NAME
    found = sorted(p for p in SAMPLE_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not found:
        raise FileNotFoundError(f"No sample image in {SAMPLE_DIR}. Give an image path instead.")
    return found[-1]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Find cracks and holes in a photo.")
    add_options(ap)
    ap.add_argument("--engine", choices=ENGINES, default="auto")
    ap.add_argument("--model", type=Path, default=MODEL_PATH)
    args = ap.parse_args(argv)
    try:
        name, _ = get_engine(args.engine, args.model)
        if args.check:
            print(f"OK: {args.model.name} runs with {name}; classes {CLASS_NAMES}")
            return 0
        return run_and_report(args, args.model, lambda img: (
            name, predict_array(img, args.conf, args.iou, args.engine, args.model)))
    except ModelFileError as e:
        code, msg = 3, e
    except EngineError as e:
        code, msg = 4, e
    except (OSError, ValueError) as e:
        code, msg = 5, e
    print(f"ERROR: {msg}", file=sys.stderr)
    return code


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):   # let Windows print Amharic file names
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(main())
