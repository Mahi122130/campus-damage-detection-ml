"""Run the damage model in Linux/WSL2, away from the Windows DLL crashes.

One-time setup, inside Ubuntu, from the project folder
(Windows drive C: is /mnt/c there):
    sudo apt update && sudo apt install -y python3-venv
    python3 -m venv ~/astu-infer-venv
    ~/astu-infer-venv/bin/pip install -r requirements-infer-linux.txt

Use:
    ~/astu-infer-venv/bin/python scripts/infer_damage_wsl.py --check
    ~/astu-infer-venv/bin/python scripts/infer_damage_wsl.py photo.jpg
    ~/astu-infer-venv/bin/python scripts/infer_damage_wsl.py photo.jpg --log --conf 0.10
    ~/astu-infer-venv/bin/python scripts/infer_damage_wsl.py /mnt/c/photos --log --conf 0.10

Default engine: onnxruntime with best.onnx. Resizing, padding, classes, box filtering,
confidence bands, the review log and exit codes come from infer_damage.py, so both scripts behave the same.

--engine ultralytics uses best.pt and YOLO's own code instead. It is a reference to
compare against, and needs the optional packages in requirements-infer-linux.txt.
"""
import argparse
import functools
import sys

import infer_damage as base

PT_PATH = base.MODEL_PATH.with_name("best.pt")


@functools.lru_cache(maxsize=1)
def load_ultralytics():
    if not PT_PATH.is_file():
        raise base.ModelFileError(f"Model not found: {PT_PATH}")
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise base.EngineError(f"ultralytics cannot be used ({e}). "
                               "See the optional part of requirements-infer-linux.txt.") from e
    return YOLO(PT_PATH)


def predict_ultralytics(img, conf, iou):
    result = load_ultralytics()(img, conf=conf, iou=iou, imgsz=base.IMGSZ, rect=False,
                                device="cpu", verbose=False, agnostic_nms=True)[0]
    return [{"class": base.CLASS_NAMES[int(b.cls)], "confidence": round(float(b.conf), 3),
             "xyxy": [round(v, 1) for v in b.xyxy[0].tolist()]} for b in result.boxes]


def main():
    ap = argparse.ArgumentParser(description="Find cracks and holes in a photo (Linux/WSL2).")
    base.add_options(ap)
    ap.add_argument("--engine", choices=("onnxruntime", "opencv", "ultralytics"), default="onnxruntime")
    args = ap.parse_args()

    if sys.platform == "win32":
        print("ERROR: run this inside Ubuntu (WSL2). On Windows use scripts\\infer_damage.py.",
              file=sys.stderr)
        return 2
    if args.engine != "ultralytics":
        return base.main(["--engine", args.engine, *sys.argv[1:]])
    try:
        load_ultralytics()
        if args.check:
            predict_ultralytics(base.read_image(base.sample_image()), args.conf, args.iou)
            print(f"OK: {PT_PATH.name} runs with ultralytics")
            return 0
        return base.run_and_report(args, PT_PATH, lambda img: (
            "ultralytics", predict_ultralytics(img, args.conf, args.iou)))
    except base.ModelFileError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 3
    except base.EngineError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 4
    except (OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 5


if __name__ == "__main__":
    sys.exit(main())
