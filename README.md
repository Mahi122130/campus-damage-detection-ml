# ASTU Damage Triage (v1)

Finds **cracks** and **holes** in photos of campus buildings and puts them in order for a person to review. This is the computer-vision part of an ASTU senior project on smart campus facility management.

> **This model does not decide anything. A person must review every photo.**
> It is a v1 baseline that misses a lot: at the default `--conf 0.25` it finds only about 17% of labelled damage. "No detection" does **not** mean "no damage", so every result says `needs_human_review: true`. It has not been tested on ASTU photos yet.

**New here?** [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md) explains the requirements and every step, from raw data to results.

## Setup (Windows, Python 3.12)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

**The model is not in this repository.** Get `best.onnx` (12.7 MB) from the project team and save it as `models/crack_baseline_v1/best.onnx`. Then check it:

```powershell
.venv\Scripts\python scripts\infer_damage.py --check
```

## Workflow

```powershell
# 1. Run a folder of photos. Run it again to continue; logged photos are skipped.
.venv\Scripts\python scripts\infer_damage.py "path\to\photos" --log --conf 0.10 --high-conf 0.30

# 2. Make the review queue and picture sheets, including photos without a detection
.venv\Scripts\python scripts\make_review_sheets.py --no-detection 1000

# 3. Look at data\processed\triage\sheets\ and write a verdict for each photo in the
#    review_status column of data\processed\triage\triage_log.csv (not in review_queue.csv)

# 4. Check the log and calculate accuracy from the verdicts
.venv\Scripts\python scripts\audit_triage.py log
```

Example verdict: `tp_hole*2; fn_crack; far; wet`. All codes are listed at the top of [scripts/audit_triage.py](scripts/audit_triage.py).

**Use only English letters and digits in photo and folder names.** Excel 2010 permanently turns Amharic names into `???` when it saves the log. Also, do not sort the log and save it, because the queue refers to its row numbers.

Convert iPhone `.heic` photos to `.jpg` first. Subfolders are not searched.

## Accuracy

Measured on 260 labelled dataset photos, **not** ASTU photos:

| | `--conf 0.10` (use this) | `--conf 0.25` (default) |
|---|---|---|
| Damaged photos flagged | 93% | 44% |
| "No detection" photos that do have damage | 8% | 39% |
| Labelled damage found (recall): crack / hole | 36% / 56% | 13% / 28% |
| Boxes that are right (precision): crack / hole | 40% / 43% | 69% / 65% |

`draft_severity_score` is an untested draft. Do not use it to set repair priorities. Details: [docs/triage_audit.md](docs/triage_audit.md).

## Windows and Linux

| | Windows | Linux / WSL2 |
|---|---|---|
| Script | `scripts/infer_damage.py` | `scripts/infer_damage_wsl.py` |
| Engine | OpenCV | ONNX Runtime |
| Packages | `requirements.txt` | `requirements-infer-linux.txt` |

Both gave the same results on all 260 test photos. Linux setup steps are at the top of the script.

**Exit codes:** 0 OK, 2 wrong arguments or unusable log, 3 model missing, 4 no engine can run the model, 5 photo missing or unreadable.

## Tests

```powershell
.venv\Scripts\python tests\test_triage.py
```

Tests that need the model and dataset are skipped if those files are missing.

## Not in this repository

Datasets, model weights, triage logs and photos are ignored by Git. [data/README.md](data/README.md) describes the datasets. Their licences still need to be confirmed, and this project has no licence of its own yet.
