# Project guide: requirements and every step

How the ASTU damage-triage model was built, from raw data to reviewed results, and how to repeat it. Written for team members and advisors; no machine-learning experience is needed.

**In one sentence:** a phone photo of a wall goes in, a YOLOv8 model draws boxes around cracks and holes, the result is saved in a log, and a person checks it.

**Status (v1, December 2026):** the software works, but the model is weak and has never been tested on ASTU photos. A person must check every photo.

**Contents:** [1 Requirements](#1-requirements) · [2 Overview](#2-overview) · [3 Steps](#3-step-by-step) · [4 Results](#4-results-and-limits) · [5 Problems and fixes](#5-problems-we-met-and-how-to-fix-them) · [6 What is next](#6-what-is-next) · [7 Word list](#7-word-list)

---

## 1. Requirements

### 1.1 What the system must do

| # | Requirement | Status |
|---|---|---|
| F1 | Find cracks and holes in a photo and draw a box around each | Done, low accuracy |
| F2 | Process a whole folder and continue after an interruption | Done |
| F3 | Skip photos that were already processed | Done |
| F4 | Save every result in a CSV log and never overwrite a person's verdict | Done |
| F5 | Make a review queue and picture sheets | Done |
| F6 | Mark every result as needing human review | Done |
| F7 | Calculate accuracy from the reviewers' verdicts | Done, no ASTU verdicts yet |
| F8 | Be usable from the backend through a Python function | Function ready, not connected |
| F9 | Rank damage by how serious it is | Draft only, do not use |
| F10 | Detect water leaks, electrical damage and broken windows | Not started, no photos |

### 1.2 Quality requirements

| # | Requirement | Status |
|---|---|---|
| Q1 | Runs on a normal Windows laptop without a graphics card (GPU) | Met: 60 large photos in about 8–11 s |
| Q2 | Gives the same results on Windows and Linux | Met: 260 of 260 photos |
| Q3 | One damaged photo does not stop a whole folder | Met |
| Q4 | Precision and recall of at least 0.60 for each class (proposed) | **Not met** |
| Q5 | At least 90% of damaged ASTU photos flagged (proposed) | Not measured |
| Q6 | Datasets, photos and logs stay out of Git | Met |

### 1.3 Computer and accounts

| Need | Details |
|---|---|
| Windows computer | Windows 11 was used |
| Free disk space | About 3 GB for all the data and packages. Using only the finished model needs much less |
| Google account | For Google Colab, only to train |
| Linux or WSL2 | Optional: Ubuntu, to run the same model on Linux |

### 1.4 Software

| Software | Version used | Used for |
|---|---|---|
| Python | 3.12.10 | Everything on Windows |
| opencv-python | 5.1.0 (5.1 or newer needed) | Reading photos and running the model |
| numpy | 2.5.5 | Calculations |
| pandas | 3.1.2 | Boston 311 and L-TOWN tables |
| pillow | 13.0.0 | Preparing the image dataset |
| ultralytics | 8.4.261 | Training, **in Colab only** |
| onnxruntime | 1.32 | Running the model on Linux only |

[requirements.txt](../requirements.txt) installs the Windows packages and [requirements-infer-linux.txt](../requirements-infer-linux.txt) the Linux ones. PyTorch and Ultralytics are **not** needed to use the model on Windows.

### 1.5 Data and model files

These are not on GitHub. Get them from the project team.

| File | Save it as | Needed for |
|---|---|---|
| Trained model, 12.7 MB | `models/crack_baseline_v1/best.onnx` | Using the model |
| Crack / Hole / Normal images | `data/raw/crack_hole_normal.zip` | Repeating the training |
| Boston 311 tickets | `data/raw/boston_311.zip` | Ticket practice only |
| L-TOWN water network | `data/raw/ltown_water_network.zip` | Water-sensor practice only |

### 1.6 Licences to settle before publishing

- The source page and licence of each dataset are not recorded yet.
- The model file states the **AGPL-3.0** licence, because it was trained with Ultralytics YOLO. This can require sharing source code if the system is offered to others. Ask your advisor.

---

## 2. Overview

```
 raw zip files                                                   (data/raw)
      |  Steps 2-3: unpack and inspect
 original images and labels                                      (data/extracted)
      |  Step 4: clean, remove duplicates, split
 clean dataset: train / val / test                               (data/processed/crack_clean)
      |  Steps 5-6: zip, upload to Colab, train
 best.pt  --export-->  best.onnx                                 (models/crack_baseline_v1)
      |  Steps 7-8: run on photos
 triage_log.csv                                                  (data/processed/triage)
      |  Step 9: queue and picture sheets
 a person writes verdicts
      |  Step 10: accuracy report
 decision: use it, collect more data, or train v2
```

| Folder or file | Content |
|---|---|
| `data/` | Datasets. Only [data/README.md](../data/README.md) is on GitHub |
| `models/crack_baseline_v1/` | The model, plus the training scores in `results.csv` |
| `scripts/` | All programs |
| `tests/` | Automatic tests |
| `docs/` | This guide and the [audit report](triage_audit.md) |

| Script | Job |
|---|---|
| `prepare_crack_yolo.py` | Clean the crack images and split them |
| `infer_damage.py` | Run the model on Windows |
| `infer_damage_wsl.py` | Run the model on Linux |
| `make_review_sheets.py` | Make the review queue and picture sheets |
| `audit_triage.py` | Check the log and measure accuracy |
| `sample_boston_311.py` | Make a small ticket sample (separate module) |
| `inspect_ltown_smoke.py` | Check the water-sensor files (separate module) |

---

## 3. Step by step

**To use the finished model only:** do Step 1, copy `best.onnx` to its place, then go to Step 7.

Run every command in PowerShell from the project folder, unless the step says Colab or Linux.

### Step 1. Set up the project

```powershell
git clone https://github.com/Mahi122130/campus-damage-detection-ml.git
cd campus-damage-detection-ml
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

**Why:** `.venv` is a private Python folder, so this project's packages do not disturb other projects.

If the repository is private, you must be invited on GitHub before you can clone it.

### Step 2. Organise the data

Put the zip files in `data/raw/` with the names in [section 1.5](#15-data-and-model-files), then unpack them:

```powershell
Expand-Archive data\raw\crack_hole_normal.zip data\extracted
Rename-Item data\extracted\Crack_Hole_Normal_Dataset crack_hole_normal

# Optional: the two other datasets
Expand-Archive data\raw\boston_311.zip data\extracted\boston_311
Expand-Archive data\raw\ltown_water_network.zip data\extracted\ltown_water_network
```

| Folder | Rule |
|---|---|
| `data/raw` | Original zips. Never edit |
| `data/extracted` | Unpacked originals. Never edit |
| `data/processed` | Made by our scripts. Can be rebuilt, **except** your review decisions and the triage log |

**Why:** if cleaning goes wrong, you can always start again from the originals.

### Step 3. Inspect the data

Every dataset was checked before use. What we found in the crack dataset (2,000 labelled images):

| Problem | Why it matters |
|---|---|
| The validation setting pointed to the training images | Scores would look excellent but mean nothing |
| 82 of 400 test images were also in the training set | The model would be tested on images it had already seen |
| Class numbers in the test folder were inconsistent | A crack could be learned as a hole |
| "Normal" was a box around the whole image | It taught the model nothing useful |

Two decisions followed:

- **Do not merge** the crack images with the medicine-sticker dataset (LIFA). Its class `1` means a sticker and ours means a crack, and its boxes have a different format.
- **Keep Boston 311 and L-TOWN separate.** They are tables, not photos, so they cannot train this model.

Full details: [data/README.md](../data/README.md).

### Step 4. Clean the images and split them

```powershell
.venv\Scripts\python scripts\prepare_crack_yolo.py
```

The script:

1. Finds and removes exact copies.
2. Drops the "normal" class. Undamaged images stay as *background*, with an empty label file.
3. Changes the classes to `0 = crack`, `1 = hole`.
4. Holds back images whose labels cannot be trusted.
5. Keeps look-alike damage photos in the same split, so the test stays fair.
6. Splits the images 70 / 15 / 15 with a fixed random seed, so the same input and decisions give the same split.

| Split | Images | Used for |
|---|---|---|
| train | 1,219 | Learning |
| val | 261 | Checking progress during training |
| test | 260 | Final score |

**Optional review:** 177 images are still held back. Look at `data/processed/crack_clean/review/sheet_*.png`, fill in the `decision` column of `needs_review.csv` in the same folder, and run the script again. The top of the script lists the allowed answers. Back up that CSV, because it is hand-made work. New decisions change the splits, so old and new scores are then not directly comparable.

### Step 5. Make the zip for Colab

Save this as `make_zip.py` in the project folder:

```python
import zipfile
from pathlib import Path

root = Path("data/processed/crack_clean")
with zipfile.ZipFile("crack_clean_colab.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(root.rglob("*")):
        name = f.relative_to(root)
        if f.is_file() and name.parts[0] != "review":
            z.write(f, name.as_posix())
    print(len(z.namelist()), "files")
```

```powershell
.venv\Scripts\python make_zip.py
```

It should print `3481 files`: 1,740 images, 1,740 labels and `data.yaml`. The number changes if you added review decisions.

**Do not use `Compress-Archive`.** The version in Windows PowerShell 5.1 writes folder names in a way that breaks on Colab.

### Step 6. Train in Google Colab

**Why Colab:** training needs a GPU, and Colab offers one for free.

> The original Colab notebook is not in this repository. The settings below were read from the trained model file, `best.pt`. The commands are rebuilt from them and have not been run again, so a new model may differ slightly.

1. Open <https://colab.research.google.com> and create a new notebook. Do **not** open the zip with "Upload notebook"; that causes a JSON error.
2. Choose **Runtime > Change runtime type > GPU**.
3. Click the **folder icon** on the left and upload `crack_clean_colab.zip`. Wait until the upload finishes.
4. Run:

```python
!pip install ultralytics==8.4.261
!unzip -q /content/crack_clean_colab.zip -d /content/crack_clean
```

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")            # small model, already trained on everyday objects
model.train(data="/content/crack_clean/data.yaml", epochs=15, imgsz=640, batch=16)

best = YOLO(model.trainer.best)       # the best version, saved as best.pt
best.export(format="onnx", imgsz=640)
print(model.trainer.best)             # shows the folder with best.pt and best.onnx
```

5. Download `best.onnx`, `best.pt` and `results.csv`. Colab deletes its files when the session ends.
6. Put them in a folder under `models/`. For a new model, use a new name such as `crack_v2`, so v1 is not overwritten.

| Setting | Value | Meaning |
|---|---|---|
| Model | `yolov8n` | The smallest YOLOv8, fast without a GPU |
| Epochs | 15 | How many times it sees all training images |
| Image size | 640 | Photos are resized to 640 × 640 |
| Batch | 16 | Images learned from at a time |
| Optimizer | AdamW, starting rate 0.001667 | Chosen automatically by Ultralytics |
| Seed | 0 | Makes random choices repeatable |

Training took about 4 minutes. Final validation scores: precision 0.54, recall 0.38, mAP50 0.40.

**Why two model files:** `best.pt` is for more training and needs PyTorch. `best.onnx` is the same model in a common format that OpenCV can run without PyTorch.

### Step 7. Check the model on your computer

```powershell
.venv\Scripts\python scripts\infer_damage.py --check
.venv\Scripts\python scripts\infer_damage.py "path\to\photo.jpg" --conf 0.10
```

The first command should print `OK: best.onnx runs with opencv`. A note that onnxruntime was skipped is normal on Windows.

For each photo, the script:

1. Reads it and turns it upright.
2. Resizes it to 640 × 640 with grey padding, so the damage is not stretched.
3. Runs the model.
4. Drops boxes below the confidence limit and merges overlapping ones.
5. Converts the boxes back to the original photo size and prints the result as JSON.

**Linux:** the one-time setup is at the top of [infer_damage_wsl.py](../scripts/infer_damage_wsl.py). It gives the same results.

**Backend (F8):** with `scripts/` on the Python path:

```python
from infer_damage import predict_damage
predict_damage("photo.jpg", conf=0.10)   # -> [{"class", "confidence", "xyxy"}, ...]
```

`xyxy` is the box: left, top, right, bottom, in pixels.

### Step 8. Run a folder of photos

Prepare the photos first:

- Use only English letters and digits in photo **and folder** names. Excel 2010 destroys Amharic names when it saves.
- Convert iPhone `.heic` photos to `.jpg`.
- Put all photos directly in one folder; subfolders are not searched.

```powershell
.venv\Scripts\python scripts\infer_damage.py "path\to\photos" --log --conf 0.10 --high-conf 0.30
```

This adds one row per photo to `data/processed/triage/triage_log.csv`. Run it again to continue; photos already in the log are skipped, even if renamed. `--force` runs them again.

| Option | Meaning |
|---|---|
| `--conf 0.10` | Report everything the model is at least 10% sure about. **Always use this**; the default 0.25 misses far more |
| `--high-conf 0.30` | Put boxes of 30% and above in the "high" group |

| Result | Meaning |
|---|---|
| `high_confidence` | At least one box in the "high" group. Still needs checking |
| `review` | Only weaker boxes |
| `no_detection` | Nothing found. This does **not** mean there is no damage |

### Step 9. Review the photos

```powershell
.venv\Scripts\python scripts\make_review_sheets.py --no-detection 1000
```

`--no-detection 1000` includes up to 1,000 photos where nothing was found, so missed damage can be seen.

1. Open the pictures in `data/processed/triage/sheets/`.
2. Find the photo in `review_queue.csv`; `log_row` is its row number in `triage_log.csv`.
3. Write the verdict in the `review_status` column of **`triage_log.csv`**. The queue file is rebuilt every time.
4. Save and close the file. Do not sort it before saving.

| Code | Meaning |
|---|---|
| `tp_crack`, `tp_hole` | The box is right |
| `fp_crack`, `fp_hole` | There is a box but no damage |
| `fn_crack`, `fn_hole` | There is damage but no box |
| `crack_called_hole`, `hole_called_crack` | Damage is there, but the name is wrong |
| `ok_empty` | No box and no damage |
| `unsure` | Cannot tell |

Give one code per box, plus one for each missed damage. You can add tags such as `close`, `far`, `wet`, `dark` or `sev_major`. Example: `tp_hole*2; fn_crack; far; wet`.

More rules are in [the audit report](triage_audit.md#4-how-to-fill-in-review_status).

### Step 10. Measure the accuracy

```powershell
# Check the log and score your verdicts
.venv\Scripts\python scripts\audit_triage.py log

# Score the model on the labelled dataset photos (needs Step 4)
.venv\Scripts\python scripts\audit_triage.py benchmark --split test
```

Both commands only read files; they change nothing.

### Step 11. Run the tests

```powershell
.venv\Scripts\python tests\test_triage.py
```

There are 8 tests, and the output should end with `OK`. Two are skipped if the model or dataset is missing. Run them after every change to the scripts.

### Step 12. Save changes to GitHub

```powershell
git status
git add docs scripts tests README.md
git commit -m "Describe the change"
git push
```

Read the `git status` list first. `.gitignore` keeps datasets, models, triage logs, zips and `.venv` out, but photos in other folders could still be added by mistake.

### Separate modules: tickets and water sensors

These do not affect the damage model. No model has been trained on them.

```powershell
.venv\Scripts\python scripts\sample_boston_311.py      # 9,000 tickets in 9 groups, and 2,015 ticket pairs
.venv\Scripts\python scripts\inspect_ltown_smoke.py    # only prints checks
```

---

## 4. Results and limits

Measured on 260 labelled dataset photos, **not** ASTU photos:

| | `--conf 0.10` (use this) | `--conf 0.25` (default) |
|---|---|---|
| Damaged photos flagged | 93% | 44% |
| "No detection" photos that do have damage | 8% | 39% |
| Precision: crack / hole | 0.40 / 0.43 | 0.69 / 0.65 |
| Recall: crack / hole | 0.36 / 0.56 | 0.13 / 0.28 |

The model is fairly good at noticing that a photo has damage, but poor at finding every crack and hole.

**Limits**

- The dataset photos are black and white and not from ASTU. Campus results will probably be worse.
- The model was trained for only 15 epochs.
- Damage seen from far away is missed more often.
- `draft_severity_score` depends on how close the camera was. Do not use it to decide what to repair first.

**Verdict:** ready for collecting and reviewing ASTU photos. Not ready to make decisions. Full report: [triage_audit.md](triage_audit.md).

---

## 5. Problems we met and how to fix them

| Problem | Cause | Fix |
|---|---|---|
| Colab: `Unexpected token 'P', "PK"... is not valid JSON` | The zip was opened as a notebook | Upload it with the folder icon (Step 6) |
| Colab cannot find the image folders | The zip was made with `Compress-Archive` | Make it as in Step 5 |
| Python closes with `0xC0000005` on Windows | torch or onnxruntime crashes on the laptop used | Use `infer_damage.py`, which runs the model with OpenCV |
| Amharic names become `???` | Excel 2010 cannot save them in a CSV | Use English names, or edit with LibreOffice |
| "cannot use log file" | The log is open in Excel | Close Excel and run again |
| A photo is reported as unreadable | It is `.heic` or damaged | Convert it to `.jpg` or take it again |

| Exit code | Meaning |
|---|---|
| 0 | OK |
| 1 | `audit_triage.py` only: problems found in the log |
| 2 | Wrong options, or the log cannot be used |
| 3 | Model file missing |
| 4 | The model cannot be run |
| 5 | A photo is missing or unreadable; the others were still processed |

To see the code of the last command, run `$LASTEXITCODE`.

---

## 6. What is next

1. Collect ASTU photos: at least 60 with damage and 60 without, from different buildings. Get permission, and avoid people's faces.
2. Do Steps 8–10 and review **every** photo.
3. Keep about a third of the photos, chosen by building, for testing only.
4. Draw correct boxes on the rest. Verdict codes measure accuracy but cannot train the model.
5. Decide on the 177 held-back images (Step 4).
6. Train v2 for more than 15 epochs and compare it with v1 on the same test photos.
7. Ask ASTU maintenance staff how they judge urgency. The questions are in [the audit report](triage_audit.md#questions-for-astu-maintenance-staff).
8. Save the Colab notebook in the repository next time.

---

## 7. Word list

| Word | Meaning |
|---|---|
| Dataset | The images and correct answers used to teach and test the model |
| Label | The correct answer for an image: what the damage is and where |
| Class | A type of thing to find; here crack or hole |
| Background | An image without damage |
| Train / val / test | Images for learning / for checking during training / for the final score |
| Epoch | One pass through all training images |
| Confidence | How sure the model is, from 0 to 1. It does not say how bad the damage is |
| Precision | Of the boxes drawn, the share that are right |
| Recall | Of the real damage, the share that is found |
| IoU | How much two boxes overlap, from 0 to 1. A box counts as right from 0.5 |
| mAP50 | One score that combines precision and recall; higher is better |
| Inference | Using a trained model on new photos |
| Triage | Sorting photos so a person knows what to look at first |
| ONNX | A common file format for models |
| YOLO | The family of fast object-finding models used here |
