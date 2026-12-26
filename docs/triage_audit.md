# Damage-triage pipeline: verification report

26 December 2026. Model `crack_baseline_v1/best.onnx`, OpenCV 5.1 on Windows, ONNX Runtime 1.32 on Ubuntu (WSL2).

## Verdict: Needs v2 data

| Question | Verdict |
|---|---|
| Is the software correct enough to use? | **Go**, after two bug fixes made during this audit |
| Collect and review ASTU photos, a person checking **every** photo? | **Go**, with `--conf 0.10` |
| Rely on the model to decide, skip photos, or rank urgency? | **Hold.** Accuracy is too low, and it has never been measured on ASTU photos |

**What this audit could not check:** no production log, queue or sheets exist yet, and no photo has a human verdict. Pipeline checks used temporary logs of the same format. Accuracy comes from labelled *dataset* photos: grayscale, not from ASTU, and similar to the training photos. Expect different, probably worse, results on campus.

---

## 1. Pipeline and data integrity

### Results

| Check | Result |
|---|---|
| Exit codes 0, 2, 3, 4, 5 on Windows | Pass (15 cases) |
| Exit codes 0, 2, 5 on Linux | Pass (12 cases); 3 and 4 use the same code but were run on Windows only |
| Bad file inside a folder | Pass after fix 1: good photos are logged, the bad one is named, exit 5 |
| Run again, new `--conf`, no `--force` | Pass: log unchanged byte for byte; the user is told settings differ |
| Same with `--force` | Pass: new rows are added, old rows are untouched |
| Columns kept; `triage` equals `triage_bucket` | Pass |
| `log_row` points to the right row | Pass after fix 2: 138 of 138 on a 260-photo log; also with `--force` rows and line breaks in cells |
| Windows and Linux give the same results | Pass: 260 of 260 photos, every result column |
| Amharic file names, sideways phone photos (EXIF) | Pass |
| Log open in another program | Pass: exit 2, log unchanged |

### Bugs found and fixed

1. **One damaged file could stop a whole folder.** An image whose header claims an impossible size crashed the script with exit code 1, and later photos were not processed. It now counts as unreadable (exit 5) and the run continues.
2. **Empty rows broke `log_row`.** An empty line in the log shifted all later pointers, so a verdict could go to the wrong photo. A row cleared in Excel stopped the queue from being built (exit 2). Empty rows are now skipped but counted.

Also corrected: sizes that pandas rewrites as `640.0` are accepted, and error messages no longer suggest an Excel option that Excel 2010 lacks. Tests cover both bugs.

### Editing the log: what is safe

| Program | Result |
|---|---|
| **Excel 2010** (installed here; tested) | **Amharic names and folders become `???` for good.** Everything else survives. It has no "CSV UTF-8" option |
| pandas (tested) | Safe. Use `dtype=str` when reading and `encoding="utf-8-sig"` when saving |
| LibreOffice (not installed, not tested) | Should be safe if you choose UTF-8 and comma when opening and saving |
| VS Code (not tested) | Edits the text directly and keeps UTF-8 |

**Rule:** if you will save the log from Excel 2010, use only English letters and digits in photo **and folder** names. Otherwise use LibreOffice.

**Do not sort the log and save it.** The queue's row numbers become wrong until you rebuild it. `audit_triage.py log` detects this, and lost names too.

### Limits to know about

- **iPhone `.heic`:** reported as unreadable, exit 5. Convert to `.jpg`.
- **Subfolders:** not searched; a note is printed.
- **Bad files are tried again on every run,** so a folder with one bad file keeps giving exit 5 until it is removed.
- **`--force` after review** sends the photo back to the queue, because its boxes may have changed. The old verdict stays in the old row.
- **Do not run two batches on one log at the same time.** Both could log the same photos.

### Speed and memory

Tested with 60 photos of 12 megapixels:

| Step | Time | Peak memory |
|---|---|---|
| Batch | 8–11 s | 203 MB |
| Batch again (all skipped) | about 1 s | 103 MB |
| Review sheets, all 60 photos | 5–9 s | 120 MB |

A batch of 100 should take under 20 seconds. Opening the JPEG (about 105 ms) takes longer than the model (about 60 ms). There is no bottleneck at this size.

---

## 2. Accuracy

### On 260 labelled test photos (138 with damage)

A box is right if it overlaps the label by at least 0.5 (IoU). Ranges are 95% ranges.

| Setting | Class | Precision | Recall | F1 |
|---|---|---|---|---|
| `--conf 0.10` | crack | 0.40 (0.33–0.47) | 0.36 (0.29–0.44) | 0.38 |
| | hole | 0.43 (0.33–0.55) | 0.56 (0.42–0.70) | 0.49 |
| `--conf 0.25` | crack | 0.69 (0.54–0.84) | 0.13 (0.08–0.18) | 0.21 |
| | hole | 0.65 (0.48–0.80) | 0.28 (0.18–0.40) | 0.39 |

*Precision:* of the boxes drawn, how many are right. *Recall:* of the real damage, how much is found.

The validation photos give similar results. Naming is not the main problem: only 6 of 280 boxes had the wrong class. Many crack boxes are roughly in place but badly sized: with a looser overlap of 0.3, crack recall at 0.10 rises from 0.36 to 0.55.

### Per photo: is damage noticed at all?

| | `--conf 0.10` | `--conf 0.25` |
|---|---|---|
| Damaged photos flagged | **93%** (87–96%) | 44% (36–53%) |
| Undamaged photos flagged | 1% (0–4%) | 0% (0–3%) |
| **"No detection" photos that do have damage** | **8%** (4–13%) | **39%** (32–46%) |
| Damaged photos found by `--no-detection 9 / 30 / 50` | 1 / 3 / 4 | 3 / 14 / 22 |

At the default 0.25, "no detection" is wrong about 4 times in 10. **Always use `--conf 0.10` for triage.**

The 1% false-alarm figure is probably too good. Undamaged dataset photos are mostly concrete close-ups, while damaged ones are mostly walls, so the model may be recognising the photo style.

### Can the confidence number be trusted?

| Confidence | Boxes | Right |
|---|---|---|
| 0.10–0.15 | 145 | 28% |
| 0.15–0.25 | 65 | 42% |
| 0.25–0.30 | 23 | 57% |
| 0.30–0.40 | 37 | 76% |
| 0.40 and above | 10 | 60% (too few to judge) |

Confidence is too low rather than too high, and it does sort boxes up to about 0.30. The `high` band starts at 0.50, which only 2 of 280 boxes reach, so it is almost always empty. `--high-conf 0.30` is more useful: about 72% right on test, 74% on validation. "High" still needs review.

### Is the queue in a good order?

Photos with at least one right box, `--conf 0.10`:

| | Top 5 | Top 10 | Top 20 | Top 50 |
|---|---|---|---|---|
| By confidence (current queue) | 4 | 8 | 16 | 43 |
| By `draft_severity_score` | 5 | 9 | 17 | 42 |

There is no real difference. This only shows that the photos contain real damage, **not** that the most serious damage comes first. Nobody has rated severity yet, so that cannot be measured.

---

## 3. `draft_severity_score`: do not use it for priorities

Score = class weight (hole 1.0, crack 0.6) × √(box area ÷ photo area) × confidence × 100, for the worst box.

**Your concern is right: minor close-ups outrank major damage seen from far away.** All with confidence 0.40:

| Example | Score |
|---|---|
| Small chip, close-up (box 50% × 50%) | **20.0** |
| Hairline crack, close-up (80% × 25%) | 10.7 |
| Large hole, wide shot (12% × 12%) | 4.8 |
| Long crack along a wall, wide shot (60% × 4%) | **3.7** |

I also shrank the same 138 damaged photos onto a larger plain wall, to imitate stepping back:

| Photo size | Typical score | Photos with a right box |
|---|---|---|
| Original | 6.8 | 93 |
| 1/2 | 4.5 | 93 |
| 1/3 | 3.7 | 69 |
| 1/4 | 2.5 | 53 |

The damage is identical, but the score falls and the model misses more.

**Other weaknesses**

- Confidence means "how sure is the model", not "how bad is the damage". The score follows confidence more (rank correlation 0.68) than box area (0.21).
- Only the worst box counts: ten cracks score the same as one.
- A box around a diagonal crack is mostly undamaged wall.
- It ignores location, depth, water and exposed wires, which probably matter more than size.

**Improvement for v2:** put a size reference (such as an A4 sheet) beside the damage, or record close/mid/far. Keep model confidence out of severity. Let staff rate 50 photos, then choose weights that match their ratings.

### Questions for ASTU maintenance staff

1. Which would you repair first: a 10 cm hole in a plaster wall, or a 2 m crack in a concrete beam? Why?
2. At what crack width do you act? When do you call an engineer?
3. Does direction matter (diagonal, horizontal, vertical, stepped)?
4. How much more urgent are columns, beams and stairs than partition walls?
5. Which places come first: dormitories, laboratories, corridors, outdoor walls?
6. What makes damage urgent at any size: damp, exposed steel, wires, falling pieces?
7. Is one large hole worse than ten small cracks in the same room?
8. Which is worse: missing a serious case, or visiting ten harmless ones?
9. What response times do you use now, and for which levels?
10. Can two of you separately rate the same 50 photos minor / moderate / major? (If you disagree often, no formula can match you.)

---

## 4. How to fill in `review_status`

One word per photo is not enough, because a photo can hold a right box, a wrong box and missed damage. Give one code per box, plus one for each missed damage:

| Code | Meaning |
|---|---|
| `tp_crack`, `tp_hole` | The box is right |
| `fp_crack`, `fp_hole` | A box, but no damage there |
| `fn_crack`, `fn_hole` | Damage without a box |
| `crack_called_hole`, `hole_called_crack` | Damage is there, but the name is wrong |
| `ok_empty` | No boxes and no damage |
| `unsure` | Cannot tell; left out of the scores |

These replace `fp_box`, `fn_miss` and `wrong_class`, which do not say *which* class, so per-class scores could not be calculated.

**Tags:** `close` `mid` `far` | `dry` `wet` `mud` | `dark` `glare` `blur` | `sev_minor` `sev_moderate` `sev_major`

**Example:** two correct holes, one missed crack, taken from far away on a wet wall: `tp_hole*2; fn_crack; far; wet; sev_major`

**Rules**

- A box is right if it covers most of the damage and not much else.
- Judge every box. The audit script reports photos where the number of verdicts and boxes differ.
- Rate severity before looking at the draft score.
- Have a second person judge at least 20 of the same photos.

---

## 5. When is it ready?

These limits are proposals; agree on them with your advisor. "Now" is the dataset benchmark at `--conf 0.10`.

| Requirement, on ASTU photos | Now | Status |
|---|---|---|
| All tests and log checks pass | Yes | Pass |
| At least 60 damaged and 60 undamaged ASTU photos reviewed | 0 | Not started |
| At least 90% of damaged photos flagged, lower end of range about 80% | 93% on dataset photos | Unknown for ASTU |
| At most 20% of undamaged photos flagged | 1% on dataset photos | Unknown for ASTU |
| Precision at least 0.60 for each class | 0.40 / 0.43 | **Fail** |
| Recall at least 0.60 for each class | 0.36 / 0.56 | **Fail** |
| Top 10 by severity holds at least 7 photos rated `sev_major` (needs at least 10 such photos) | No ratings | Unknown |

Why 60 damaged photos: if 54 of 60 are flagged (90%), the 95% range is roughly 80–95%. With 20 photos it would be too wide to decide anything.

## 6. Next commands

```powershell
# 1. Run the ASTU photos (English file and folder names if you use Excel 2010)
.venv\Scripts\python scripts\infer_damage.py "C:\astu_photos" --log --conf 0.10 --high-conf 0.30

# 2. Make the queue and sheets, including ALL photos without a detection
.venv\Scripts\python scripts\make_review_sheets.py --no-detection 1000

# 3. Fill in review_status in data\processed\triage\triage_log.csv, then:
.venv\Scripts\python scripts\audit_triage.py log

# Any time: repeat the tests and the dataset benchmark
.venv\Scripts\python tests\test_triage.py
.venv\Scripts\python scripts\audit_triage.py benchmark --split test
```

For the first batch, review **every** photo. Checking only photos with boxes hides what the model missed.

**For the v2 model:**

1. Set aside about a third of the ASTU photos, by building, for testing only. Never train on them.
2. Draw correct boxes on the rest. Verdict codes measure accuracy but are not training labels.
3. Finish the 177 held-back dataset images in `crack_clean/review/`.
4. Add undamaged ASTU walls and wide shots, then train for longer than 15 epochs.
