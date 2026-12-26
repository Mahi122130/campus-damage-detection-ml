# Datasets: ASTU Smart Campus ML

Inspected 2026-12-26. The files in use were then moved into this project and renamed at folder level; their contents are unchanged. No model has been trained.

## Summary

| Dataset | Size | ASTU module | Verdict |
|---|---|---|---|
| Crack / Hole / Normal | 2,000 labelled images | Facility damage detection (YOLOv8) | Useful after cleaning |
| LIFA entete/vin (OBB) | 1,088 labelled images | None directly; OCR practice only | Do not merge with cracks |
| Boston 311 requests, 2011–2020 | 1,786,603 rows, 863 MB | Ticket categorization, deduplication | Practice only: no complaint text |
| L-TOWN water network, 2018–2019 | 10 CSVs of 105,120 rows, plus a network file | Optional: sensor-based leak detection | Clean, but simulated; **not images** |
| Solar panel faults | 1,574 images | None directly | Off-topic, heavy duplication |
| Pipe leakage sensors | 5,000 rows | None directly | Sensor numbers, not photos |

**Do not merge the two YOLO datasets.** See [Merging](#merging-the-yolo-datasets).

## Where the files are

**In this project** (paths from the project root):

| Dataset | Extracted folder | Original archive |
|---|---|---|
| Crack / Hole / Normal | `data/extracted/crack_hole_normal/` | `data/raw/crack_hole_normal.zip` |
| Boston 311 | `data/extracted/boston_311/` | `data/raw/boston_311.zip` |
| L-TOWN water network | `data/extracted/ltown_water_network/` | `data/raw/ltown_water_network.zip` |

**Not in use, left in `Downloads`** (one level above the project):

| Dataset | Location in `Downloads` | Archive |
|---|---|---|
| LIFA | `lifa-entete-det-obb/` | `archive (4).zip` |
| Solar panels | not extracted | `archive (2).zip` |
| Pipe leakage | two `location_aware_gis_leakage_dataset*.csv` files | `archive (1).zip` |

An identical loose copy of the ten 311 CSVs and their PDF is also still in `Downloads`.

**Folder rules**

- `data/raw/`: original archives. Never edit.
- `data/extracted/`: unpacked originals. Never edit.
- `data/processed/`: cleaned or filtered copies made by our scripts. Safe to rebuild, except for the review decisions noted below.

Git ignores all three, so cloning the project does **not** download the data. Teammates need the archives separately.

**Preparing the data** (run from the project root; no training happens)

```powershell
py -3.12 -m venv .venv                                   # first time only
.venv\Scripts\python -m pip install -r requirements.txt  # first time only
.venv\Scripts\python scripts\prepare_crack_yolo.py       # -> data/processed/crack_clean/
.venv\Scripts\python scripts\sample_boston_311.py        # -> data/processed/boston_311_sample/
.venv\Scripts\python scripts\inspect_ltown_smoke.py      # only prints checks
```

Back up `data/processed/crack_clean/review/needs_review.csv` once you have filled it in: it is hand-made work, and Git ignores it.

**To fill in:** the download page and licence of each dataset. The files do not record them, and the project report needs them.

---

## 1. Crack / Hole / Normal

- **Format:** YOLO detection. Each label line is `class x_center y_center width height`, scaled 0–1.
- **Classes:** `0 = normal`, `1 = crack`, `2 = hole`
- **Module:** YOLOv8 facility damage detection (cracked walls)

| Split | Images | Labels | normal boxes | crack boxes | hole boxes |
|---|---|---|---|---|---|
| train | 1,600 | 1,600 | 682 | 1,285 | 596 |
| test | 400 | 400 | 214 | 305 | 194 |
| postmodeltest | 11 | none | – | – | – |

There is no validation split. `postmodeltest` is unlabelled, for trying a finished model by eye.

**Passed:** every train/test image has a label; no unreadable images, empty labels, invalid class IDs or out-of-range coordinates.

**Fix before training:**

1. **`val` points to the training images** in `data.yaml`. Validation scores would look excellent while proving nothing. Make a real validation split.
2. **`path` is wrong.** It says `./crackholenormaldataset`; the folder is `data/extracted/crack_hole_normal`. Correct it in the cleaned copy, not in the original.
3. **82 of the 400 test images are also in train** (identical pixels). Remove duplicates before splitting.
4. **The test folder's class numbers are unreliable.** In train, `1` is crack and `2` is hole. In test, `0`, `1` and `2` are each used for cracks, depending on the batch. This is why 46 of 83 identical image pairs have different classes on the two copies. Never use the test labels as they are.
5. **36 plain-concrete test images have pits or pale spots boxed as `1`.** By train numbering that means crack, which is wrong; they may have been meant as holes. Every JPEG in train is `normal`.
6. **"Normal" is mostly a box around the whole image** (670 of 682 in train). Better: drop this class and give undamaged images an empty label file, which YOLO treats as background.
7. **The model could cheat.** Most normal images are 227×227 concrete close-ups, while damage images are mostly wall photos. It may learn the photo style, not the damage. Add photos of undamaged ASTU walls.
8. **Train/test images are all grayscale.** Student photos will be in colour, so test on real phone photos.

**Cleaned copy:** `scripts/prepare_crack_yolo.py` uses the train folder's labels, treats full-frame "normal" images as background, removes duplicates, and holds back 177 images with untrusted labels for review. New classes: `0 = crack`, `1 = hole`.

| Split | Images | Background | With damage | crack boxes | hole boxes |
|---|---|---|---|---|---|
| train | 1,219 | 569 | 650 | 900 | 436 |
| val | 261 | 122 | 139 | 186 | 81 |
| test | 260 | 122 | 138 | 199 | 79 |

These counts change as review decisions are added.

`classes.txt` in the label folders lists `0, 1, 2` rather than names. Use the names in `data.yaml`.

## 2. LIFA entete/vin (OBB)

- **Content:** photos of price stickers on medicine boxes, apparently Algerian (prices in DA).
- **Format:** YOLO **OBB** (oriented, i.e. rotated, boxes). Each line is `class x1 y1 x2 y2 x3 y3 x4 y4`: nine values, not five.
- **Classes:** `0 = entete` (the lot/date strip), `1 = vin` (the whole sticker, probably short for *vignette*)
- **Module:** none directly. It could be practice for "find the label, then read it", the first half of serial-number OCR. It has no text transcriptions, so it cannot train or score OCR.

| Split | Images | Labels | Empty labels | entete boxes | vin boxes |
|---|---|---|---|---|---|
| train | 870 | 870 | 2 | 874 | 876 |
| val | 218 | 218 | 2 | 222 | 222 |

**Passed:** all images paired and readable; no duplicates found.

**Caveats:** 15 label lines (8 train, 7 val) have coordinates slightly outside 0–1 and may be rejected in training. There is no test split. `data.yaml` has no `nc` or `path`, though the names give two classes.

## Merging the YOLO datasets

**Not safe to merge**, for three separate reasons:

| Class ID | Crack dataset | LIFA |
|---|---|---|
| 0 | normal | entete |
| 1 | crack | vin |
| 2 | hole | – |

1. **Class IDs clash.** Every medicine sticker (`1`) would be learned as a crack.
2. **Box formats differ**, five values against nine. Some YOLO tools convert these silently, so there may be no error.
3. **Subjects are unrelated.** Renumbering the classes would fix reason 1 but still not help detect building damage.

When a *relevant* set is added later (leaks, electrical), first agree on one master list and renumber every dataset to it:

```
0 crack   1 hole   2 water_leak   3 electrical_damage   4 broken_window
```

Undamaged images get empty label files, not a class.

---

## 3. Boston 311 service requests

- **Content:** city service requests from Boston, USA. The dictionary is `datadictionary-crmvaluecodeindex.pdf`, in the same folder.
- **Format:** ten CSV files, UTF-8, with the same 29 columns. No malformed rows or repeated case IDs.
- **Module:** ticket categorization and semantic deduplication

| Year | MB | Rows | | Year | MB | Rows |
|---|---|---|---|---|---|---|
| 2011 (Jul–Dec) | 23.8 | 58,251 | | 2016 | 111.0 | 216,626 |
| 2012 | 47.7 | 118,097 | | 2017 | 131.6 | 251,495 |
| 2013 | 58.6 | 142,611 | | 2018 | 136.1 | 263,105 |
| 2014 | 62.8 | 147,814 | | 2019 | 131.7 | 259,496 |
| 2015 | 100.7 | 210,084 | | 2020 (to 8 Jul) | 59.1 | 119,024 |

**Key columns**

| Column | Use |
|---|---|
| `case_enquiry_id` | Unique ID |
| `case_title` | Short title, the only text from intake |
| `subject` > `reason` > `type` | Category levels: department, group, specific issue |
| `open_dt`, `location`, `latitude`, `longitude` | When and where; needed for deduplication |
| `closure_reason` | Staff notes written **after** the case; never use as classifier input |
| `source` | Phone, app, employee, etc. |

**Caveats**

1. **There is no complaint description.** In 85% of rows `case_title` just repeats `type`. A classifier given the title would score near 100% by copying the answer, and would not learn how students write.
2. **Titles leak answers in other ways**, such as `Missed Trash: District 07` or `PRINTED : JK`.
3. **Few indoor problems.** Parking, snow, street cleaning and trash dominate.
4. **Real duplicate links exist.** About 62,000 closure notes mention a duplicate, and 15,782 of those contain a full case ID. Since titles are canned, these links test matching by type, place and time, not by meaning.
5. **Text is English and American.** ASTU complaints may be in Amharic, Afaan Oromo or mixed language.

### Recommended small subset for a laptop

**Categorization: about 9,000 rows, up to 1,000 per label.** Take 2019 first (the last full year). Three labels have too few 2019 rows, so fill them from earlier years.

| Label | Filter | 2019 rows |
|---|---|---|
| waste | reason `Sanitation`, `Recycling` | 39,960 |
| roads_paths | reason `Highway Maintenance` | 28,609 |
| grounds | reason `Trees`, `Park Maintenance & Safety` (except its lighting type) | 15,339 |
| lighting | reason `Street Lights`; type `Parks Lighting/Electrical Issues` | 10,097 |
| pests | type `Rodent Activity`, `Bed Bugs`, `Pest` / `Mice Infestation - Residential` | 3,962 |
| graffiti | reason `Graffiti` | 2,995 |
| hvac | type `Heat - Excessive  Insufficient` | 905 (fill) |
| electrical | type `Electrical`, `No Utilities Residential - Electricity` | 625 (fill) |
| plumbing_water | type `Plumbing`, `No Utilities Residential - Water`, `Watermain Break` | 242 (fill) |

Skip type `Unsatisfactory Utilities - Electrical  Plumbing`, which mixes two labels. Some type names contain a double space, so match them exactly.

**Deduplication: 1,015 linked pairs from 2019** in these categories, where both cases are in the file. Add about 1,000 non-duplicate pairs (same type, different place or date).

Keep only: `case_enquiry_id, open_dt, case_title, reason, type, location, latitude, longitude, closure_reason`. Use the last one only to find duplicate links.

`scripts/sample_boston_311.py` builds this. Notes on the pair table:

- 134 of the 1,015 staff-linked pairs are over 300 m apart and 127 are over 60 days apart. Some may be wrong links, so check them before trusting scores.
- Do not use `same_type` or `how` as model input. All the made-up non-duplicates share a type, so these columns give away the answer.

This subset is good for learning the pipeline. **Results on it must not be reported as ASTU accuracy.**

---

## 4. L-TOWN water network (sensor data, not images)

**This cannot train YOLOv8 to find leaks in photos.** It contains numbers from pipe sensors and has no pictures. Keep it separate from the image datasets.

- **Content:** two years of readings from a *simulated* town water network, with the true leaks recorded. The network file says it was made by the KIOS Research and Innovation Center of Excellence for the BattLeDIM 2020 competition.
- **Format:** time-series CSVs plus `L-TOWN.inp`, a network model for the free EPANET simulator.
- **Module:** none of the current ones. Possible extension: sensor-based leak detection or water-pipe network simulation.
- **To fill in:** source URL and licence.

**CSV files** (one of each per year, 189 MB in total with the network file)

| File | Columns besides `Timestamp` | Content |
|---|---|---|
| `*_SCADA_Pressures.csv` | 33 junctions (`n1`, `n4`, ...) | Water pressure |
| `*_SCADA_Demands.csv` | 82 junctions | Water use from smart meters |
| `*_SCADA_Flows.csv` | `p227`, `p235`, `PUMP_1` | Flow through two pipes and the pump |
| `*_SCADA_Levels.csv` | `T1` | Tank water level |
| `*_Leakages.csv` | 14 pipes in 2018, 23 in 2019 | **The answers:** leak size per pipe, 0 = no leak |

Every CSV has 105,120 rows, one every 5 minutes from 1 January 00:00 to 31 December 23:55. There are no missing values, malformed rows or time gaps. Sensor columns are the same in both years, and every column name exists in `L-TOWN.inp`.

**Network size** (`L-TOWN.inp`, v1.2)

| Junctions | Pipes | Reservoirs | Tanks | Pumps | Valves |
|---|---|---|---|---|---|
| 782 | 905 (about 43 km) | 2 | 1 | 1 | 3 pressure-reducing |

**Reading the CSVs:** columns are separated by semicolons and decimals use commas (`6,79` means 6.79). With default settings pandas will read them wrongly. Use:

```python
pd.read_csv(path, sep=";", decimal=",", parse_dates=["Timestamp"])
```

**Suggested split:** 2018 for training/calibration, 2019 for testing/validation. Do not shuffle rows between years: neighbouring readings are nearly the same, so shuffling leaks answers into the test. If settings need tuning, hold back the last months of 2018 and keep 2019 for the final test.

**Caveats**

1. **Four leaks run through both years** (`p257`, `p427`, `p654`, `p810`). They start in 2018 and are still active at the end of 2019. Score the 19 leaks that are new in 2019 separately.
2. **"Is there a leak?" is a useless question here.** At least one leak is active in every 2019 row and about 98% of 2018 rows, so always answering "yes" would look accurate. Predict when a *new* leak starts, or where it is.
3. **`*_Leakages.csv` is the answer key.** Never use it as model input.
4. **The two years are not independent.** 56% of meter-reading rows are identical in 2018 and 2019 apart from the year.
5. **Units are not in the CSV headers.** The network file uses cubic metres per hour. The `Demands` values (up to 37,796) are far too large for that and are probably litres per hour. Confirm at the source.
6. **It is not ASTU's network.** Using this approach on campus would need real sensors and a map of the campus pipes.

---

## 5. Other downloads found

**Solar panel faults** (`archive (2).zip`, not extracted). Image classification by folder, no boxes.

| Split | Bird-drop | Clean | Dusty | Electrical-damage | Physical-damage | Snow-covered |
|---|---|---|---|---|---|---|
| train | 177 | 169 | 162 | 135 | 132 | 154 |
| val | 104 | 102 | 97 | 77 | 78 | 92 |
| test | 17 | 18 | 16 | 13 | 15 | 16 |

"Electrical damage" here means solar panels, not sockets or wiring. There are 509 groups of identical files, 483 of them spanning splits, so its scores would be unreliable.

**Pipe leakage** (two CSVs, the same data with and without units in the column names). Pressure, flow, temperature, vibration etc., with `Leakage_Flag`: 4,677 no leak, 323 leak. The coordinates sampled are near Dubai. It suits a sensor-based model, which is not a current module, and cannot train photo leak detection.

---

## What is still missing

| Need | Why current data is not enough | What to get |
|---|---|---|
| Water leaks (photos) | Only sensor readings (L-TOWN, pipe leakage) | Photos of leaking pipes, taps, stains, with boxes |
| Electrical damage | Only solar panels | Photos of broken sockets, switches, lamps, exposed wires, with boxes |
| Broken windows | Nothing | Photos with boxes |
| ASTU damage photos | All images are from elsewhere | Colour phone photos from campus, kept as the final test set |
| Ticket text | 311 has no descriptions | Real or team-written complaints: 50–100 per category to start, plus duplicate pairs in different words |
| Serial-number OCR | LIFA has no transcriptions | 100–200 laptop serial-label photos with the correct text typed out |
| RAG assistant | Nothing | Official ASTU handbooks, policies, calendars, plus about 50 questions with known answers |
| Stolen-device claims | Nothing | Made-up claims (genuine, incomplete, suspicious) matched to a fake device registry |

**Privacy:** serial numbers, student IDs and theft reports are personal data. Get permission, use invented records for development, and never commit real ones to Git.
