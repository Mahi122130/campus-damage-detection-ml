"""Build a small, laptop-friendly sample of Boston 311. No training.

Reads   data/extracted/boston_311/          (never modified)
Writes  data/processed/boston_311_sample/
    tickets_features.csv        what a model may see
    tickets_labels.csv          the answers (join on case_enquiry_id)
    duplicate_pairs.csv         pairs of cases, is_duplicate = 1 or 0
    duplicate_pair_tickets.csv  details of the cases used in those pairs
    duplicate_reference.csv     staff closure notes, for checking pairs by eye only

Kept away from features: everything written after intake (closure_reason,
closed_dt, case_status, ontime, closedphoto) and every column that gives away the
category (subject, reason, type, queue, department).

Run from the project root:  .venv\\Scripts\\python scripts\\sample_boston_311.py
"""
import math
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/extracted/boston_311"
OUT = ROOT / "data/processed/boston_311_sample"

SEED = 42
PER_LABEL = 1000
MAIN_YEAR = 2019                       # last full year
FILL_YEARS = range(2018, 2010, -1)     # used only for labels short of rows in 2019

FEATURES = ["case_enquiry_id", "open_dt", "case_title", "location", "latitude", "longitude"]
COLUMNS = FEATURES + ["reason", "type", "closure_reason"]

# "type" rules win over "reason" rules. Double spaces are in the original data.
TYPE_LABEL = {
    "Parks Lighting/Electrical Issues": "lighting",
    "Rodent Activity": "pests",
    "Bed Bugs": "pests",
    "Pest Infestation - Residential": "pests",
    "Mice Infestation - Residential": "pests",
    "Heat - Excessive  Insufficient": "hvac",
    "Electrical": "electrical",
    "No Utilities Residential - Electricity": "electrical",
    "Plumbing": "plumbing_water",
    "No Utilities Residential - Water": "plumbing_water",
    "Watermain Break": "plumbing_water",
}
REASON_LABEL = {
    "Sanitation": "waste",
    "Recycling": "waste",
    "Highway Maintenance": "roads_paths",
    "Trees": "grounds",
    "Park Maintenance & Safety": "grounds",
    "Street Lights": "lighting",
    "Graffiti": "graffiti",
}
LABELS = sorted({*TYPE_LABEL.values(), *REASON_LABEL.values()})


def load_year(year):
    df = pd.read_csv(SRC / f"311_service_requests_{year}.csv", usecols=COLUMNS,
                     dtype=str, keep_default_na=False)[COLUMNS]
    df = df.apply(lambda col: col.str.strip())
    # Cases without an address all share one default map point: blank it out.
    df.loc[df["location"] == "", ["latitude", "longitude"]] = ""
    df["label"] = df["type"].map(TYPE_LABEL).fillna(df["reason"].map(REASON_LABEL))
    return df


def sample_tickets(main):
    parts, counts = [], {}
    for label in LABELS:
        rows = main[main["label"] == label]
        parts.append(rows.sample(min(PER_LABEL, len(rows)), random_state=SEED).assign(year=MAIN_YEAR))
        counts[label] = len(parts[-1])
    for year in FILL_YEARS:
        short = [k for k in LABELS if counts[k] < PER_LABEL]
        if not short:
            break
        df = load_year(year)
        for label in short:
            rows = df[df["label"] == label]
            take = rows.sample(min(PER_LABEL - counts[label], len(rows)), random_state=SEED)
            parts.append(take.assign(year=year))
            counts[label] += len(take)
    return pd.concat(parts).sample(frac=1, random_state=SEED)   # shuffle


def metres(a, b):
    """Distance between two cases, or None if either has no address."""
    if not (a.latitude and b.latitude):
        return None
    la1, lo1, la2, lo2 = (math.radians(float(v)) for v in
                          (a.latitude, a.longitude, b.latitude, b.longitude))
    h = (math.sin((la2 - la1) / 2) ** 2
         + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2)
    return 12_742_000 * math.asin(math.sqrt(h))


def build_pairs(main):
    main = main.assign(opened=pd.to_datetime(main["open_dt"]))
    case = {r.case_enquiry_id: r for r in main.itertuples(index=False)}
    is_dup = main["closure_reason"].str.contains("duplicate", case=False)
    target = main["closure_reason"].str.extract(r"(1010\d{8})")[0]
    linked = main[is_dup & target.isin(list(case)) & main["label"].notna()
                  & (target != main["case_enquiry_id"])]

    rows, seen = [], set()

    def add(a, b, flag, how):
        dist = metres(a, b)
        rows.append(dict(id_a=a.case_enquiry_id, id_b=b.case_enquiry_id, is_duplicate=flag,
                         how=how, label=a.label, same_type=a.type == b.type,
                         metres_apart=None if dist is None else round(dist),
                         days_apart=round(abs((a.opened - b.opened).total_seconds()) / 86400, 1)))
        seen.add(frozenset((a.case_enquiry_id, b.case_enquiry_id)))

    for a_id, b_id in zip(linked["case_enquiry_id"], target[linked.index]):
        if frozenset((a_id, b_id)) not in seen:
            add(case[a_id], case[b_id], 1, "staff_link")
    positives = list(rows)

    # Non-duplicates: same issue type, but clearly another place or another time.
    # Cases that staff called a duplicate of anything are not used here.
    rng = random.Random(SEED)
    clean = main[~is_dup & main["label"].notna() & (main["location"] != "")]
    by_type = {t: list(g.itertuples(index=False)) for t, g in clean.groupby("type")}
    types = [case[p["id_a"]].type for p in positives]
    wanted = {"same_time_other_place": 500, "same_place_other_time": 500}
    for how, need in wanted.items():
        for _ in range(200_000):
            if not need:
                break
            pool = by_type.get(rng.choice(types), [])
            if len(pool) < 2:
                continue
            a = rng.choice(pool)
            if how == "same_place_other_time":     # search the pool for a neighbour
                near = [b for b in rng.sample(pool, min(400, len(pool)))
                        if abs((a.opened - b.opened).days) >= 60 and metres(a, b) <= 300]
                b = rng.choice(near) if near else None
            else:
                b = rng.choice(pool)
                if abs((a.opened - b.opened).total_seconds()) > 7 * 86400 or metres(a, b) < 300:
                    b = None
            if b and frozenset((a.case_enquiry_id, b.case_enquiry_id)) not in seen:
                add(a, b, 0, how)
                need -= 1
        if need:
            print(f"  warning: {need} '{how}' pairs could not be found")

    pairs = pd.DataFrame(rows)
    ids = {*pairs["id_a"], *pairs["id_b"]}
    tickets = main[main["case_enquiry_id"].isin(ids)][FEATURES + ["type"]]
    reference = pairs.loc[pairs["is_duplicate"] == 1, ["id_a", "id_b"]].assign(
        closure_reason=lambda d: [case[i].closure_reason for i in d["id_a"]])
    return pairs, tickets, reference


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    main_df = load_year(MAIN_YEAR)

    tickets = sample_tickets(main_df)
    labels = tickets[["case_enquiry_id", "label", "reason", "type", "year"]].assign(
        title_repeats_type=tickets["case_title"].str.lower() == tickets["type"].str.lower())
    pairs, pair_tickets, reference = build_pairs(main_df)

    tables = {"tickets_features": tickets[FEATURES], "tickets_labels": labels,
              "duplicate_pairs": pairs, "duplicate_pair_tickets": pair_tickets,
              "duplicate_reference": reference}
    for name, df in tables.items():
        df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8")
        print(f"{name + '.csv':<28}{len(df):>6} rows  {(OUT / f'{name}.csv').stat().st_size / 1e6:.1f} MB")

    print("\nTickets per label and year:")
    print(pd.crosstab(labels["label"], labels["year"], margins=True).to_string())
    print(f"\nTitle only repeats the type: {labels['title_repeats_type'].mean():.0%} of tickets")
    print("\nPairs:")
    print(pairs.groupby(["is_duplicate", "how"]).agg(
        pairs=("id_a", "size"), same_type=("same_type", "mean"),
        median_metres=("metres_apart", "median"), median_days=("days_apart", "median")).round(2).to_string())
    print("\nOutput:", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
