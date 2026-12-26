"""Smoke test: can we read L-TOWN correctly? Reads two CSVs, writes nothing, no training.

Run from the project root:  .venv\\Scripts\\python scripts\\inspect_ltown_smoke.py
"""
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "data/extracted/ltown_water_network"
ROWS = 365 * 24 * 12                   # one reading every 5 minutes for a year


def load(year):
    df = pd.read_csv(SRC / f"{year}_Leakages.csv", sep=";", decimal=",",
                     parse_dates=["Timestamp"]).set_index("Timestamp")
    assert len(df) == ROWS, f"{year}: expected {ROWS} rows, got {len(df)}"
    assert all(pd.api.types.is_numeric_dtype(t) for t in df.dtypes), f"{year}: text in number columns"
    assert not df.isna().any().any(), f"{year}: missing values"
    assert (df.index.to_series().diff().dropna() == pd.Timedelta(minutes=5)).all(), f"{year}: time gaps"
    return df


def main():
    frames = {year: load(year) for year in (2018, 2019)}
    for year, df in frames.items():
        active = df > 0
        carried = [p for p in df if active[p].iloc[0]]   # already leaking on 1 January
        new = active.idxmax()[[p for p in df if p not in carried]].sort_values()
        print(f"{year}_Leakages.csv: shape {df.shape} + Timestamp index, "
              f"{df.index[0]} to {df.index[-1]}")
        print(f"  leaking pipes: {df.shape[1]} | new this year: {len(new)} | "
              f"carried over: {len(carried)} {carried or ''}")
        print("  first new leaks:", ", ".join(f"{p} ({t:%d %b})" for p, t in new.head(3).items()))
        print(f"  rows with at least one leak: {active.any(axis=1).mean():.1%}")
    print("OK: separators, decimals and dates were read correctly.")


if __name__ == "__main__":
    main()
