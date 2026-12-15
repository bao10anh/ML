#!/usr/bin/env python3
"""Summarise run_parallel.py CSVs: score by policy x weather station.

    .venv/Scripts/python experiments/summarize.py experiments/baselines/train_baselines_8640.csv
    .venv/Scripts/python experiments/summarize.py experiments/results/*.csv --steps 8640

Score is the leaderboard quantity |mean per-step reward|, LOWER IS BETTER.
The 'all' column is the flat equal-weight mean over scenarios (the metric);
per-station columns are diagnostics. Tables are printed separately per set
(train / val) -- never pool them. With --compare-shipped, train scores are
also shown against the shipped baseline_returns.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
STATIONS = ["fairbanks", "denver", "atlanta", "phoenix", "singapore"]


def load(paths: list[Path], steps: int | None) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    err = df["error"].notna() & (df["error"].astype(str) != "")
    if err.any():
        print(f"WARNING: dropping {int(err.sum())} errored row(s)")
    df = df[~err].copy()
    if steps is not None:
        df = df[df["steps"] == steps]
    # Latest row wins if a pair was run twice.
    return df.drop_duplicates(["set", "policy", "building", "weather", "steps"], keep="last")


def table(df: pd.DataFrame, value: str, fmt: str = "{:.5f}") -> str:
    piv = df.pivot_table(index="policy", columns="station", values=value, aggfunc="mean")
    piv = piv.reindex(columns=[s for s in STATIONS if s in piv.columns]
                      + [c for c in piv.columns if c not in STATIONS])
    piv["all"] = df.groupby("policy")[value].mean()
    piv["n"] = df.groupby("policy").size()
    piv = piv.sort_values("all")
    return piv.to_string(float_format=lambda v: fmt.format(v))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", type=Path)
    ap.add_argument("--steps", type=int, default=None,
                    help="keep only runs of this length (scores at different "
                         "lengths are not comparable)")
    ap.add_argument("--compare-shipped", action="store_true",
                    help="compare train scores with the shipped baseline_returns.json")
    a = ap.parse_args(argv)

    df = load(a.csv, a.steps)
    if df.empty:
        print("no rows")
        return 1
    if df["steps"].nunique() > 1:
        print(f"WARNING: mixed episode lengths {sorted(int(x) for x in df['steps'].unique())}; "
              "pass --steps to pick one")

    for set_name, d in df.groupby("set"):
        print(f"\n===== set: {set_name}  ({d['building'].nunique()} buildings, "
              f"{d['weather'].nunique()} strips, steps={sorted(int(x) for x in d['steps'].unique())}) =====")
        print("\nscore = |mean reward per step|, lower is better ('all' = the metric)")
        print(table(d, "score"))
        print("\nbreakdown (mean over scenarios; comfort + energy + carbon = score):")
        comp = d.groupby("policy")[["score", "comfort_loss", "energy_loss", "carbon_loss"]].mean()
        print(comp.sort_values("score").to_string(float_format=lambda v: f"{v:.5f}"))

        print("\nworst scenario per policy and its worst zone:")
        for pol, g in d.groupby("policy"):
            r = g.loc[g["score"].idxmax()]
            print(f"  {pol:<15} {r['building']}/{r['weather']:<13} score {r['score']:.5f}  "
                  f"worst zone {r['worst_zone'] if isinstance(r['worst_zone'], str) else '-'} (loss {r['worst_zone_loss']:.5f}, "
                  f"max dev {r['worst_zone_max_dev_k']:.1f} K, "
                  f"{r['worst_zone_occupied_hours_out']:.0f} occupied h out of band)")

        print("\nruntime per scenario (wall seconds, parallel workers):")
        rt = d.groupby("policy")["wall_seconds"].agg(["mean", "min", "max", "sum"])
        rt["sec_per_step"] = d.groupby("policy")["sec_per_step"].mean()
        print(rt.to_string(float_format=lambda v: f"{v:.3f}" if v < 1 else f"{v:.0f}"))
        print(f"  overall mean per scenario: {d['wall_seconds'].mean():.0f} s "
              f"({d['wall_seconds'].mean() / 60:.1f} min)")

        if a.compare_shipped and set_name == "train":
            shipped = json.load(open(REPO_ROOT / "baseline_returns.json"))
            rows = []
            for _, r in d.iterrows():
                old = shipped.get(f"{r['building']}/{r['weather']}", {}).get(r["policy"])
                if old is not None and r["steps"] == 8640:
                    rows.append((r["policy"], abs(old) / 8640, r["score"]))
            if rows:
                c = pd.DataFrame(rows, columns=["policy", "shipped", "rerun"])
                c = c.groupby("policy").agg(shipped=("shipped", "mean"),
                                            rerun=("rerun", "mean"), n=("rerun", "size"))
                c["delta"] = c["rerun"] - c["shipped"]
                print("\nrerun vs shipped baseline_returns.json (same metric):")
                print(c.to_string(float_format=lambda v: f"{v:.5f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
