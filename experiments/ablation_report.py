#!/usr/bin/env python3
"""Paired comparison of policies against a reference on the same scenarios.

    .venv/Scripts/python experiments/ablation_report.py \
        experiments/results/ablation_v2_tune8.csv --ref transfer_v1

For each policy, over the scenarios it shares with the reference (full
8640-step runs only): mean score (the leaderboard quantity, lower is better),
its comfort / energy / carbon split, the worst scenario, the number of
scenarios where it beats the reference, the median score ratio, and the mean
score per station. Policies are sorted by mean score.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

STATIONS = ["fairbanks", "denver", "atlanta", "phoenix", "singapore"]


def short(name: str) -> str:
    return name.rsplit(":", 1)[-1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", type=Path)
    ap.add_argument("--ref", default="transfer_v1")
    ap.add_argument("--steps", type=int, default=8640)
    a = ap.parse_args()

    df = pd.concat([pd.read_csv(p) for p in a.csv], ignore_index=True)
    df = df[(df["steps"] == a.steps) & (df["error"].isna() | (df["error"].astype(str) == ""))]
    df["key"] = df["building"] + "/" + df["weather"]
    ref = df[df["policy"] == a.ref].set_index("key")
    if ref.empty:
        raise SystemExit(f"no {a.steps}-step rows for reference {a.ref!r}")

    rows = []
    for pol, g in df.groupby("policy"):
        g = g.set_index("key")
        keys = g.index.intersection(ref.index)
        if keys.empty:
            continue
        g, r = g.loc[keys], ref.loc[keys]
        worst = g["score"].idxmax()
        row = {
            "policy": short(pol), "n": len(keys),
            "score": g["score"].mean(), "comfort": g["comfort_loss"].mean(),
            "energy": g["energy_loss"].mean(), "carbon": g["carbon_loss"].mean(),
            "vs_ref": g["score"].mean() / r["score"].mean() - 1.0,
            "wins": int((g["score"] < r["score"] - 1e-12).sum()),
            "med_ratio": float((g["score"] / r["score"]).median()),
            "worst": g.loc[worst, "score"], "worst_at": worst,
        }
        for st in STATIONS:
            m = g["station"] == st
            row[st[:4]] = g.loc[m, "score"].mean() if m.any() else float("nan")
        rows.append(row)

    out = pd.DataFrame(rows).sort_values("score")
    n_ref = len(ref)
    print(f"reference {a.ref}: {n_ref} scenarios; vs_ref = change in mean score (negative is better)\n")
    fmt = {"score": "{:.5f}".format, "comfort": "{:.5f}".format, "energy": "{:.5f}".format,
           "carbon": "{:.5f}".format, "vs_ref": "{:+.1%}".format, "med_ratio": "{:.3f}".format,
           "worst": "{:.4f}".format, **{st[:4]: "{:.4f}".format for st in STATIONS}}
    print(out.to_string(index=False, formatters=fmt))
    incomplete = out[out["n"] < n_ref]
    if not incomplete.empty:
        print(f"\nINCOMPLETE (fewer than {n_ref} paired scenarios): "
              + ", ".join(f"{p} ({n})" for p, n in zip(incomplete["policy"], incomplete["n"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
