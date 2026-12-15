#!/usr/bin/env python3
"""Summarise the robustness checks (see experiments/README.md).

    .venv/Scripts/python experiments/robustness_report.py \
        --robust experiments/results/robust_transfer.csv \
        --seeds experiments/results/occ_seed.csv

1. ROBUST set: score per scenario with size tier, AHU/zone counts and station;
   the worst scenarios and what drives them; means per tier and per station.
2. Occupancy seed: for each scenario and policy, the score under each
   occupancy RNG seed (the scenario's own run counts as seed 17321) and its
   relative spread. A policy that depended on the seed would spread much more
   than a baseline does under the same seeds.
3. Runtime: per-scenario wall / CPU / policy time, and the total for the 30
   scenarios run one after another, against the 9 h limit.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
LIMIT_H = 9.0
DEFAULT_OCC_SEED = 17321


def load(path: Path, steps: int) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[(df["steps"] == steps) & df["error"].isna()].copy()
    if "occupancy_seed" not in df:
        df["occupancy_seed"] = pd.NA
    df["occupancy_seed"] = pd.to_numeric(df["occupancy_seed"], errors="coerce").fillna(
        DEFAULT_OCC_SEED).astype(int)
    return df


def robust_section(df: pd.DataFrame, manifest: Path) -> None:
    tiers = {}
    if manifest.exists():
        for s in yaml.safe_load(open(manifest))["scenarios"]:
            tiers[(s["building"], s["weather"])] = s.get("tier", "")
    df = df.copy()
    df["tier"] = [tiers.get((b, w), "") for b, w in zip(df["building"], df["weather"])]
    df = df[df["occupancy_seed"] == DEFAULT_OCC_SEED]
    for pol, d in df.groupby("policy"):
        print(f"\n=== ROBUST set: {pol} ({len(d)} scenarios, 8640 steps) ===")
        print(f"score (metric) = {d['score'].mean():.4f}   median {d['score'].median():.4f}   "
              f"max {d['score'].max():.4f}   std {d['score'].std():.4f}")
        cols = ["building", "weather", "tier", "n_ahus", "n_zones", "score", "comfort_loss",
                "energy_loss", "carbon_loss", "worst_zone", "worst_zone_max_dev_k",
                "worst_zone_occupied_hours_out"]
        print("\nworst 6 scenarios:")
        print(d.sort_values("score", ascending=False)[cols].head(6)
              .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print("\nby size tier:")
        print(d.groupby("tier").agg(n=("score", "size"), score=("score", "mean"),
                                    worst=("score", "max"), ahus=("n_ahus", "mean"),
                                    zones=("n_zones", "mean"))
              .to_string(float_format=lambda x: f"{x:.4f}"))
        print("\nby station:")
        print(d.groupby("station").agg(n=("score", "size"), score=("score", "mean"),
                                       worst=("score", "max"), comfort=("comfort_loss", "mean"),
                                       energy=("energy_loss", "mean"),
                                       carbon=("carbon_loss", "mean"))
              .to_string(float_format=lambda x: f"{x:.4f}"))
        big = d[d["worst_zone_max_dev_k"] > 5.0]
        print(f"\nscenarios with an occupied zone > 5 K outside its band: {len(big)}"
              + ("" if big.empty else ": " + ", ".join(
                  f"{b}/{w} ({k:.1f} K)" for b, w, k in
                  zip(big["building"], big["weather"], big["worst_zone_max_dev_k"]))))
        runtime_section(d)


def runtime_section(d: pd.DataFrame) -> None:
    if "cpu_seconds" not in d or d["cpu_seconds"].isna().all():
        print("\n(no CPU/policy timing columns in this CSV)")
        return
    n = len(d)
    wall, cpu = d["wall_seconds"].sum(), d["cpu_seconds"].sum()
    pol, init = d["policy_seconds"].sum(), d["init_seconds"].sum()
    print(f"\nruntime over {n} scenarios, back to back:")
    print(f"  wall (measured while sharing the CPU): {wall / 3600:.2f} h")
    print(f"  CPU time of the run processes:        {cpu / 3600:.2f} h "
          f"(slowest scenario {d['cpu_seconds'].max() / 60:.1f} min)")
    print(f"  policy get_action total:              {pol / 60:.1f} min "
          f"({100 * pol / cpu:.2f}% of CPU), {1000 * pol / d["steps"].sum():.2f} ms/step mean, "
          f"slowest step {d['policy_ms_max'].max():.1f} ms")
    print(f"  policy __init__ total:                {init:.2f} s")
    scale = 30 / n
    print(f"  scaled to 30 scenarios: CPU {cpu * scale / 3600:.2f} h, wall {wall * scale / 3600:.2f} h"
          f" vs limit {LIMIT_H:.0f} h")


def seed_section(seeds: pd.DataFrame, robust: pd.DataFrame | None) -> None:
    df = seeds
    if robust is not None:
        # The robust run of the same scenario is the default-seed sample.
        keys = set(zip(seeds["building"], seeds["weather"]))
        extra = robust[[(b, w) in keys for b, w in zip(robust["building"], robust["weather"])]]
        df = pd.concat([seeds, extra], ignore_index=True)
    df = df.drop_duplicates(["policy", "building", "weather", "occupancy_seed"], keep="first")
    print("\n=== Occupancy seed sensitivity (8640 steps) ===")
    piv = df.pivot_table(index=["building", "weather"], columns=["policy", "occupancy_seed"],
                         values="score")
    print(piv.to_string(float_format=lambda x: f"{x:.4f}"))
    rows = []
    for (pol, b, w), g in df.groupby(["policy", "building", "weather"]):
        if len(g) < 2:
            continue
        s = g["score"]
        rows.append({"policy": pol, "scenario": f"{b}/{w}", "n_seeds": len(g),
                     "mean": s.mean(), "rel_range_%": 100 * (s.max() - s.min()) / s.mean(),
                     "rel_std_%": 100 * s.std(ddof=0) / s.mean()})
    if not rows:
        print("(need at least two seeds per scenario)")
        return
    r = pd.DataFrame(rows)
    print("\nrelative spread across seeds:")
    print(r.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nmean relative spread per policy:")
    print(r.groupby("policy")[["rel_range_%", "rel_std_%"]].mean()
          .to_string(float_format=lambda x: f"{x:.2f}"))
    # Per scenario: does the policy's ranking against the baseline change with the seed?
    if {"transfer", "pid_water"} <= set(df["policy"]):
        p = df.pivot_table(index=["building", "weather", "occupancy_seed"], columns="policy",
                           values="score").dropna()
        p["ratio"] = p["transfer"] / p["pid_water"]
        print("\ntransfer / pid_water per seed (a stable ratio = no seed dependence):")
        print(p["ratio"].unstack("occupancy_seed").to_string(float_format=lambda x: f"{x:.3f}"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robust", type=Path, default=None)
    ap.add_argument("--seeds", type=Path, default=None)
    ap.add_argument("--manifest", type=Path,
                    default=REPO_ROOT / "experiments" / "robust" / "robust_set.yaml")
    ap.add_argument("--steps", type=int, default=8640)
    a = ap.parse_args(argv)
    pd.set_option("display.width", 200)
    robust = load(a.robust, a.steps) if a.robust and a.robust.exists() else None
    if robust is not None:
        robust_section(robust, a.manifest)
    if a.seeds and a.seeds.exists():
        seed_section(load(a.seeds, a.steps), robust)
    return 0


if __name__ == "__main__":
    sys.exit(main())
