#!/usr/bin/env python3
"""Run policies on many scenarios in parallel and write one CSV row per run.

Each (policy, scenario) pair runs in its own process, exactly the way
``smart_buildings/evaluate.py`` runs it (same env loading, same metadata, same
SimulationTracker stepping, so the trajectories and returns match), but without
charts or per-step time series, and on every CPU at once.

Per row the CSV holds the leaderboard quantity for that scenario
(``score = |total_reward| / steps``), split into its three parts

    score = comfort_loss + energy_loss + carbon_loss

(each already weighted, so they add up), the zone that cost the most comfort,
and wall-clock time. A ``summary.json`` per run is also written under
``--results-dir`` in the layout ``score_leaderboard.py`` reads.

Run from the repo root (scenario configs use repo-relative paths):

    .venv/Scripts/python experiments/run_parallel.py --policies pid_water \
        --set train --out experiments/results/train_baselines.csv

    .venv/Scripts/python experiments/run_parallel.py --policies transfer \
        --scenarios building_train_1/fairbanks_1 building_train_2/* --steps 288

Rows already present in --out (same policy, scenario and steps, no error) are
skipped, so an interrupted sweep can be resumed by re-running the command.
"""
from __future__ import annotations

import os

# One thread per worker: we parallelise across processes, so letting each one
# spin up a full BLAS / numba pool would oversubscribe the CPUs. Must be set
# before numpy is imported, here and in every spawned child.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")

import argparse
import csv
import fnmatch
import importlib
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCENARIO_SETS = {
    "train": REPO_ROOT / "smart_buildings" / "training_scenarios",
    "val": REPO_ROOT / "experiments" / "validation" / "scenarios",
    "tune": REPO_ROOT / "experiments" / "tune" / "scenarios",
    "robust": REPO_ROOT / "experiments" / "robust" / "scenarios",
}

FIELDS = [
    "policy", "set", "building", "weather", "station", "steps",
    "total_reward", "mean_reward", "score",
    "comfort_loss", "energy_loss", "carbon_loss",
    "worst_zone", "worst_zone_loss", "worst_zone_max_dev_k",
    "worst_zone_occupied_hours_out", "n_ahus", "n_zones", "avg_occupancy",
    "wall_seconds", "sec_per_step", "error",
]
# Written only for jobs built by this version of main() (job["extended"]), so
# a run started by an older main() keeps the columns its CSV header has.
EXTRA_FIELDS = [
    "occupancy_seed",   # "" = the scenario's own (gin default 17321)
    "cpu_seconds",      # process CPU time of the whole run (less contention-bound than wall)
    "init_seconds",     # policy __init__
    "policy_seconds",   # sum of get_action wall time
    "policy_ms_max",    # slowest single get_action
]
OCC_SEED_BINDING = "randomized_occupancy/RandomizedArrivalDepartureOccupancy.seed"


# --------------------------------------------------------------------------- #
# Scenario discovery
# --------------------------------------------------------------------------- #
def discover(scenarios_dir: Path) -> list[Path]:
    return sorted(p.parent for p in scenarios_dir.glob("*/*/config.gin"))


def select(all_dirs: list[Path], patterns: list[str] | None) -> list[Path]:
    if not patterns:
        return all_dirs
    out = []
    for d in all_dirs:
        key = f"{d.parent.name}/{d.name}"
        if any(fnmatch.fnmatch(key, p) or fnmatch.fnmatch(d.name, p)
               or fnmatch.fnmatch(d.parent.name, p) for p in patterns):
            out.append(d)
    return out


def resolve_policy(key: str):
    """A POLICY_MAP key, or 'package.module:ClassName'."""
    if ":" in key:
        mod, cls = key.split(":", 1)
        return getattr(importlib.import_module(mod), cls)
    from smart_buildings.evaluate import POLICY_MAP
    if key not in POLICY_MAP:
        raise KeyError(f"unknown policy {key!r}; options: {sorted(POLICY_MAP)}")
    return POLICY_MAP[key]


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #
def _zone_shortfall(dev: float, ref: float) -> float:
    if dev <= ref:
        return dev / ref
    return 1.0 + ((dev - ref) / ref) ** 2


def run_one(job: dict) -> dict:
    """Run one policy on one scenario. Never raises: errors go in the row."""
    os.chdir(REPO_ROOT)  # config.gin paths are repo-relative
    import json

    import numpy as np

    from smart_buildings import evaluate as ev

    cfg_dir = Path(job["config_dir"])
    extended = bool(job.get("extended"))
    row = {k: "" for k in FIELDS + (EXTRA_FIELDS if extended else [])}
    row.update(policy=job["policy"], set=job["set"], building=cfg_dir.parent.name,
               weather=cfg_dir.name, station=cfg_dir.name.rsplit("_", 1)[0])
    occ_seed = job.get("occupancy_seed")
    if extended:
        row["occupancy_seed"] = "" if occ_seed is None else int(occ_seed)
    t_start = time.time()
    c_start = time.process_time()
    try:
        policy_cls = resolve_policy(job["policy"])
        if occ_seed is None:
            env = ev.load_hybrid_environment(cfg_dir / "config.gin")
        else:
            # Same as ev.load_hybrid_environment, with the occupancy RNG reseeded.
            ev.gin.clear_config()
            with ev.gin.unlock_config():
                ev.gin.parse_config_file(str(cfg_dir / "config.gin"))
                ev.gin.bind_parameter(OCC_SEED_BINDING, int(occ_seed))
            env = ev.hybrid_action_environment.HybridActionEnvironment()
        tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
        # Same two settings evaluate.py applies before building the metadata.
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = ev.create_building_meta_data(env, cfg_dir)
        action_spec = env.action_spec()

        # Capture the RewardInfo the reward function sees, so per-zone comfort
        # loss can be attributed without asking the env for anything extra
        # (an extra query could consume occupancy random draws and change the
        # trajectory). The last call in each step is the one the tracker logs.
        rf = env.reward_function
        captured = {}
        orig_compute = rf.compute_reward

        def compute_and_capture(reward_info):
            captured["info"] = reward_info
            return orig_compute(reward_info)

        rf.compute_reward = compute_and_capture
        w_sum = rf._productivity_weight + rf._energy_cost_weight + rf._carbon_emission_weight
        w_prod = rf._productivity_weight / w_sum
        ref = rf._productivity_deviation_ref
        dt_h = env.building.simulator._time_step_sec / 3600.0

        t_init = time.perf_counter()
        if job.get("config") is not None:
            # Tuning: the policy takes its constants as a config dict.
            policy = policy_cls(meta, action_spec, config=job["config"])
        else:
            policy = ev.initialize_policy(policy_cls, meta, action_spec)
        init_s = time.perf_counter() - t_init
        pol_s, pol_max = 0.0, 0.0

        zone_loss: dict[str, float] = {}
        zone_maxdev: dict[str, float] = {}
        zone_hours_out: dict[str, float] = {}

        tracker.reset()
        obs = tracker.last_obs
        for _ in range(job["steps"]):
            t_pol = time.perf_counter()
            raw_action = ev.get_policy_action(policy, obs)
            dt_pol = time.perf_counter() - t_pol
            pol_s += dt_pol
            pol_max = max(pol_max, dt_pol)
            action = ev.validate_action(raw_action, action_spec)
            obs, _, terminated, truncated, _ = tracker.step(action)

            info = captured.get("info")
            if info is not None:
                zinfos = info.zone_reward_infos
                total_occ = sum(z.average_occupancy for z in zinfos.values())
                for zid, z in zinfos.items():
                    dev = max(0.0, z.zone_air_temperature - z.cooling_setpoint_temperature,
                              z.heating_setpoint_temperature - z.zone_air_temperature)
                    if z.average_occupancy > 0:
                        if dev > zone_maxdev.get(zid, 0.0):
                            zone_maxdev[zid] = dev
                        if dev > 0:
                            zone_hours_out[zid] = zone_hours_out.get(zid, 0.0) + dt_h
                    if total_occ > 0 and dev > 0:
                        zone_loss[zid] = zone_loss.get(zid, 0.0) + (
                            w_prod * z.average_occupancy * _zone_shortfall(dev, ref) / total_occ)
            if terminated or truncated:
                break

        rewards = np.asarray(tracker.rewards, dtype=float)
        n = len(rewards)
        rc = tracker.reward_components
        w_e = rf._energy_cost_weight / w_sum
        w_c = rf._carbon_emission_weight / w_sum
        comfort = 0.0 - w_prod * sum(r["normalized_productivity_regret"] for r in rc) / n
        energy = w_e * sum(r["normalized_energy_cost"] for r in rc) / n
        carbon = w_c * sum(r["normalized_carbon_emission"] for r in rc) / n

        worst = max(zone_loss, key=zone_loss.get) if zone_loss else ""
        wall = time.time() - t_start
        row.update(
            steps=n,
            total_reward=float(rewards.sum()),
            mean_reward=float(rewards.mean()),
            score=float(abs(rewards.sum()) / n),
            comfort_loss=comfort, energy_loss=energy, carbon_loss=carbon,
            worst_zone=worst,
            worst_zone_loss=(zone_loss[worst] / n) if worst else 0.0,
            worst_zone_max_dev_k=zone_maxdev.get(worst, 0.0) if worst else 0.0,
            worst_zone_occupied_hours_out=zone_hours_out.get(worst, 0.0) if worst else 0.0,
            n_ahus=len(meta["temp_indices"]),
            n_zones=len(meta["zone_action_indices"]),
            avg_occupancy=float(np.mean(tracker.occupancy)) if tracker.occupancy else 0.0,
            wall_seconds=wall,
            sec_per_step=wall / max(n, 1),
        )
        if extended:
            row.update(cpu_seconds=time.process_time() - c_start, init_seconds=init_s,
                       policy_seconds=pol_s, policy_ms_max=1000.0 * pol_max)

        # score_leaderboard.py-compatible summary.json
        if job.get("results_dir"):
            tag = job["policy"] + ("" if occ_seed is None else f"_occ{int(occ_seed)}")
            out = Path(job["results_dir"]) / row["building"] / row["weather"] / tag
            out.mkdir(parents=True, exist_ok=True)
            with open(out / "summary.json", "w") as f:
                json.dump({k: row[k] for k in FIELDS if k != "error"}
                          | {"total_steps": n}, f, indent=2)
    except Exception:  # noqa: BLE001 - reported in the row
        row["error"] = traceback.format_exc(limit=3).strip().replace("\n", " | ")
        row["wall_seconds"] = time.time() - t_start
    return row


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def load_done(out_csv: Path) -> set[tuple]:
    if not out_csv.exists():
        return set()
    with open(out_csv, newline="") as f:
        return {(r["policy"], r["building"], r["weather"], str(r["steps"]),
                 r.get("occupancy_seed") or "")
                for r in csv.DictReader(f) if not r.get("error")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policies", nargs="+", required=True,
                    help="POLICY_MAP keys or 'module:Class'")
    ap.add_argument("--set", choices=sorted(SCENARIO_SETS), default="train",
                    help="which scenario tree to use (default: train)")
    ap.add_argument("--scenarios-dir", type=Path, default=None,
                    help="override the tree chosen by --set")
    ap.add_argument("--scenarios", nargs="*", default=None,
                    help="'building/weather' globs, or a building or weather glob "
                         "(default: every scenario in the set)")
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", type=Path, required=True, help="CSV to append to")
    ap.add_argument("--results-dir", type=Path, default=None,
                    help="also write <dir>/<building>/<weather>/<policy>/summary.json")
    ap.add_argument("--no-resume", action="store_true",
                    help="re-run pairs already in --out")
    ap.add_argument("--occupancy-seeds", nargs="+", type=int, default=None,
                    help="run each scenario once per occupancy RNG seed (the scenarios' "
                         "own is 17321); default: the scenario's own seed only")
    a = ap.parse_args(argv)

    for p in a.policies:
        resolve_policy(p)  # fail fast on a typo

    sdir = (a.scenarios_dir or SCENARIO_SETS[a.set]).resolve()
    dirs = select(discover(sdir), a.scenarios)
    if not dirs:
        print(f"no scenarios matched under {sdir}")
        return 1

    done = set() if a.no_resume else load_done(a.out)
    jobs = []
    seeds = a.occupancy_seeds or [None]
    for d in dirs:
        for p in a.policies:
            for sd in seeds:
                if (p, d.parent.name, d.name, str(a.steps), "" if sd is None else str(sd)) in done:
                    continue
                jobs.append(dict(policy=p, set=a.set, config_dir=str(d), steps=a.steps,
                                 occupancy_seed=sd, extended=True,
                                 results_dir=str(a.results_dir.resolve()) if a.results_dir else ""))
    skipped = len(dirs) * len(a.policies) * len(seeds) - len(jobs)
    workers = max(1, min(a.workers, len(jobs)))
    print(f"{len(jobs)} run(s) ({skipped} already in {a.out}), "
          f"{len(dirs)} scenario(s) x {len(a.policies)} policy(ies), "
          f"{a.steps} steps, {workers} worker(s)", flush=True)
    if not jobs:
        return 0

    # Big buildings first, so the slowest runs do not start last.
    jobs.sort(key=lambda j: -(Path(j["config_dir"]) / "zone_map.npy").stat().st_size
              if (Path(j["config_dir"]) / "zone_map.npy").exists() else 0)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not a.out.exists() or a.out.stat().st_size == 0
    t0 = time.time()
    n_err = 0
    ctx = mp.get_context("spawn")
    with open(a.out, "a", newline="") as f, ctx.Pool(workers, maxtasksperchild=1) as pool:
        if new_file:
            header = FIELDS + EXTRA_FIELDS
        else:  # keep an existing file's columns (older files lack EXTRA_FIELDS)
            with open(a.out, newline="") as fr:
                header = next(csv.reader(fr), None) or FIELDS + EXTRA_FIELDS
        w = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        if new_file:
            w.writeheader()
        for i, row in enumerate(pool.imap_unordered(run_one, jobs), 1):
            w.writerow(row)
            f.flush()
            if row["error"]:
                n_err += 1
                msg = f"ERROR {row['error'][-300:]}"
            else:
                msg = (f"score {row['score']:.4f} (comfort {row['comfort_loss']:.4f} "
                       f"energy {row['energy_loss']:.4f} carbon {row['carbon_loss']:.4f}) "
                       f"{row['wall_seconds']:.0f}s")
            print(f"[{i}/{len(jobs)} {time.time() - t0:7.0f}s] {row['policy']:<14} "
                  f"{row['building']}/{row['weather']:<13}"
                  f"{'' if row.get('occupancy_seed') in ('', None) else ' occ' + str(row['occupancy_seed'])}"
                  f" {msg}", flush=True)

    print(f"done in {time.time() - t0:.0f}s, {n_err} error(s); rows in {a.out}")
    return 1 if n_err else 0


if __name__ == "__main__":
    raise SystemExit(main())
