#!/usr/bin/env python3
"""Tune TransferPolicy's DEFAULT_CONFIG with Optuna (CMA-ES or TPE).

    Objective (lower is better), on the TUNE set only, at 8640 steps:

        J = mean_i score_i + LAMBDA * std_i score_i

    where score_i = |mean reward per step| on tune scenario i (the leaderboard
    quantity). The std term buys stability across buildings and climates
    rather than a good average carried by a few easy scenarios.

The VALIDATION set is never used to choose anything. Every --val-every
completed trials the current best config (chosen on the tune set) is run on
validation and logged to <study>_val_log.csv, so a widening tune/val gap shows
overfitting. Nothing reads that log back.

Parallel: each trial's scenarios run on all workers. Checkpointing:
  * trials live in an SQLite Optuna study (experiments/tuning/<study>.db);
    a trial interrupted mid-way is failed by the heartbeat and re-queued with
    the same parameters (RetryFailedTrialCallback);
  * every finished (config, scenario) run is appended to <study>_runs.csv and
    reused, so a resumed trial only runs what it had not finished.
Stop with Ctrl-C and re-run the same command to continue.

Pruning: a trial's scenarios run in --chunks stages (each a mix of stations,
same order for every trial); after each stage the running objective is
reported and a MedianPruner can stop a clearly worse trial early. All runs are
still full 8640-step episodes.

    .venv/Scripts/python experiments/tune.py --study v1_cma --trials 60
    .venv/Scripts/python experiments/tune.py --study v1_cma --trials 60   # resume
    # reduced: 8 buildings x 5 stations = 40 scenarios, 8 parameters
    .venv/Scripts/python experiments/tune.py --study v1_small --buildings 8 \
        --space reduced --trials 30
    # smoke test (short episodes, few scenarios; results go to a *_smoke study)
    .venv/Scripts/python experiments/tune.py --study t --smoke --trials 3 --workers 2

Output: experiments/tuning/<study>_best.json (DEFAULT_CONFIG with the best
parameters applied). Adopting it is a manual step: copy it into DEFAULT_CONFIG.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from run_parallel import SCENARIO_SETS, discover, run_one  # noqa: E402

from smart_buildings.baselines.transfer_policy import DEFAULT_CONFIG  # noqa: E402

OUT_DIR = REPO_ROOT / "experiments" / "tuning"
STATIONS = ["fairbanks", "denver", "atlanta", "phoenix", "singapore"]

# name: (low, high, log). Everything else in DEFAULT_CONFIG stays fixed.
SPACE: dict[str, tuple[float, float, bool]] = {
    "KP_HEAT": (0.02, 0.4, True),
    "KI_HEAT": (0.01, 0.3, True),
    "KP_COOL": (0.01, 0.3, True),
    "KI_COOL": (0.005, 0.2, True),
    "VALVE_SPAN": (0.2, 0.8, False),
    "HEAT_DAMPER_MAX": (0.1, 1.0, False),
    "COOL_DAMPER_SPAN": (0.3, 1.0, False),
    "COOL_SAT_START": (0.0, 0.8, False),
    "BAND_AIM": (0.05, 0.5, False),
    "ECO_MARGIN_K": (-2.0, 1.0, False),
    "SAT_COOL_WARM": (291.0, 299.0, False),
    "SAT_COOL_COLD": (285.0, 290.0, False),
    "SP_TRIM": (20.0, 200.0, False),
    "SP_RESPOND": (50.0, 400.0, False),
    "HW_T_MIN": (310.0, 330.0, False),
    "HW_T_MAX": (330.0, 350.0, False),
    "HW_GAIN": (0.5, 3.0, False),
    "HW_OFFSET": (-0.2, 0.5, False),
    "R_HEAT0": (0.5, 6.0, True),
    "R_COOL0": (0.5, 6.0, True),
    "LEAD_MARGIN_H": (0.0, 2.0, False),
    "LEAD_MAX_H": (2.0, 12.0, False),
}

# Reduced search: the parameters most tied to where v1 still loses score
# (energy and carbon, mostly in setback / pre-conditioning and the hot-water
# loop), plus the two integral gains that decide loop stability. Override with
# --params. Refined from the v1 train traces; see NOTES.md.
REDUCED = ["ECO_MARGIN_K", "LEAD_MARGIN_H", "R_HEAT0", "HW_GAIN", "HW_OFFSET",
           "BAND_AIM", "KI_HEAT", "KI_COOL"]

RUN_FIELDS = ["config_hash", "set", "building", "weather", "steps", "score",
              "comfort_loss", "energy_loss", "carbon_loss", "wall_seconds", "error"]


def config_hash(cfg: dict) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def interleave_by_station(dirs: list[Path], seed: int = 0) -> list[Path]:
    """Fixed order in which every prefix mixes stations evenly."""
    rng = random.Random(seed)
    by = {s: [] for s in STATIONS}
    for d in dirs:
        by.setdefault(d.name.rsplit("_", 1)[0], []).append(d)
    for v in by.values():
        rng.shuffle(v)
    out = []
    while any(by.values()):
        for s in list(by):
            if by[s]:
                out.append(by[s].pop())
    return out


class Runner:
    """Runs (config, scenario) jobs on a pool, with a CSV cache of finished runs."""

    def __init__(self, study: str, workers: int, steps: int):
        self.steps = steps
        self.cache_path = OUT_DIR / f"{study}_runs.csv"
        self.cache: dict[tuple, dict] = {}
        if self.cache_path.exists():
            with open(self.cache_path, newline="") as f:
                for r in csv.DictReader(f):
                    if not r["error"]:
                        self.cache[(r["config_hash"], r["set"], r["building"],
                                    r["weather"], r["steps"])] = r
        self.pool = mp.get_context("spawn").Pool(workers, maxtasksperchild=1)

    def run(self, cfg: dict, set_name: str, dirs: list[Path]) -> list[dict]:
        h = config_hash(cfg)
        key = lambda d: (h, set_name, d.parent.name, d.name, str(self.steps))  # noqa: E731
        todo = [d for d in dirs if key(d) not in self.cache]
        jobs = [dict(policy="transfer", set=set_name, config_dir=str(d), steps=self.steps,
                     config=cfg, results_dir="") for d in todo]
        new_file = not self.cache_path.exists()
        with open(self.cache_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=RUN_FIELDS, extrasaction="ignore")
            if new_file:
                w.writeheader()
            for row in self.pool.imap_unordered(run_one, jobs):
                row = dict(row, config_hash=h)
                w.writerow(row)
                f.flush()
                if row["error"]:
                    raise RuntimeError(f"{row['building']}/{row['weather']}: {row['error'][-400:]}")
                self.cache[(h, set_name, row["building"], row["weather"], str(self.steps))] = {
                    k: str(row[k]) for k in RUN_FIELDS}
        return [self.cache[key(d)] for d in dirs]

    def close(self):
        self.pool.terminate()


def summarize(rows: list[dict], lam: float) -> dict:
    s = np.array([float(r["score"]) for r in rows])
    out = {"mean": float(s.mean()), "std": float(s.std()), "n": len(s),
           "objective": float(s.mean() + lam * s.std())}
    for st in STATIONS:
        v = [float(r["score"]) for r in rows if r["weather"].rsplit("_", 1)[0] == st]
        if v:
            out[f"mean_{st}"] = float(np.mean(v))
    for comp in ("comfort_loss", "energy_loss", "carbon_loss"):
        out[comp] = float(np.mean([float(r[comp]) for r in rows]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", required=True)
    ap.add_argument("--sampler", choices=("cmaes", "tpe"), default="cmaes")
    ap.add_argument("--trials", type=int, default=60, help="total completed+pruned trials to reach")
    ap.add_argument("--lambda-std", type=float, default=0.5, help="weight on the std across scenarios")
    ap.add_argument("--val-every", type=int, default=10,
                    help="every N completed trials, log the best config on validation (0 = never)")
    ap.add_argument("--chunks", type=int, default=4, help="pruning stages per trial")
    ap.add_argument("--no-prune", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true",
                    help="short episodes, few scenarios; separate *_smoke study")
    ap.add_argument("--max-scenarios", type=int, default=None, help="(smoke) cap tune scenarios")
    ap.add_argument("--buildings", type=int, default=None,
                    help="use only the first N tune buildings (by seed), all 5 stations each")
    ap.add_argument("--space", choices=("full", "reduced"), default="full")
    ap.add_argument("--params", default=None,
                    help="comma-separated SPACE keys to search (overrides --space)")
    a = ap.parse_args(argv)

    import optuna
    from optuna.storages import RDBStorage, RetryFailedTrialCallback

    if a.steps != 8640 and not a.smoke:
        ap.error("the tune objective is defined at 8640 steps; use --smoke for anything else")
    study_name = a.study + ("_smoke" if a.smoke else "")
    if a.smoke:
        a.steps = a.steps if a.steps != 8640 else 288
        a.max_scenarios = a.max_scenarios or 4
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    os.chdir(REPO_ROOT)

    all_tune = discover(SCENARIO_SETS["tune"])
    if a.buildings:
        keep = sorted({d.parent.name for d in all_tune})[: a.buildings]
        all_tune = [d for d in all_tune if d.parent.name in keep]
    tune_dirs = interleave_by_station(all_tune, seed=a.seed)
    val_dirs = interleave_by_station(discover(SCENARIO_SETS["val"]), seed=a.seed)
    if not tune_dirs:
        print("no tune scenarios; run experiments/make_validation_set.py --name tune ...")
        return 1
    # The two sets must not share a building or a (building, strip) pair.
    tb = {d.parent.name for d in tune_dirs}
    vb = {d.parent.name for d in val_dirs}
    if tb & vb:
        raise SystemExit(f"tune and validation share buildings: {sorted(tb & vb)}")
    if a.max_scenarios:
        tune_dirs = tune_dirs[: a.max_scenarios]
        val_dirs = val_dirs[: max(2, a.max_scenarios // 2)]
    chunks = np.array_split(np.arange(len(tune_dirs)), max(1, min(a.chunks, len(tune_dirs))))

    keys = (a.params.split(",") if a.params else
            REDUCED if a.space == "reduced" else list(SPACE))
    bad = [k for k in keys if k not in SPACE]
    if bad:
        ap.error(f"unknown params {bad}; choose from {list(SPACE)}")
    space = {k: SPACE[k] for k in keys}

    storage = RDBStorage(
        url=f"sqlite:///{(OUT_DIR / (study_name + '.db')).as_posix()}",
        heartbeat_interval=60, grace_period=300,
        failed_trial_callback=RetryFailedTrialCallback(max_retry=2),
    )
    if a.sampler == "cmaes":
        sampler = optuna.samplers.CmaEsSampler(seed=a.seed, warn_independent_sampling=False,
                                               restart_strategy=None)
    else:
        sampler = optuna.samplers.TPESampler(seed=a.seed, multivariate=True)
    pruner = (optuna.pruners.NopPruner() if a.no_prune else
              optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0))
    study = optuna.create_study(study_name=study_name, storage=storage, sampler=sampler,
                                pruner=pruner, direction="minimize", load_if_exists=True)
    # A study is one search problem: refuse to resume it with another space or set.
    setup = {"space": sorted(space), "n_tune": len(tune_dirs), "lambda_std": a.lambda_std,
             "steps": a.steps}
    prev = study.user_attrs.get("setup")
    if prev is None and study.trials:
        # A study from before "setup" was recorded: compare what it searched.
        old = sorted({k for t in study.trials for k in t.params})
        if old and old != setup["space"]:
            raise SystemExit(f"study {study_name} searched {old}; use a new --study name")
    if prev and prev != setup:
        raise SystemExit(f"study {study_name} was created with {prev}, not {setup}; "
                         "use a new --study name")
    study.set_user_attr("setup", setup)
    study.set_user_attr("lambda_std", a.lambda_std)
    study.set_user_attr("steps", a.steps)
    study.set_user_attr("n_tune", len(tune_dirs))

    # Trial 0 is the current default, so every gain is measured against it.
    if not study.trials:
        study.enqueue_trial({k: float(np.clip(DEFAULT_CONFIG[k], lo, hi))
                             for k, (lo, hi, _) in space.items()})

    runner = Runner(study_name, a.workers, a.steps)
    val_log = OUT_DIR / f"{study_name}_val_log.csv"

    def make_cfg(params: dict) -> dict:
        return {**DEFAULT_CONFIG, **params}

    def objective(trial: "optuna.Trial") -> float:
        params = {k: trial.suggest_float(k, lo, hi, log=lg) for k, (lo, hi, lg) in space.items()}
        cfg = make_cfg(params)
        trial.set_user_attr("config_hash", config_hash(cfg))
        rows: list[dict] = []
        t0 = time.time()
        for step, idx in enumerate(chunks):
            rows += runner.run(cfg, "tune", [tune_dirs[i] for i in idx])
            partial = summarize(rows, a.lambda_std)
            trial.report(partial["objective"], step)
            print(f"  trial {trial.number} stage {step + 1}/{len(chunks)}: "
                  f"J={partial['objective']:.5f} mean={partial['mean']:.5f} "
                  f"std={partial['std']:.5f} n={partial['n']} ({time.time() - t0:.0f}s)", flush=True)
            if step < len(chunks) - 1 and trial.should_prune():
                raise optuna.TrialPruned()
        res = summarize(rows, a.lambda_std)
        for k, v in res.items():
            trial.set_user_attr(k, v)
        return res["objective"]

    def after_trial(study: "optuna.Study", trial: "optuna.trial.FrozenTrial") -> None:
        done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if not done:
            return
        best = study.best_trial
        best_cfg = make_cfg(best.params)
        with open(OUT_DIR / f"{study_name}_best.json", "w") as f:
            json.dump({"trial": best.number, "tune": best.user_attrs, "config": best_cfg}, f, indent=2)
        print(f"trial {trial.number} {trial.state.name}"
              f"{'' if trial.value is None else f' J={trial.value:.5f}'}; "
              f"best #{best.number} J={best.value:.5f}", flush=True)
        if a.val_every and trial.state == optuna.trial.TrialState.COMPLETE \
                and len(done) % a.val_every == 0:
            # Diagnostic only: the best config is chosen on the tune set above;
            # validation is measured and logged, never fed back.
            vrows = runner.run(best_cfg, "val", val_dirs)
            v = summarize(vrows, a.lambda_std)
            row = {"n_complete": len(done), "best_trial": best.number,
                   "tune_objective": best.value, "tune_mean": best.user_attrs.get("mean"),
                   "tune_std": best.user_attrs.get("std"),
                   **{f"val_{k}": val for k, val in v.items()},
                   "config_hash": config_hash(best_cfg), "time": time.strftime("%Y-%m-%d %H:%M")}
            new = not val_log.exists()
            with open(val_log, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                if new:
                    w.writeheader()
                w.writerow(row)
            print(f"  [val check] best #{best.number}: tune mean {row['tune_mean']:.5f} "
                  f"| val mean {v['mean']:.5f} std {v['std']:.5f} "
                  f"(gap {v['mean'] - row['tune_mean']:+.5f})", flush=True)

    counted = lambda: sum(t.state in (optuna.trial.TrialState.COMPLETE,  # noqa: E731
                                      optuna.trial.TrialState.PRUNED) for t in study.trials)
    print(f"study {study_name}: {counted()} trial(s) done, target {a.trials}; "
          f"{len(tune_dirs)} tune / {len(val_dirs)} val scenarios, {len(space)} params, "
          f"{a.steps} steps, "
          f"{a.workers} workers, sampler {a.sampler}", flush=True)
    try:
        while counted() < a.trials:
            study.optimize(objective, n_trials=1, callbacks=[after_trial], catch=())
    except KeyboardInterrupt:
        print("interrupted; re-run the same command to resume")
    finally:
        runner.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
