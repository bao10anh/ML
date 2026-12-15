#!/usr/bin/env python3
"""Build the held-out VALIDATION set used to measure transfer.

    *** NEVER TUNE ON THIS SET. ***
    It exists to estimate how a policy does on buildings and weather it has not
    seen. Use it to compare finished candidates, not to pick hyperparameters,
    thresholds or gains; once you tune on it, it stops measuring transfer.

What it builds (all under experiments/validation/):

  buildings/building_XXXX.yaml   12 new buildings from the official floor
                                 generator, seeds >= 1000, with the footprint
                                 range narrowed to the size of the six shipped
                                 training buildings (the generator's defaults
                                 are larger). Everything else -- floors, room
                                 size, shape, AHU floor, occupants, stratified
                                 materials -- is drawn exactly as
                                 run_floor_generator does it. Seeds whose plan
                                 has a sub-20 m2 zone are skipped, as there.
  scenarios/<building>/<strip>/  each building x one strip per station (5), so
                                 60 scenarios. Only strips NOT used by
                                 training_set.yaml are used, so the weather is
                                 also unseen; the two spare strips per station
                                 alternate across buildings.
  validation_set.yaml            the manifest.

The same script builds the TUNE set (what experiments/tune.py optimises
on): new buildings from a disjoint seed range, paired with the strips the
TRAINING set uses, so the validation weather stays unseen by tuning too.
Seeds already used by another set under experiments/ are refused.

Run from the repo root:

    .venv/Scripts/python experiments/make_validation_set.py
    .venv/Scripts/python experiments/make_validation_set.py --name tune \
        --start-seed 2000 --count 20 --strips train

The ROBUST set (a stress test, never tuned on) mixes footprints from below
the training buildings to above the generator's own default range, and gives
each building ONE strip that no training scenario uses, minneapolis (a station
absent from training) included:

    .venv/Scripts/python experiments/make_validation_set.py --name robust \
        --start-seed 5000 --count 30 --strips unused --size mixed --one-strip
"""
from __future__ import annotations

import os

os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

STATIONS = ("fairbanks", "denver", "atlanta", "phoenix", "singapore")
EXTRA_STATIONS = ("minneapolis",)  # shipped weather that no training scenario uses
SETS = ("validation", "tune", "robust")
# --size mixed: (tier, share of --count). Footprints per tier are set in main().
TIERS = (("small", 2 / 15), ("train", 4 / 15), ("default", 7 / 15), ("xl", 2 / 15))


def train_footprint_ranges() -> tuple[tuple[int, int], tuple[int, int]]:
    ws, hs = [], []
    for p in sorted(Path("smart_buildings/buildings").glob("building_train_*.yaml")):
        fp = yaml.safe_load(open(p))["floor_plan"]
        ws.append(int(fp["width"]))
        hs.append(int(fp["height"]))
    return (min(ws), max(ws)), (min(hs), max(hs))


def held_out_strips(which: str = "heldout") -> dict[str, list[str]]:
    """Strips per station: 'heldout' = not used by training_set.yaml, 'train' = used,
    'unused' = heldout plus every strip of the stations training never uses."""
    used = {s["weather"] for s in
            yaml.safe_load(open("smart_buildings/training_set.yaml"))["scenarios"]}
    out = {}
    for st in STATIONS + (EXTRA_STATIONS if which == "unused" else ()):
        strips = sorted((p.stem for p in Path("smart_buildings/weather").glob(f"{st}_*.yaml")),
                        key=lambda s: int(s.rsplit("_", 1)[1]))
        out[st] = [s for s in strips if (s in used) == (which == "train")]
        if not out[st]:
            raise SystemExit(f"no unused strip left for {st}")
    return out


def find_valid_seeds(start: int, count: int, ranges: dict) -> list[int]:
    from smart_buildings import run_floor_generator as rfg
    from smart_buildings.smart_control.utils.scenario_generator import (
        check_zone_floor_areas, scenario_config_from_dict)

    seeds, seed = [], start
    while len(seeds) < count:
        cfg = rfg.generate_config(name=f"building_{seed:04d}", seed=seed,
                                  building_shape="composite", **ranges)
        try:
            check_zone_floor_areas(scenario_config_from_dict(cfg))
            seeds.append(seed)
        except ValueError as err:
            print(f"  skip seed {seed}: {err}")
        seed += 1
    return seeds


def _gen_scenario(job: tuple[str, str, str]) -> str:
    os.chdir(REPO_ROOT)
    from smart_buildings.smart_control.utils.scenario_generator import (
        generate_scenario_from_config, load_scenario_from_parts)
    b, w, out_base = job
    cfg = load_scenario_from_parts(b, w, output_base_dir=out_base)
    out = generate_scenario_from_config(cfg)["output_dir"]
    # On Windows the generator writes paths with os.sep, and gin then reads
    # '\v', '\b', '\f' in them as escapes. Rewrite the path lines with '/'.
    gin_path = Path(out) / "config.gin"
    lines = gin_path.read_text().splitlines(keepends=True)
    fixed = [ln.replace("\\", "/") if "path =" in ln else ln
             for ln in lines]
    gin_path.write_text("".join(fixed))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start-seed", type=int, default=1000)
    ap.add_argument("--count", type=int, default=12)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--name", choices=SETS, default="validation")
    ap.add_argument("--strips", choices=("heldout", "train", "unused"), default="heldout",
                    help="validation: heldout (default); tune: train; robust: unused")
    ap.add_argument("--size", choices=("train", "mixed"), default="train",
                    help="train: the training buildings' footprint range; mixed: tiers "
                         "from below it to above the generator's default range")
    ap.add_argument("--one-strip", action="store_true",
                    help="one strip per building (stations in rotation) instead of one "
                         "per station")
    a = ap.parse_args(argv)
    os.chdir(REPO_ROOT)
    out_dir = Path("experiments") / a.name

    from smart_buildings import run_floor_generator as rfg

    (w_lo, w_hi), (h_lo, h_hi) = train_footprint_ranges()
    base = dict(rfg.DEFAULT_RANGES)
    (dw_lo, dw_hi), (dh_lo, dh_hi) = base["width"], base["height"]
    footprints = {
        "small": ((int(w_lo * 0.75), w_lo), (int(h_lo * 0.8), h_lo)),
        "train": ((w_lo, w_hi), (h_lo, h_hi)),
        "default": ((dw_lo, dw_hi), (dh_lo, dh_hi)),           # the generator's own
        "xl": ((dw_hi, int(dw_hi * 1.15)), (dh_hi, int(dh_hi * 1.15))),
    }
    if a.size == "train":
        plan = [("train", a.count)]
    else:
        counts = [round(f * a.count) for _, f in TIERS]
        counts[2] += a.count - sum(counts)
        plan = [(t, c) for (t, _), c in zip(TIERS, counts) if c]
    for tier, c in plan:
        (x0, x1), (y0, y1) = footprints[tier]
        print(f"tier {tier}: {c} building(s), width {x0}-{x1}, height {y0}-{y1}")

    # Seeds of every other set must stay disjoint from this one.
    taken = set()
    for other in SETS:
        man = Path("experiments") / other / f"{other}_set.yaml"
        if other != a.name and man.exists():
            taken |= set(yaml.safe_load(open(man))["seeds"])
    shipped = {yaml.safe_load(open(p)).get("seed")
               for p in Path("smart_buildings/buildings").glob("*.yaml")}
    taken |= {s for s in shipped if s is not None}
    bdir = out_dir / "buildings"
    seeds, tier_of, nxt = [], {}, a.start_seed
    for tier, c in plan:
        (x0, x1), (y0, y1) = footprints[tier]
        # Narrow only the footprint; every other range stays the generator's own.
        rfg.DEFAULT_RANGES = dict(base, width=(x0, x1), height=(y0, y1))
        ts = find_valid_seeds(nxt, c, rfg.DEFAULT_RANGES)
        clash = sorted(set(ts) & taken)
        if clash:
            raise SystemExit(f"seeds {clash} are already used by another set; pick --start-seed")
        print(f"seeds ({tier}): {ts}")
        # Delegate to the official generator so materials are stratified the same way.
        rfg.main(["--seeds", *map(str, ts), "--output-dir", str(bdir), "--no-pdf"])
        seeds += ts
        tier_of.update({s: tier for s in ts})
        nxt = ts[-1] + 1
    rfg.DEFAULT_RANGES = base

    strips = held_out_strips(a.strips)
    pairs, manifest = [], []
    stations = list(strips)
    for i, seed in enumerate(seeds):
        b = f"building_{seed:04d}"
        if a.one_strip:
            st = stations[i % len(stations)]
            todo = [(st, strips[st][(i // len(stations)) % len(strips[st])])]
        else:
            todo = [(st, strips[st][i % len(strips[st])]) for st in STATIONS]
        for st, w in todo:
            pairs.append((str(bdir / f"{b}.yaml"), f"smart_buildings/weather/{w}.yaml",
                          out_dir.joinpath("scenarios").as_posix()))
            manifest.append({"building": b, "weather": w, "tier": tier_of[seed]})

    print(f"generating {len(pairs)} scenarios with {a.workers} workers ...", flush=True)
    with mp.get_context("spawn").Pool(min(a.workers, len(pairs))) as pool:
        for out in pool.imap_unordered(_gen_scenario, pairs):
            print(f"  -> {out}", flush=True)

    header = {
        "validation": "# HELD-OUT VALIDATION SET -- NEVER TUNE ON THIS.\n",
        "tune": "# TUNE SET -- what experiments/tune.py optimises on. Disjoint from validation.\n",
        "robust": "# ROBUSTNESS SET -- stress test across sizes and unused weather. NEVER TUNE ON THIS.\n",
    }[a.name]
    with open(out_dir / f"{a.name}_set.yaml", "w") as f:
        f.write(header + "# Built by experiments/make_validation_set.py: new buildings with a\n"
                f"# footprint: {a.size}; weather strips: {a.strips}.\n")
        yaml.safe_dump({"seeds": seeds,
                        "footprint": {t: {"width": list(footprints[t][0]),
                                          "height": list(footprints[t][1])} for t, _ in plan},
                        "strips": strips,
                        "scenarios": manifest}, f, sort_keys=False)
    print(f"done: {len(manifest)} scenarios, manifest {out_dir / (a.name + '_set.yaml')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
