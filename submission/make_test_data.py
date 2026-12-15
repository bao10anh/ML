"""Make a competition-data folder whose evaluation_scenarios are ones we choose.

The public data ships one example under ``smart_buildings/evaluation_scenarios``;
the hidden set is the same layout with more (and larger) buildings. This copies
the competition folder (``kaggle_evaluation/`` plus ``smart_buildings/`` without
its scenario trees) and drops in scenarios generated locally, rewriting their
``config.gin`` asset paths to where the gateway expects them. Then
``submission/run_local.py --data <out>`` drives the notebook through the real
gateway and relay on those scenarios.

    .venv/Scripts/python submission/make_test_data.py --out <dir> \\
        experiments/robust/scenarios/building_5000/fairbanks_3 \\
        experiments/robust/scenarios/building_5005/minneapolis_1

The example scenario is kept unless ``--no-example``.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SKIP = shutil.ignore_patterns("__pycache__", "training_scenarios", "evaluation_scenarios", "results")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("scenarios", nargs="*", type=Path, help="scenario dirs (<building>/<weather>/ holding config.gin)")
    parser.add_argument("--src", type=Path, default=REPO / "kaggle_data", help="competition data folder to copy")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-example", action="store_true", help="drop the shipped example scenario")
    args = parser.parse_args(argv)

    out = args.out.resolve()
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(args.src / "kaggle_evaluation", out / "kaggle_evaluation", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(args.src / "smart_buildings", out / "smart_buildings", ignore=SKIP)
    eval_root = out / "smart_buildings" / "evaluation_scenarios"
    eval_root.mkdir()
    if not args.no_example:
        shutil.copytree(args.src / "smart_buildings" / "evaluation_scenarios", eval_root, dirs_exist_ok=True)

    for scenario in args.scenarios:
        scenario = scenario.resolve()
        config = scenario / "config.gin"
        if not config.is_file():
            print(f"skip {scenario}: no config.gin", file=sys.stderr)
            continue
        building, weather = scenario.parent.name, scenario.name
        dest = eval_root / building / weather
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("floor_plan.npy", "zone_map.npy", "config.yaml"):
            if (scenario / name).is_file():
                shutil.copy2(scenario / name, dest / name)
        old = scenario.relative_to(REPO).as_posix()
        new = f"smart_buildings/evaluation_scenarios/{building}/{weather}"
        text = config.read_text(encoding="utf-8").replace(old, new)
        if old in text or new not in text:
            print(f"warning: {building}/{weather}: asset paths not rewritten", file=sys.stderr)
        (dest / "config.gin").write_text(text, encoding="utf-8")

    found = sorted(p.parent.relative_to(eval_root).as_posix() for p in eval_root.glob("*/*/config.gin"))
    print(f"{out}: {len(found)} evaluation scenarios")
    for name in found:
        print(f"  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
