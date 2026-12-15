"""Build ``submission.ipynb`` from the policy source.

The notebook is generated, never edited by hand: the policy cell is
``smart_buildings/baselines/transfer_policy.py`` copied verbatim, so what is
submitted is exactly what was evaluated locally. Rebuild after any policy
change, and check that the committed notebook is current with ``--check``::

    .venv/Scripts/python submission/build_notebook.py           # (re)write it
    .venv/Scripts/python submission/build_notebook.py --check   # exit 1 if stale

Variant notebooks (``--variant NAME``, or ``--variant all``) carry the same
verbatim policy cell plus one cell that overrides a few ``DEFAULT_CONFIG``
keys (only those the variant sets to something other than the default), so
each variant differs from ``submission.ipynb`` by exactly those keys. The variants, their overrides and the note at the top of each
notebook are defined in ``experiments/variants.py`` (``NOTEBOOKS``); the file
is ``submission_<name>.ipynb`` at the repository root::

    .venv/Scripts/python submission/build_notebook.py --variant all

The notebook needs nothing from the internet and nothing beyond the Kaggle
image: numpy for the policy, and the competition's own ``kaggle_evaluation``
package from the data mount for the server.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
POLICY_SRC = REPO / "smart_buildings" / "baselines" / "transfer_policy.py"
NOTEBOOK = REPO / "submission.ipynb"
VARIANTS_SRC = REPO / "experiments" / "variants.py"
POLICY_TAG = "# @policy-source sha256="

INTRO_MD = """\
# NeurIPS 2026 Smart Buildings: TransferPolicy submission

One rule-based HVAC policy (`TransferPolicy`) served through
`kaggle_evaluation.smart_buildings_inference_server`. It uses only the
`building_meta_data` and the observation each scenario sends; it reads no file
and needs no internet.

* **Cell 2** finds the competition data and imports the inference server.
* **Cell 3** is the policy, generated from
  `smart_buildings/baselines/transfer_policy.py` by `submission/build_notebook.py`.
  Edit that file and rebuild; do not edit the cell here.
* **Cell 4** wraps it in the server's `Policy` interface, with a final guard that
  keeps every action finite, in bounds and of the right dtype, since a single bad
  action fails the whole submission.
* **Cell 5** starts the server. In a competition rerun it serves the hidden
  scenarios. Otherwise it runs the local gateway on the example scenario(s) in
  the data folder, for `LOCAL_TEST_STEPS` steps (0 = the full 8640-step episode),
  and leaves `/kaggle/working/submission.parquet`, failing loudly if it cannot.

**To submit:** *Save Version → Save & Run All (Commit)*, not Quick Save (a quick
save does not run the notebook, so the version has no `submission.parquet` and
Kaggle refuses it). Wait for the version to be *Complete*, check its **Output**
tab lists `submission.parquet`, then submit that version. That file is only the
smoke test; the leaderboard score comes from the rerun on the hidden scenarios.
"""

SETUP_CODE = r'''import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

# Steps per scenario for the local (non-rerun) test run. 288 = one simulated day,
# about a minute; 0 runs the full episode (8640 steps, roughly half an hour per
# scenario). Ignored in a competition rerun, where the gateway decides.
LOCAL_TEST_STEPS = int(os.getenv("SUBMISSION_LOCAL_STEPS", "288"))
IS_RERUN = os.getenv("KAGGLE_IS_COMPETITION_RERUN") is not None


def find_competition_dir() -> Path:
    """Return the directory holding `kaggle_evaluation/` and `smart_buildings/`."""
    marker = Path("kaggle_evaluation") / "smart_buildings_inference_server.py"
    candidates = []
    if os.getenv("SMART_BUILDINGS_COMPETITION_DIR"):
        candidates.append(Path(os.environ["SMART_BUILDINGS_COMPETITION_DIR"]))
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        # /kaggle/input/<slug>/ or /kaggle/input/competitions/<slug>/
        for depth in ("*", "*/*", "*/*/*"):
            candidates += sorted(p.parents[1] for p in kaggle_input.glob(f"{depth}/{marker.as_posix()}"))
    candidates += [Path.cwd() / "kaggle_data", Path.cwd().parent / "kaggle_data"]
    for candidate in candidates:
        if (candidate / marker).is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "Could not find the competition data (a folder with kaggle_evaluation/). "
        "Add the competition to the notebook's inputs, or set SMART_BUILDINGS_COMPETITION_DIR."
    )


COMPETITION_DIR = find_competition_dir()
if str(COMPETITION_DIR) not in sys.path:
    sys.path.append(str(COMPETITION_DIR))

import kaggle_evaluation.smart_buildings_inference_server as sbis  # noqa: E402

print(f"competition data: {COMPETITION_DIR}")
print(f"rerun: {IS_RERUN}   numpy {np.__version__}   python {sys.version.split()[0]}")
'''

ADAPTER_CODE = r'''# Per-scenario stats, for the local run's report. Nothing reads them in a rerun.
POLICY_LOG: list[dict] = []


class SubmissionPolicy(sbis.Policy):
    """TransferPolicy behind the inference server's `Policy` interface.

    The gateway rejects the whole submission on one action that is NaN/inf, out of
    bounds or of the wrong shape, so every action passes a last guard here: shape
    and dtype are forced, non-finite entries repeat the last good value, and
    everything is clipped to the action space. TransferPolicy already guarantees
    all of that (and never raises), so on its normal path the guard changes
    nothing; `n_guard` counts the steps where it did. If the policy cannot even be
    built for a scenario, the safe default action is held instead of failing.
    """

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        c_space = action_spec["continuous_action"]
        d_space = action_spec["discrete_action"]
        self._c_shape = tuple(c_space.shape)
        self._d_shape = tuple(d_space.shape)
        self._c_lo = np.broadcast_to(np.asarray(c_space.low, dtype=np.float32), self._c_shape)
        self._c_hi = np.broadcast_to(np.asarray(c_space.high, dtype=np.float32), self._c_shape)
        self._d_lo = np.broadcast_to(np.asarray(d_space.low, dtype=np.int64), self._d_shape)
        self._d_hi = np.broadcast_to(np.asarray(d_space.high, dtype=np.int64), self._d_shape)
        # Same as the server's DefaultPolicy: every setpoint mid-range, every device on.
        self._c_last = np.clip(np.zeros(self._c_shape, np.float32), self._c_lo, self._c_hi)
        self._d_last = np.clip(np.ones(self._d_shape, np.int64), self._d_lo, self._d_hi)
        self.stats = {"zones": len(building_meta_data.get("zone_action_indices", {}) or {}),
                      "ahus": len(building_meta_data.get("temp_indices", []) or []),
                      "steps": 0, "n_guard": 0, "policy_s": 0.0, "build_error": None}
        POLICY_LOG.append(self.stats)
        started = time.perf_counter()
        try:
            self._impl = TransferPolicy(building_meta_data, action_spec)
        except Exception as exc:  # noqa: BLE001 -- a weak scenario beats a failed submission
            self._impl = None
            self.stats["build_error"] = repr(exc)
            warnings.warn(f"TransferPolicy could not be built ({exc!r}); holding the default action.", RuntimeWarning)
        self.stats["init_s"] = time.perf_counter() - started

    def get_action(self, obs):
        started = time.perf_counter()
        raw = None
        if self._impl is not None:
            try:
                raw = self._impl.get_action(obs)
            except Exception:  # noqa: BLE001 -- TransferPolicy does not raise; belt and braces
                raw = None
        guarded = raw is None
        try:
            c = np.asarray(raw["continuous_action"], dtype=np.float32).reshape(self._c_shape)
            d = np.asarray(raw["discrete_action"], dtype=np.float64).reshape(self._d_shape)
        except Exception:  # noqa: BLE001
            c, d, guarded = self._c_last, self._d_last.astype(np.float64), True
        c_fin, d_fin = np.isfinite(c), np.isfinite(d)
        c = np.clip(np.where(c_fin, c, self._c_last), self._c_lo, self._c_hi).astype(np.float32)
        d = np.clip(np.where(d_fin, np.rint(d), self._d_last), self._d_lo, self._d_hi).astype(np.int32)
        if not guarded and not (c_fin.all() and d_fin.all()
                                and np.array_equal(c, raw["continuous_action"])
                                and np.array_equal(d, raw["discrete_action"])):
            guarded = True
        self._c_last, self._d_last = c, d.astype(np.int64)
        self.stats["steps"] += 1
        self.stats["n_guard"] += int(guarded)
        if self._impl is not None:
            self.stats["n_bad_obs"] = self._impl.n_bad_obs
            self.stats["n_fallback"] = self._impl.n_fallback
        self.stats["policy_s"] += time.perf_counter() - started
        return {"continuous_action": c.copy(), "discrete_action": d.copy()}
'''

RUN_CODE = r'''server = sbis.SmartBuildingsInferenceServer(SubmissionPolicy)

if IS_RERUN:
    # Competition rerun: serve the hidden scenarios until the gateway is done.
    server.run()
else:
    # Local test against the scenario(s) under smart_buildings/evaluation_scenarios.
    # The gateway honours this variable only here; a rerun never sees it.
    if LOCAL_TEST_STEPS > 0:
        os.environ["HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS"] = str(LOCAL_TEST_STEPS)
    else:
        os.environ.pop("HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS", None)
    started = time.perf_counter()
    server.run(competition_data_folder=COMPETITION_DIR)
    wall = time.perf_counter() - started
    print(f"\nlocal run finished in {wall:.0f}s")
    for i, s in enumerate(POLICY_LOG):
        ms = 1000 * s["policy_s"] / max(s["steps"], 1)
        print(f"scenario {i}: {s['ahus']} AHU / {s['zones']} zones, {s['steps']} steps, "
              f"policy {ms:.2f} ms/step, init {s['init_s']:.2f}s, guard {s['n_guard']}, "
              f"bad obs {s.get('n_bad_obs')}, fallback {s.get('n_fallback')}, build error {s['build_error']}")

    # Kaggle accepts a version only if its commit run left submission.parquet in
    # /kaggle/working. The gateway writes it to the working directory; make sure
    # it is there, and fail the run (version status Error) if it is not, rather
    # than finishing "successfully" with nothing to submit.
    import shutil

    import pandas as pd

    written = Path("submission.parquet").resolve()
    kaggle_working = Path("/kaggle/working")
    target = kaggle_working / "submission.parquet" if kaggle_working.is_dir() else written
    if written.is_file() and written != target.resolve():
        shutil.copy2(written, target)
    if not target.is_file():
        raise RuntimeError(f"the local gateway run did not write submission.parquet (looked in {written.parent})")
    table = pd.read_parquet(target)
    print(f"\nsubmission file: {target} ({len(table)} rows)")
    print(table.to_string(index=False))
'''


def policy_cell_source() -> str:
    source = POLICY_SRC.read_text(encoding="utf-8").replace("\r\n", "\n")
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    header = (
        "# Generated from smart_buildings/baselines/transfer_policy.py by\n"
        "# submission/build_notebook.py. Do not edit here: edit that file and rebuild.\n"
        f"{POLICY_TAG}{digest}\n"
    )
    return header + source


def load_variants() -> dict:
    """``{name: (overrides, note)}`` for the variant notebooks, from experiments/variants.py.

    A variant names every key that makes it what it is; the notebook keeps only
    the ones that differ from the policy's own defaults, which are what it changes.
    """
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    spec = importlib.util.spec_from_file_location("experiment_variants", VARIANTS_SRC)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    defaults = module.DEFAULT_CONFIG
    return {name: ({k: v for k, v in cls.overrides.items() if defaults.get(k) != v}, cls.note)
            for name, cls in module.NOTEBOOKS.items()}


def variant_notebook_path(name: str) -> Path:
    return REPO / f"submission_{name}.ipynb"


def variant_intro(name: str, overrides: dict, note: str) -> str:
    keys = "\n".join(f"| `{k}` | `{v!r}` |" for k, v in overrides.items())
    return (
        f"# Biến thể {name}\n\n"
        f"{note.strip()}\n\n"
        "**Khác `submission.ipynb` ở đúng các key sau** (cell *variant*, chèn ngay sau cell "
        "policy, nên phần giới thiệu bên dưới đánh số cell lệch đi một; mọi key khác giữ giá "
        "trị mặc định của policy):\n\n"
        "| key | giá trị |\n|---|---|\n"
        f"{keys}\n\n"
        "Cell policy là `transfer_policy.py` chép nguyên văn, giống hệt `submission.ipynb`. "
        "Vì vậy chênh lệch điểm giữa hai notebook chỉ đến từ các key trên.\n\n"
        "---\n\n"
    )


def variant_cell_source(name: str, overrides: dict) -> str:
    items = "".join(f"    {k!r}: {v!r},\n" for k, v in overrides.items())
    return (
        f"# Variant {name}, generated by submission/build_notebook.py --variant {name}\n"
        "# from experiments/variants.py. The policy cell above is transfer_policy.py\n"
        "# verbatim, exactly as in submission.ipynb; this cell changes the config keys\n"
        "# below, and nothing else.\n"
        f"VARIANT = {name!r}\n"
        "VARIANT_OVERRIDES = {\n"
        f"{items}"
        "}\n"
        "_unknown = set(VARIANT_OVERRIDES) - set(DEFAULT_CONFIG)\n"
        "if _unknown:\n"
        "    raise KeyError(f\"unknown config keys: {sorted(_unknown)}\")\n"
        "DEFAULT_CONFIG.update(VARIANT_OVERRIDES)\n"
        "print(f\"variant {VARIANT}: \" + \", \".join(f\"{k}={v}\" for k, v in VARIANT_OVERRIDES.items()))\n"
    )


def _lines(text: str) -> list[str]:
    lines = text.splitlines(keepends=True)
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return lines


def _code(cell_id: str, text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "id": cell_id, "metadata": {}, "outputs": [], "source": _lines(text)}


def _markdown(cell_id: str, text: str) -> dict:
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": _lines(text)}


def build(variant: tuple[str, dict, str] | None = None) -> dict:
    """The notebook as a dict; ``variant`` = (name, overrides, note) for a variant notebook."""
    intro = INTRO_MD
    cells = [_code("setup", SETUP_CODE), _code("policy", policy_cell_source())]
    if variant is not None:
        name, overrides, note = variant
        intro = variant_intro(name, overrides, note) + INTRO_MD
        cells.append(_code("variant", variant_cell_source(name, overrides)))
    cells += [_code("adapter", ADAPTER_CODE), _code("run", RUN_CODE)]
    return {
        "cells": [_markdown("intro", intro), *cells],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def render(variant: tuple[str, dict, str] | None = None) -> str:
    return json.dumps(build(variant), indent=1, ensure_ascii=False) + "\n"


def _write_or_check(text: str, out: Path, check: bool, how: str) -> int:
    if check:
        current = out.read_text(encoding="utf-8") if out.is_file() else ""
        if current != text:
            print(f"{out} is stale: run {how}", file=sys.stderr)
            return 1
        print(f"{out} is up to date")
        return 0
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {out} ({len(text) / 1024:.0f} KiB)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="exit 1 if the notebook(s) are not what this script would write")
    parser.add_argument("--out", type=Path, default=None, help="output path (default submission.ipynb, or submission_<variant>.ipynb)")
    parser.add_argument("--variant", default=None,
                        help="build a variant notebook from experiments/variants.py NOTEBOOKS: a name, or 'all'")
    args = parser.parse_args(argv)
    if args.variant is None:
        return _write_or_check(render(), args.out or NOTEBOOK, args.check, "submission/build_notebook.py")
    variants = load_variants()
    names = sorted(variants) if args.variant == "all" else [args.variant]
    unknown = [n for n in names if n not in variants]
    if unknown:
        parser.error(f"unknown variant(s) {unknown}; choose from {sorted(variants)} or 'all'")
    if args.out is not None and len(names) != 1:
        parser.error("--out needs a single --variant")
    status = 0
    for name in names:
        overrides, note = variants[name]
        out = args.out or variant_notebook_path(name)
        status |= _write_or_check(render((name, overrides, note)), out, args.check,
                                  f"submission/build_notebook.py --variant {name}")
    return status


if __name__ == "__main__":
    sys.exit(main())
