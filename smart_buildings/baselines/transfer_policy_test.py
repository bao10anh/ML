"""Shape, index and robustness checks for TransferPolicy on three buildings.

Run from the repo root:

    python -m pytest smart_buildings/baselines/transfer_policy_test.py -q

Uses three shipped training buildings with different air-handler counts
(3, 4 and 9 AHUs), so a layout assumption that only holds for one building
fails here. Each test loads the real environment and metadata, exactly as
evaluate.py builds them; nothing about these buildings is used by the policy.

The robustness tests feed corrupted observations (NaN, inf, huge values,
wrong length, garbage) and check the policy still returns a valid action
without falling back, and that its controller state stays finite. A static
check reads the policy's source for anything tied to a particular building,
weather station, seed or file.
"""
from __future__ import annotations

import ast
import os
import time
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
REPO_ROOT = Path(__file__).resolve().parents[2]

from smart_buildings import evaluate as ev  # noqa: E402
from smart_buildings.baselines.transfer_policy import TransferPolicy  # noqa: E402

SCENARIOS = [
    "building_train_8/fairbanks_8",   # 3 AHUs
    "building_train_1/phoenix_5",     # 4 AHUs
    "building_train_2/singapore_1",   # 9 AHUs
]


@pytest.fixture(scope="module", params=SCENARIOS)
def setup(request):
    cwd = os.getcwd()
    os.chdir(REPO_ROOT)  # config.gin paths are repo-relative
    try:
        d = REPO_ROOT / "smart_buildings" / "training_scenarios" / request.param
        env = ev.load_hybrid_environment(d / "config.gin")
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = ev.create_building_meta_data(env, d)
        spec = env.action_spec()
        obs, _ = env.reset()
        yield env, meta, spec, obs
    finally:
        os.chdir(cwd)


def test_action_shapes_and_dtypes(setup):
    env, meta, spec, obs = setup
    pol = TransferPolicy(meta, spec)
    act = pol.get_action(obs)
    K = len(meta["temp_indices"])
    V = len(meta["zone_action_indices"])
    c, d = act["continuous_action"], act["discrete_action"]
    assert c.shape == spec["continuous_action"].shape == (3 * K + 2 + 2 * V,)
    assert d.shape == spec["discrete_action"].shape == (K + 1,)
    assert c.dtype == np.float32 and d.dtype == np.int32
    assert np.all(np.isfinite(c)) and np.all((c >= -1) & (c <= 1))
    assert set(np.unique(d)) <= {0, 1}
    # validate_action is what evaluate.py applies; it must accept the action.
    ev.validate_action(act, spec)


def test_index_tables_partition_the_action(setup):
    env, meta, spec, obs = setup
    pol = TransferPolicy(meta, spec)
    K, n = pol.K, pol.n_continuous
    groups = {
        "temp": list(pol.temp_idx),
        "pressure": list(pol.press_idx),
        "recirc": list(pol.recirc_idx),
        "water": [pol.water_temp_idx, pol.water_dp_idx],
        "damper": [int(i) for i in pol.damper_idx],
        "reheat": [int(i) for i in pol.reheat_idx],
    }
    assert len(groups["temp"]) == len(groups["pressure"]) == len(groups["recirc"]) == K
    assert len(groups["damper"]) == len(groups["reheat"]) == len(meta["zone_action_indices"])
    flat = [i for g in groups.values() for i in g]
    assert None not in flat and -1 not in flat
    assert sorted(flat) == list(range(n)), "every continuous slot has exactly one role"
    assert pol.unknown_idx == []


def test_indices_match_the_environment_layout(setup):
    """Cross-check the roles against the env's own (device, setpoint) list."""
    env, meta, spec, obs = setup
    pol = TransferPolicy(meta, spec)
    names = [(dev, a) for dev, a in env._device_action_tuples if "run_command" not in a]
    for k, aid in enumerate(pol.ahu_ids):
        assert names[pol.temp_idx[k]][1] == f"{aid}_supply_air_temperature_setpoint"
        assert names[pol.press_idx[k]][1] == f"{aid}_supply_air_static_pressure_setpoint"
        assert names[pol.recirc_idx[k]][1] == f"{aid}_recirculation_percentage_command"
    assert names[pol.water_temp_idx][1] == "supply_water_temperature_setpoint"
    assert names[pol.water_dp_idx][1] == "differential_pressure_setpoint"
    for z, vav in enumerate(pol.zone_ids):
        assert names[pol.damper_idx[z]] == (vav, "supply_air_damper_percentage_command")
        assert names[pol.reheat_idx[z]] == (vav, "reheat_valve_percentage_command")
    # Discrete layout: K AHU run commands, then the hot-water system.
    disc = [(dev, a) for dev, a in env._device_action_tuples if "run_command" in a]
    for k, aid in enumerate(pol.ahu_ids):
        assert disc[pol.ahu_run_didx[k]][1] == f"{aid}_supervisor_run_command"
    assert disc[pol.pump_didx][0] == "hws"


def test_zone_to_ahu_mapping(setup):
    env, meta, spec, obs = setup
    pol = TransferPolicy(meta, spec)
    for z, vav in enumerate(pol.zone_ids):
        aid = pol.ahu_ids[pol.zone_ahu[z]]
        assert vav.replace("VAV_", "room_") in meta["ahu_zone_assignments"][aid]
    # zone temperatures decode to plausible kelvin
    T = pol._temp(obs[pol.obs_zt], pol._zt_mean, pol._zt_std)
    assert np.all((T > 250) & (T < 330))


def test_runs_a_few_steps(setup):
    env, meta, spec, _ = setup
    pol = TransferPolicy(meta, spec)
    assert np.all(pol.obs_zt >= 0), "every zone has a temperature sensor"
    obs, _ = env.reset()
    for _ in range(12):
        act = pol.get_action(obs)
        obs, r, term, trunc, _ = env.step(ev.validate_action(act, spec))
        assert np.isfinite(r)
    # Clean observations never need repair or the fallback.
    assert pol.n_bad_obs == 0 and pol.n_fallback == 0


# --------------------------------------------------------------------------- #
# Robustness: faulty observations
# --------------------------------------------------------------------------- #
def _faults(pol, obs):
    rng = np.random.default_rng(0)
    n = obs.size

    def put(idx, value):
        x = obs.astype(float).copy()
        x[np.asarray(idx, dtype=int)] = value
        return x

    clock = [i for i in (pol.i_hs, pol.i_hc, pol.i_ds, pol.i_dc) if i >= 0]
    flags = [i for i in (pol.i_now, pol.i_soon) if i >= 0]
    return {
        "all_nan": np.full(n, np.nan),
        "all_posinf": np.full(n, np.inf),
        "all_neginf": np.full(n, -np.inf),
        "zeros": np.zeros(n),
        "huge": np.full(n, 1e30),
        "neg_huge": np.full(n, -1e30),
        "noise_1e3": rng.normal(0.0, 1e3, n),
        "zone_temps_nan": put(pol.obs_zt, np.nan),
        "zone_temps_1e4": put(pol.obs_zt, 1e4),
        "zone_temps_-1e4": put(pol.obs_zt, -1e4),
        "one_zone_nan": put(pol.obs_zt[:1], np.nan),
        "setpoints_nan": put(np.r_[pol.obs_hsp, pol.obs_csp], np.nan),
        "setpoints_swapped": put(pol.obs_hsp, 330.0),
        "oat_nan": put([i for i in pol.obs_oat if i >= 0], np.nan),
        "oat_extreme": put([i for i in pol.obs_oat if i >= 0], 1e5),
        "clock_nan": put(clock, np.nan),
        "clock_zero": put(clock, 0.0),
        "flags_nan": put(flags, np.nan),
        "short": obs[: n // 2].astype(float),
        "long": np.concatenate([obs, obs]).astype(float),
        "empty": np.array([]),
        "scalar": np.float64(1.0),
        "int_dtype": np.round(obs).astype(np.int64),
        "float32": obs.astype(np.float32),
    }


def _assert_valid(act, spec, pol):
    c, d = act["continuous_action"], act["discrete_action"]
    assert c.shape == spec["continuous_action"].shape and c.dtype == np.float32
    assert d.shape == spec["discrete_action"].shape and d.dtype == np.int32
    assert np.all(np.isfinite(c)) and np.all((c >= -1) & (c <= 1))
    assert set(np.unique(d)) <= {0, 1}
    ev.validate_action(act, spec)
    assert pol._state_ok()


@pytest.mark.parametrize("warm", [0, 3], ids=["first_step", "after_3_good"])
def test_faulty_observations_give_valid_actions(setup, warm):
    env, meta, spec, obs = setup
    for name, bad in _faults(TransferPolicy(meta, spec), obs).items():
        pol = TransferPolicy(meta, spec)
        for _ in range(warm):
            pol.get_action(obs)
        for _ in range(3):  # a fault that persists for a few steps
            _assert_valid(pol.get_action(bad), spec, pol)
        # Numeric faults are repaired, not caught: the fallback is for bugs.
        assert pol.n_fallback == 0, name
        _assert_valid(pol.get_action(obs), spec, pol)


def test_garbage_observation_falls_back(setup):
    env, meta, spec, obs = setup
    pol = TransferPolicy(meta, spec)
    good = pol.get_action(obs)
    with pytest.warns(RuntimeWarning):
        act = pol.get_action("not an observation")
    _assert_valid(act, spec, pol)
    assert pol.n_fallback == 1
    # The fallback repeats the last good action.
    np.testing.assert_array_equal(act["continuous_action"], good["continuous_action"])


def test_observation_is_not_modified(setup):
    env, meta, spec, obs = setup
    pol = TransferPolicy(meta, spec)
    pol.get_action(obs)
    x = obs.astype(float).copy()
    x[pol.obs_zt[0]] = np.nan
    before = x.copy()
    pol.get_action(x)
    np.testing.assert_array_equal(x, before)


def test_recovers_from_intermittent_faults(setup):
    env, meta, spec, _ = setup
    pol = TransferPolicy(meta, spec)
    obs, _ = env.reset()
    for t in range(48):
        x = obs.astype(float).copy()
        if t % 4 == 1:
            x[:] = np.nan
        elif t % 5 == 2:
            x[pol.obs_zt] = 1e4
        elif t % 7 == 3:
            x[pol.obs_zt[::2]] = -np.inf
        act = pol.get_action(x)
        _assert_valid(act, spec, pol)
        obs, r, term, trunc, _ = env.step(ev.validate_action(act, spec))
        assert np.isfinite(r)
    assert pol.n_bad_obs > 0 and pol.n_fallback == 0
    # Clean again: no further repairs.
    n_bad = pol.n_bad_obs
    for _ in range(6):
        act = pol.get_action(obs)
        obs, r, *_ = env.step(ev.validate_action(act, spec))
    assert pol.n_bad_obs == n_bad


def test_get_action_is_fast(setup):
    env, meta, spec, obs = setup
    pol = TransferPolicy(meta, spec)
    pol.get_action(obs)
    t0 = time.perf_counter()
    for _ in range(200):
        pol.get_action(obs)
    per_step = (time.perf_counter() - t0) / 200
    # 8640 steps x 30 scenarios at this rate must be a negligible share of 9 h.
    assert per_step < 0.02, f"{per_step * 1000:.1f} ms per step"


# --------------------------------------------------------------------------- #
# Static audit: nothing tied to a particular building, station, seed or file
# --------------------------------------------------------------------------- #
POLICY_SRC = Path(__file__).with_name("transfer_policy.py")
FORBIDDEN_TEXT = ("fairbanks", "denver", "atlanta", "phoenix", "singapore", "minneapolis",
                  "building_train", "training_scenarios", "weather", ".gin", ".yaml",
                  ".csv", ".json", "17321", "seed")
ALLOWED_IMPORTS = {"__future__", "math", "re", "warnings", "collections.abc", "typing", "numpy"}
FORBIDDEN_CALLS = {"open", "eval", "exec", "__import__", "compile", "getattr", "globals"}


def _docstrings(tree):
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                out.add(id(first.value))
    return out


def test_policy_source_has_nothing_scenario_specific():
    tree = ast.parse(POLICY_SRC.read_text(encoding="utf-8"))
    docs = _docstrings(tree)
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and id(node) not in docs:
            v = node.value
            if isinstance(v, str) and any(t in v.lower() for t in FORBIDDEN_TEXT):
                problems.append(f"line {node.lineno}: string {v!r}")
            if isinstance(v, (int, float)) and v in (17321,):
                problems.append(f"line {node.lineno}: number {v!r}")
        elif isinstance(node, ast.Import):
            problems += [f"line {node.lineno}: import {a.name}" for a in node.names
                         if a.name not in ALLOWED_IMPORTS]
        elif isinstance(node, ast.ImportFrom) and node.module not in ALLOWED_IMPORTS:
            problems.append(f"line {node.lineno}: from {node.module} import")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in FORBIDDEN_CALLS:
            problems.append(f"line {node.lineno}: call {node.func.id}()")
        elif isinstance(node, (ast.Name, ast.Attribute)):
            name = node.id if isinstance(node, ast.Name) else node.attr
            if any(t in name.lower() for t in ("seed", "weather", "station", "building_name")):
                problems.append(f"line {node.lineno}: identifier {name}")
    assert not problems, "\n".join(problems)


def test_submission_notebook_matches_policy():
    """submission.ipynb embeds this policy verbatim: rebuild it after any change.

    Fails when the notebook is stale, so a submission can never carry a policy
    other than the one tested here. Fix: python submission/build_notebook.py
    """
    import importlib.util

    builder = REPO_ROOT / "submission" / "build_notebook.py"
    spec = importlib.util.spec_from_file_location("build_notebook", builder)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    notebook = REPO_ROOT / "submission.ipynb"
    assert notebook.is_file(), "submission.ipynb missing: run submission/build_notebook.py"
    assert notebook.read_text(encoding="utf-8") == module.render(), \
        "submission.ipynb is stale: run submission/build_notebook.py"


def _load_builder():
    import importlib.util

    builder = REPO_ROOT / "submission" / "build_notebook.py"
    spec = importlib.util.spec_from_file_location("build_notebook", builder)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_variant_notebooks_match_policy():
    """submission_<name>.ipynb (the variant notebooks) embed this policy verbatim too.

    Fix: python submission/build_notebook.py --variant all
    """
    module = _load_builder()
    variants = module.load_variants()
    assert variants, "experiments/variants.py NOTEBOOKS is empty"
    for name, (overrides, note) in variants.items():
        notebook = module.variant_notebook_path(name)
        fix = "run submission/build_notebook.py --variant all"
        assert notebook.is_file(), f"{notebook.name} missing: {fix}"
        assert notebook.read_text(encoding="utf-8") == module.render((name, overrides, note)), \
            f"{notebook.name} is stale: {fix}"


# --------------------------------------------------------------------------- #
# Frozen versions. DEFAULT_CONFIG is v5 (transfer_policy_v5.py); the V4 and V2
# variants of experiments/variants.py are still exactly v4 and v2 on today's
# code. One scenario runs through a night into a workday's comfort hours
# (setback, pre-heat, comfort targets, the short-zone guard); the others check
# the first steps.
# --------------------------------------------------------------------------- #
LONG_IDENTITY = {"building_train_8/fairbanks_8": 400}


def _load_variants():
    import importlib.util
    import sys

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    spec = importlib.util.spec_from_file_location(
        "experiment_variants", REPO_ROOT / "experiments" / "variants.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _assert_same_actions(env, spec, live, frozen, steps):
    obs, _ = env.reset()
    for t in range(steps):
        a, b = live.get_action(obs), frozen.get_action(obs)
        assert np.array_equal(a["continuous_action"], b["continuous_action"]), f"step {t}"
        assert np.array_equal(a["discrete_action"], b["discrete_action"]), f"step {t}"
        obs, *_ = env.step(ev.validate_action(a, spec))


def test_defaults_act_exactly_like_frozen_v5(setup, request):
    """With DEFAULT_CONFIG as it stands, the policy is v5: same action every step."""
    from smart_buildings.baselines.transfer_policy_v5 import TransferPolicy as TransferPolicyV5

    env, meta, spec, _ = setup
    steps = LONG_IDENTITY.get(request.node.callspec.params["setup"], 24)
    _assert_same_actions(env, spec, TransferPolicy(meta, spec), TransferPolicyV5(meta, spec), steps)


def test_v4_variant_acts_exactly_like_frozen_v4(setup, request):
    """variants.V4 (every v5 change off, v3c off) on today's code is still exactly v4."""
    from smart_buildings.baselines.transfer_policy_v4 import TransferPolicy as TransferPolicyV4

    env, meta, spec, _ = setup
    steps = LONG_IDENTITY.get(request.node.callspec.params["setup"], 24)
    v4 = _load_variants().V4
    _assert_same_actions(env, spec, v4(meta, spec), TransferPolicyV4(meta, spec), steps)


def test_v2_variant_acts_exactly_like_frozen_v2(setup, request):
    """variants.V2 (every v3/v4 switch off) on today's code is still exactly v2."""
    from smart_buildings.baselines.transfer_policy_v2 import TransferPolicy as TransferPolicyV2

    env, meta, spec, _ = setup
    steps = LONG_IDENTITY.get(request.node.callspec.params["setup"], 24)
    v2 = _load_variants().V2
    _assert_same_actions(env, spec, v2(meta, spec), TransferPolicyV2(meta, spec), steps)


def test_v5_variant_is_the_defaults():
    """variants.V5 names the defaults exactly, so it stays v5 when they move on."""
    from smart_buildings.baselines.transfer_policy import DEFAULT_CONFIG

    overrides = _load_variants().V5.overrides
    assert {k: v for k, v in overrides.items() if DEFAULT_CONFIG[k] != v} == {}


def test_notebook_variants_run(setup):
    """Each variant notebook's overrides give valid actions and never need the fallback."""
    env, meta, spec, _ = setup
    for name, (overrides, _) in _load_builder().load_variants().items():
        pol = TransferPolicy(meta, spec, config=overrides)
        obs, _ = env.reset()
        for _ in range(12):
            act = pol.get_action(obs)
            _assert_valid(act, spec, pol)
            obs, r, *_ = env.step(ev.validate_action(act, spec))
            assert np.isfinite(r), name
        assert pol.n_bad_obs == 0 and pol.n_fallback == 0, name
