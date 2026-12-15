#!/usr/bin/env python3
"""Run a policy and save a per-step trace of the plant, for diagnosis.

Same rollout as smart_buildings/evaluate.py (and run_parallel.py), so the
return matches; on top of that every step records, from the simulator objects
(physical units, not the normalised observation):

  zones  (T x Z)  temp, heating/cooling setpoint, occupancy, airflow,
                  airflow setpoint, damper, reheat valve, discharge air temp,
                  reheat power, comfort loss contribution (weighted, as in the
                  reward)
  ahus   (T x K)  run, supply air temp setpoint / actual, mixed air temp,
                  recirculation, airflow, static pressure setpoint
  plant  (T)      outside air, supply/return water temp, water setpoint, pump
                  run, gas rate, electricity rate (blower / cooling / pump)
  reward (T)      reward, normalised regret / energy / carbon
  action (T x n)  the policy's raw continuous and discrete action

Discharge temperature and reheat power are recomputed from the VAV's own coil
model with the AHU supply temperature the tracker logs (return air taken as the
building mean), so they are close to, not bit-identical with, the simulator.

    .venv/Scripts/python experiments/trace_policy.py --policy pid_water --set train \
        --out-dir experiments/traces/pid_water
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")

import argparse
import json
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from run_parallel import SCENARIO_SETS, discover, resolve_policy, select  # noqa: E402


def _shortfall(dev, ref):
    import numpy as np
    return np.where(dev <= ref, dev / ref, 1.0 + ((dev - ref) / ref) ** 2)


def trace_one(job: dict) -> str:
    os.chdir(REPO_ROOT)
    import numpy as np

    from smart_buildings import evaluate as ev

    cfg_dir = Path(job["config_dir"])
    out = Path(job["out_dir"]) / f"{cfg_dir.parent.name}__{cfg_dir.name}.npz"
    t0 = time.time()
    try:
        env = ev.load_hybrid_environment(cfg_dir / "config.gin")
        tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = ev.create_building_meta_data(env, cfg_dir)
        spec = env.action_spec()

        rf = env.reward_function
        captured = {}
        orig = rf.compute_reward

        def cap(info):
            captured["info"] = info
            return orig(info)

        rf.compute_reward = cap
        policy = ev.initialize_policy(resolve_policy(job["policy"]), meta, spec)

        hvac = env.building.simulator._hvac
        vav_ids = list(tracker.vavs.keys())
        vavs = [tracker.vavs[v] for v in vav_ids]
        room_ids = [v.replace("VAV_", "room_") for v in vav_ids]
        zone_ahu = np.asarray(tracker.zone_ahu_indices)
        ahus = tracker.ahus
        hws = hvac._hot_water_system
        Z, K, T = len(vavs), len(ahus), job["steps"]

        f32 = lambda *s: np.full(s, np.nan, dtype=np.float32)  # noqa: E731
        z = {k: f32(T, Z) for k in ("temp", "hsp", "csp", "occ", "flow", "flow_sp",
                                    "damper", "reheat", "discharge", "reheat_w")}
        a = {k: f32(T, K) for k in ("run", "sat_sp", "sat", "mixed", "recirc",
                                    "flow", "sp_sp")}
        p = {k: f32(T) for k in ("oat", "sws", "swsp", "rws", "pump", "gas_w",
                                 "blower_w", "cool_w", "pump_w", "reward", "regret",
                                 "energy", "carbon", "return_air")}
        acts_c = np.zeros((T, meta["n_continuous_action"]), np.float32)
        acts_d = np.zeros((T, meta["n_discrete_action"]), np.int8)
        hour = np.zeros(T, np.float32)
        dow = np.zeros(T, np.int8)

        tracker.reset()
        obs = tracker.last_obs
        n = 0
        for t in range(T):
            act = ev.validate_action(ev.get_policy_action(policy, obs), spec)
            acts_c[t] = act["continuous_action"]
            acts_d[t] = act["discrete_action"]
            obs, _, term, trunc, _ = tracker.step(act)
            n = t + 1

            ts = tracker.timestamps[-1]
            hour[t] = ts.hour + ts.minute / 60.0
            dow[t] = ts.dayofweek
            rc = tracker.reward_components[-1]
            p["reward"][t] = tracker.rewards[-1]
            p["regret"][t] = rc["normalized_productivity_regret"]
            p["energy"][t] = rc["normalized_energy_cost"]
            p["carbon"][t] = rc["normalized_carbon_emission"]
            al = tracker.ahu_log[-1]
            p["oat"][t] = al["outside_air"]
            p["return_air"][t] = al["recirculation_temp"]

            info = captured["info"]
            for j, rid in enumerate(room_ids):
                zi = info.zone_reward_infos.get(rid)
                if zi is None:
                    continue
                z["temp"][t, j] = zi.zone_air_temperature
                z["hsp"][t, j] = zi.heating_setpoint_temperature
                z["csp"][t, j] = zi.cooling_setpoint_temperature
                z["occ"][t, j] = zi.average_occupancy
                z["flow"][t, j] = zi.air_flow_rate
                z["flow_sp"][t, j] = zi.air_flow_rate_setpoint
            p["blower_w"][t] = sum(x.blower_electrical_energy_rate
                                   for x in info.air_handler_reward_infos.values())
            p["cool_w"][t] = sum(x.air_conditioning_electrical_energy_rate
                                 for x in info.air_handler_reward_infos.values())
            p["gas_w"][t] = sum(x.natural_gas_heating_energy_rate
                                for x in info.boiler_reward_infos.values())
            p["pump_w"][t] = sum(x.pump_electrical_energy_rate
                                 for x in info.boiler_reward_infos.values())

            sws = hws.supply_water_temperature_sensor
            p["sws"][t] = sws
            p["swsp"][t] = hws.supply_water_temperature_setpoint
            p["rws"][t] = hws.return_water_temperature_sensor
            p["pump"][t] = int(hws.run_command)

            for k, ahu in enumerate(ahus):
                a["run"][t, k] = int(ahu.run_command)
                a["sat_sp"][t, k] = ahu.supply_air_temperature_setpoint
                a["sat"][t, k] = al["ahu_supply_temps"][k]
                a["mixed"][t, k] = ahu.get_mixed_air_temp(al["recirculation_temp"], al["outside_air"])
                a["recirc"][t, k] = ahu.recirculation
                a["flow"][t, k] = ahu.air_flow_rate
                a["sp_sp"][t, k] = ahu.supply_air_static_pressure_setpoint

            for j, v in enumerate(vavs):
                z["damper"][t, j] = v.damper_setting
                z["reheat"][t, j] = v.reheat_valve_setting
                sat = al["ahu_supply_temps"][zone_ahu[j]]
                try:
                    z["discharge"][t, j] = v.compute_zone_supply_temp(sat, sws)
                    z["reheat_w"][t, j] = v.compute_reheat_energy_rate(sat, sws)
                except Exception:  # noqa: BLE001 - damper 0 / no flow
                    pass
            if term or trunc:
                break

        w_sum = rf._productivity_weight + rf._energy_cost_weight + rf._carbon_emission_weight
        dev = np.maximum(0.0, np.maximum(z["temp"] - z["csp"], z["hsp"] - z["temp"]))
        tot_occ = np.nansum(z["occ"], axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            zloss = np.where(tot_occ > 0, (rf._productivity_weight / w_sum) * z["occ"]
                             * _shortfall(dev, rf._productivity_deviation_ref) / tot_occ, 0.0)

        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            **{f"z_{k}": v[:n] for k, v in z.items()},
            z_dev=dev[:n].astype(np.float32), z_loss=zloss[:n].astype(np.float32),
            **{f"a_{k}": v[:n] for k, v in a.items()},
            **{f"p_{k}": v[:n] for k, v in p.items()},
            act_c=acts_c[:n], act_d=acts_d[:n], hour=hour[:n], dow=dow[:n],
            zone_ids=np.asarray(vav_ids), zone_ahu=zone_ahu,
            weights=np.asarray([rf._productivity_weight, rf._energy_cost_weight,
                                rf._carbon_emission_weight]) / w_sum,
            meta=json.dumps({
                "policy": job["policy"], "building": cfg_dir.parent.name,
                "weather": cfg_dir.name, "steps": n,
                "comfort_temp_window": list(meta["comfort_temp_window"]),
                "eco_temp_window": list(meta["eco_temp_window"]),
                "morning_start_hour": meta["morning_start_hour"],
                "evening_start_hour": meta["evening_start_hour"],
                "holidays": sorted(str(h) for h in (meta["holidays"] or [])),
                "start": str(tracker.timestamps[0]),
                "total_reward": float(np.sum(tracker.rewards)),
                "wall_seconds": time.time() - t0,
            }),
        )
        return f"ok   {out.name} return {np.sum(tracker.rewards):.1f} {time.time() - t0:.0f}s"
    except Exception:  # noqa: BLE001
        return f"FAIL {out.name}: {traceback.format_exc(limit=4)}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--set", choices=sorted(SCENARIO_SETS), default="train")
    ap.add_argument("--scenarios", nargs="*", default=None)
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    resolve_policy(a.policy)
    dirs = select(discover(SCENARIO_SETS[a.set]), a.scenarios)
    jobs = [dict(policy=a.policy, config_dir=str(d), steps=a.steps,
                 out_dir=str(a.out_dir.resolve())) for d in dirs]
    print(f"{len(jobs)} trace(s), {a.steps} steps, {min(a.workers, len(jobs))} worker(s)",
          flush=True)
    bad = 0
    with mp.get_context("spawn").Pool(min(a.workers, len(jobs)), maxtasksperchild=1) as pool:
        for i, msg in enumerate(pool.imap_unordered(trace_one, jobs), 1):
            bad += msg.startswith("FAIL")
            print(f"[{i}/{len(jobs)}] {msg}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
