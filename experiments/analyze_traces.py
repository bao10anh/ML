#!/usr/bin/env python3
"""Diagnose where a policy loses score, from trace_policy.py traces.

    .venv/Scripts/python experiments/analyze_traces.py experiments/traces/pid_water \
        --plots experiments/plots --report experiments/plots/pid_water_analysis.txt

Sections:
  1. comfort / energy / carbon share of the loss, per station
  2. worst hours and zones; how much comfort loss comes from > 5 K excursions
  3. off-hours (eco band) and the eco -> comfort transition
  4. cold-side violations: why was the heat not delivered (Fairbanks focus)
  5. hot-side violations: why was the cooling not delivered (Phoenix/Singapore)
  + figures for the 3 worst scenarios.

All "loss" numbers are in score units (|mean reward per step| contribution,
lower is better), so they add up to the scenario score.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

STATIONS = ["fairbanks", "denver", "atlanta", "phoenix", "singapore"]
KNEE = 5.0


def load(path: Path) -> dict:
    d = dict(np.load(path, allow_pickle=False))
    d["meta"] = json.loads(str(d["meta"]))
    d["station"] = d["meta"]["weather"].rsplit("_", 1)[0]
    d["key"] = f"{d['meta']['building']}/{d['meta']['weather']}"
    w = d["weights"]
    T = len(d["p_reward"])
    d["T"] = T
    d["comfort"] = float(-w[0] * np.nanmean(d["p_regret"]))
    d["energy"] = float(w[1] * np.nanmean(d["p_energy"]))
    d["carbon"] = float(w[2] * np.nanmean(d["p_carbon"]))
    d["score"] = float(abs(np.nansum(d["p_reward"])) / T)
    # The comfort band in force each step, read from the zone setpoints the
    # reward uses (comfort window = narrower band).
    cw = d["meta"]["comfort_temp_window"]
    d["comfort_mode"] = np.isclose(np.nanmedian(d["z_hsp"], axis=1), cw[0])
    d["hot"] = d["z_temp"] > d["z_csp"]
    d["cold"] = d["z_temp"] < d["z_hsp"]
    return d


def pct(a, b):
    return 100.0 * a / b if b else 0.0


# --------------------------------------------------------------------------- #
def sec1_breakdown(runs):
    print("=" * 78)
    print("1. WHERE THE SCORE GOES: comfort / energy / carbon, per station")
    print("=" * 78)
    rows = []
    for d in runs:
        e_kwh = np.nansum(d["p_blower_w"] + d["p_cool_w"] + d["p_pump_w"]) * 300 / 3.6e6
        g_kwh = np.nansum(d["p_gas_w"]) * 300 / 3.6e6
        rows.append(dict(station=d["station"], key=d["key"], score=d["score"],
                         comfort=d["comfort"], energy=d["energy"], carbon=d["carbon"],
                         blower=np.nansum(d["p_blower_w"]) * 300 / 3.6e6,
                         cooling=np.nansum(d["p_cool_w"]) * 300 / 3.6e6,
                         pump=np.nansum(d["p_pump_w"]) * 300 / 3.6e6,
                         gas=g_kwh, elec=e_kwh))
    df = pd.DataFrame(rows)
    g = df.groupby("station")[["score", "comfort", "energy", "carbon"]].mean()
    g.loc["ALL"] = df[["score", "comfort", "energy", "carbon"]].mean()
    g = g.reindex([s for s in STATIONS if s in g.index] + ["ALL"])
    for c in ("comfort", "energy", "carbon"):
        g[c + "%"] = 100 * g[c] / g["score"]
    print(g.to_string(float_format=lambda v: f"{v:.4f}" if v < 1 else f"{v:.1f}"))
    print("\n  share of the TOTAL (all scenarios) loss by station:")
    tot = df["score"].sum()
    for s, v in df.groupby("station")["score"].sum().reindex(STATIONS).dropna().items():
        print(f"    {s:<10} {pct(v, tot):5.1f}%")
    print("\n  energy use per scenario (MWh over the episode), mean by station:")
    e = df.groupby("station")[["blower", "cooling", "pump", "gas"]].mean() / 1000
    print(e.reindex([s for s in STATIONS if s in e.index]).to_string(float_format=lambda v: f"{v:.1f}"))
    print("\n  per scenario (sorted by score):")
    print(df.sort_values("score", ascending=False)[["key", "score", "comfort", "energy", "carbon"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return df


# --------------------------------------------------------------------------- #
def sec2_violations(runs):
    print("\n" + "=" * 78)
    print("2. COMFORT VIOLATIONS: when, where, and how much is past the 5 K knee")
    print("=" * 78)
    tot_c = sum(d["comfort"] for d in runs)
    beyond, cold, hot = 0.0, 0.0, 0.0
    by_hour = np.zeros(24)
    by_dow = np.zeros(7)
    zone_rows = []
    for d in runs:
        T = d["T"]
        L = np.nan_to_num(d["z_loss"]) / T  # score units
        dev = d["z_dev"]
        beyond += L[dev > KNEE].sum()
        cold += L[d["cold"]].sum()
        hot += L[d["hot"]].sum()
        h = d["hour"].astype(int)
        np.add.at(by_hour, h, L.sum(axis=1))
        np.add.at(by_dow, d["dow"].astype(int), L.sum(axis=1))
        occ = d["z_occ"] > 0
        for j, zid in enumerate(d["zone_ids"]):
            if L[:, j].sum() <= 0:
                continue
            zone_rows.append(dict(
                scenario=d["key"], zone=str(zid), ahu=int(d["zone_ahu"][j]),
                loss=L[:, j].sum(), share_of_scen=pct(L[:, j].sum(), d["comfort"]),
                max_dev=float(np.nanmax(np.where(occ[:, j], dev[:, j], 0))),
                h_over5=float(((dev[:, j] > KNEE) & occ[:, j]).sum() * 300 / 3600),
                h_out=float(((dev[:, j] > 0) & occ[:, j]).sum() * 300 / 3600),
                side="cold" if L[d["cold"][:, j], j].sum() >= L[d["hot"][:, j], j].sum() else "hot",
            ))
    print(f"  comfort loss, all scenarios: {tot_c:.4f} (sum of per-scenario scores)")
    print(f"    from steps more than 5 K out : {pct(beyond, tot_c):5.1f}%")
    print(f"    cold side (below heating sp): {pct(cold, tot_c):5.1f}%")
    print(f"    hot side  (above cooling sp): {pct(hot, tot_c):5.1f}%")
    print("\n  comfort loss by hour of day (% of total):")
    print("    " + " ".join(f"{h:>4d}" for h in range(24)))
    print("    " + " ".join(f"{pct(v, tot_c):4.1f}" for v in by_hour))
    print("  by day of week (Mon..Sun, %): " +
          " ".join(f"{pct(v, tot_c):.1f}" for v in by_dow))
    zdf = pd.DataFrame(zone_rows).sort_values("loss", ascending=False)
    top = zdf.head(15)
    print(f"\n  top 15 zones of {len(zdf)} with any loss "
          f"(they carry {pct(top['loss'].sum(), tot_c):.1f}% of all comfort loss; "
          f"top 5% of zones carry {pct(zdf.head(max(1, len(zdf)//20))['loss'].sum(), tot_c):.1f}%):")
    print(top.to_string(index=False, float_format=lambda v: f"{v:.4f}" if v < 1 else f"{v:.1f}"))
    return zdf


# --------------------------------------------------------------------------- #
def sec3_offhours(runs):
    print("\n" + "=" * 78)
    print("3. OFF-HOURS (eco band) AND THE ECO -> COMFORT TRANSITION")
    print("=" * 78)
    rows = []
    for d in runs:
        T = d["T"]
        w = d["weights"]
        L = np.nan_to_num(d["z_loss"]).sum(axis=1) / T
        en = (w[1] * d["p_energy"] + w[2] * d["p_carbon"]) / T
        cm = d["comfort_mode"]
        occ = np.nansum(d["z_occ"], axis=1) > 0
        # policy's own reconstruction of the band (pid family): weekday 6-19
        mh, eh = d["meta"]["morning_start_hour"], d["meta"]["evening_start_hour"]
        pol_cm = (d["dow"] < 5) & (d["hour"] >= mh) & (d["hour"] < eh)
        # first 2 h of each comfort period
        start = np.flatnonzero(cm & ~np.r_[False, cm[:-1]])
        first2h = np.zeros(T, bool)
        for s in start:
            first2h[s:s + 24] = True
        first2h &= cm
        # Temperatures at the moment comfort starts
        dev_at_start = [np.nanmean(d["z_dev"][s]) for s in start]
        worst_at_start = [np.nanmax(d["z_dev"][s]) for s in start]
        rows.append(dict(
            station=d["station"], key=d["key"],
            eco_steps=pct((~cm).sum(), T),
            comfort_loss_eco=L[~cm].sum(), energy_eco=en[~cm].sum(),
            comfort_loss_comfort=L[cm].sum(), energy_comfort=en[cm].sum(),
            comfort_loss_first2h=L[first2h].sum(),
            occupied_in_eco_h=float((occ & ~cm).sum() * 300 / 3600),
            band_mismatch=pct((pol_cm != cm).sum(), T),
            mean_dev_at_start=float(np.mean(dev_at_start)) if start.size else 0.0,
            max_dev_at_start=float(np.mean(worst_at_start)) if start.size else 0.0,
            n_comfort_periods=int(start.size),
        ))
    df = pd.DataFrame(rows)
    g = df.groupby("station").mean(numeric_only=True).reindex(
        [s for s in STATIONS if s in set(df.station)])
    g.loc["ALL"] = df.mean(numeric_only=True)
    print(g[["eco_steps", "comfort_loss_eco", "energy_eco", "comfort_loss_comfort",
             "energy_comfort", "comfort_loss_first2h", "occupied_in_eco_h",
             "band_mismatch", "mean_dev_at_start", "max_dev_at_start"]]
          .to_string(float_format=lambda v: f"{v:.4f}" if abs(v) < 1 else f"{v:.1f}"))
    print("\n  columns: eco_steps = % of steps in the eco band; *_eco / *_comfort = "
          "score units spent in each mode;\n  comfort_loss_first2h = comfort loss in "
          "the first 2 h after each eco->comfort switch; occupied_in_eco_h = hours\n"
          "  with people present while the band is eco; band_mismatch = % steps where "
          "the weekday 6-19 rule\n  the pid family uses disagrees with the band the "
          "reward uses; *_dev_at_start = mean / worst zone\n  deviation (K) at the "
          "first comfort step.")
    return df


# --------------------------------------------------------------------------- #
def _classify(d, mask_side, cause_fns):
    T = d["T"]
    L = np.nan_to_num(d["z_loss"]) / T
    occ = d["z_occ"] > 0
    m = mask_side & occ & (L > 0)
    out = {}
    remaining = m.copy()
    for name, fn in cause_fns:
        c = remaining & fn(d)
        out[name] = L[c].sum()
        remaining &= ~c
    out["other"] = L[remaining].sum()
    return out


def sec4_cold(runs):
    print("\n" + "=" * 78)
    print("4. COLD-SIDE VIOLATIONS: is there enough reheat / hot water?")
    print("=" * 78)
    ahu_on = lambda d: d["a_run"][:, d["zone_ahu"]] > 0.5  # noqa: E731
    causes = [
        ("AHU off (no air, no reheat)", lambda d: ~ahu_on(d)),
        ("valve not full (<95%)", lambda d: d["z_reheat"] < 0.95),
        ("valve full, discharge at 35C cap", lambda d: d["z_discharge"] >= 308.0),
        ("valve full, water < max (setpoint reset low)",
         lambda d: (d["p_swsp"] < 349.0)[:, None] & np.ones_like(d["z_reheat"], bool)),
        ("valve full, water sp max, boiler lagging (>3K short)",
         lambda d: ((d["p_swsp"] - d["p_sws"]) > 3.0)[:, None] & np.ones_like(d["z_reheat"], bool)),
        ("everything at max (true capacity limit)", lambda d: np.ones_like(d["z_reheat"], bool)),
    ]
    rows = []
    for d in runs:
        r = _classify(d, d["cold"], causes)
        r.update(station=d["station"], key=d["key"])
        T = d["T"]
        heating = (d["p_swsp"] > 311)
        r["water_sp_at_max_%"] = pct((d["p_swsp"] >= 349).sum(), heating.sum() or 1)
        r["water_short_>3K_%"] = pct(((d["p_swsp"] - d["p_sws"]) > 3).sum(), T)
        r["min_oat_C"] = float(np.nanmin(d["p_oat"]) - 273.15)
        r["min_sat_C"] = float(np.nanmin(d["a_sat"]) - 273.15)
        rows.append(r)
    df = pd.DataFrame(rows)
    cols = [c for c, _ in causes] + ["other"]
    for st in [s for s in STATIONS if s in set(df.station)]:
        sub = df[df.station == st]
        tot = sub[cols].values.sum()
        if tot <= 0:
            continue
        print(f"\n  {st}: cold-side comfort loss {tot / len(sub):.4f} per scenario; by cause")
        for c in cols:
            print(f"    {c:<52} {pct(sub[c].sum(), tot):5.1f}%")
        print(f"    water setpoint at max while heating: {sub['water_sp_at_max_%'].mean():.0f}% "
              f"of heating steps; boiler >3 K short of sp: {sub['water_short_>3K_%'].mean():.1f}% "
              f"of steps; min OAT {sub['min_oat_C'].min():.0f} C; coldest AHU supply "
              f"{sub['min_sat_C'].min():.0f} C")
    return df


def sec5_hot(runs):
    print("\n" + "=" * 78)
    print("5. HOT-SIDE VIOLATIONS: damper or supply air temperature?")
    print("=" * 78)
    ahu_on = lambda d: d["a_run"][:, d["zone_ahu"]] > 0.5  # noqa: E731
    sat_sp = lambda d: d["a_sat_sp"][:, d["zone_ahu"]]  # noqa: E731
    sat = lambda d: d["a_sat"][:, d["zone_ahu"]]  # noqa: E731
    sp = lambda d: d["a_sp_sp"][:, d["zone_ahu"]]  # noqa: E731
    causes = [
        ("AHU off", lambda d: ~ahu_on(d)),
        ("reheat open while hot (>5%)", lambda d: d["z_reheat"] > 0.05),
        ("damper not full (<95%)", lambda d: d["z_damper"] < 0.95),
        ("SAT setpoint not at min (>286 K)", lambda d: sat_sp(d) > 286.0),
        ("SAT above setpoint (mixed air limited)", lambda d: sat(d) > sat_sp(d) + 0.5),
        ("fan pressure not max (<1900 Pa)", lambda d: sp(d) < 1900),
        ("everything at max (capacity limit)", lambda d: np.ones_like(d["z_damper"], bool)),
    ]
    rows = []
    for d in runs:
        r = _classify(d, d["hot"], causes)
        r.update(station=d["station"], key=d["key"])
        rows.append(r)
    df = pd.DataFrame(rows)
    cols = [c for c, _ in causes] + ["other"]
    for st in [s for s in STATIONS if s in set(df.station)]:
        sub = df[df.station == st]
        tot = sub[cols].values.sum()
        if tot <= 0:
            continue
        print(f"\n  {st}: hot-side comfort loss {tot / len(sub):.4f} per scenario; by cause")
        for c in cols:
            print(f"    {c:<45} {pct(sub[c].sum(), tot):5.1f}%")
    # Average-zone loop hides hot zones: how often is the AHU idle/weak while a
    # zone it serves is hot and the AHU's mean zone is in band?
    return df


# --------------------------------------------------------------------------- #
def plot_scenario(d, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T = d["T"]
    t = np.arange(T) * 300 / 86400.0  # days
    L = np.nan_to_num(d["z_loss"])
    j = int(np.argmax(L.sum(axis=0)))  # worst zone
    k = int(d["zone_ahu"][j])
    zid = str(d["zone_ids"][j])
    w = d["weights"]

    fig, ax = plt.subplots(6, 1, figsize=(16, 19), sharex=True)
    a = ax[0]
    temps = d["z_temp"] - 273.15
    a.fill_between(t, np.nanmin(temps, 1), np.nanmax(temps, 1), color="0.8", label="zone min-max")
    a.plot(t, np.nanmedian(temps, 1), color="0.4", lw=0.8, label="zone median")
    a.plot(t, temps[:, j], color="C3", lw=0.9, label=f"worst zone {zid}")
    a.plot(t, d["z_hsp"][:, j] - 273.15, "b--", lw=0.7, label="heating sp")
    a.plot(t, d["z_csp"][:, j] - 273.15, "r--", lw=0.7, label="cooling sp")
    a2 = a.twinx()
    a2.plot(t, d["p_oat"] - 273.15, color="C2", lw=0.6, alpha=0.6)
    a2.set_ylabel("outside air C", color="C2")
    a.set_ylabel("zone temp C")
    a.legend(loc="upper left", fontsize=8, ncol=5)
    a.set_title(f"{d['meta']['policy']} on {d['key']}: score {d['score']:.4f} "
                f"(comfort {d['comfort']:.4f}, energy {d['energy']:.4f}, carbon {d['carbon']:.4f})")

    a = ax[1]
    hr = 12  # 1 h rolling
    roll = lambda x: pd.Series(x).rolling(hr, min_periods=1).mean().values  # noqa: E731
    a.stackplot(t, roll(-w[0] * d["p_regret"]), roll(w[1] * d["p_energy"]),
                roll(w[2] * d["p_carbon"]), labels=["comfort", "energy", "carbon"],
                colors=["C3", "C0", "0.5"], alpha=0.8)
    a.set_ylabel("loss per step (1 h mean)")
    a.legend(loc="upper left", fontsize=8)

    a = ax[2]
    a.plot(t, d["z_dev"].max(1), color="C3", lw=0.6, label="max zone deviation K")
    a.plot(t, np.nanmean(d["z_dev"], 1), color="C1", lw=0.6, label="mean zone deviation K")
    a.axhline(KNEE, color="k", ls=":", lw=0.8, label="5 K knee")
    occ = np.nansum(d["z_occ"], 1)
    a2 = a.twinx()
    a2.fill_between(t, 0, occ, color="C2", alpha=0.15)
    a2.set_ylabel("occupancy", color="C2")
    a.set_ylabel("K out of band")
    a.legend(loc="upper left", fontsize=8)

    a = ax[3]
    a.plot(t, d["a_sat_sp"][:, k] - 273.15, color="C0", lw=0.6, label=f"AHU {k} SAT setpoint")
    a.plot(t, d["a_sat"][:, k] - 273.15, color="C1", lw=0.6, label=f"AHU {k} SAT actual")
    a.plot(t, d["z_discharge"][:, j] - 273.15, color="C3", lw=0.6, label=f"{zid} discharge")
    a.fill_between(t, 0, 5 * d["a_run"][:, k], color="k", alpha=0.1, label="AHU run (shaded)")
    a.set_ylabel("C")
    a.legend(loc="upper left", fontsize=8, ncol=4)

    a = ax[4]
    a.plot(t, d["z_damper"][:, j], color="C0", lw=0.6, label=f"{zid} damper")
    a.plot(t, d["z_reheat"][:, j], color="C3", lw=0.6, label=f"{zid} reheat valve")
    a.plot(t, d["a_sp_sp"][:, k] / 2000, color="0.5", lw=0.6, label="AHU static pressure / 2000 Pa")
    a.plot(t, d["a_recirc"][:, k], color="C2", lw=0.6, label="recirculation")
    a.set_ylabel("fraction")
    a.legend(loc="upper left", fontsize=8, ncol=4)

    a = ax[5]
    a.plot(t, d["p_swsp"] - 273.15, color="C3", lw=0.6, label="water setpoint")
    a.plot(t, d["p_sws"] - 273.15, color="C1", lw=0.6, label="water supply")
    a.plot(t, d["p_rws"] - 273.15, color="C0", lw=0.6, label="water return")
    a2 = a.twinx()
    a2.plot(t, d["p_gas_w"] / 1e3, color="0.5", lw=0.4, alpha=0.6)
    a2.set_ylabel("gas kW", color="0.5")
    a.set_ylabel("C")
    a.set_xlabel("day of episode")
    a.legend(loc="upper left", fontsize=8, ncol=3)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    name = d["key"].replace("/", "__")
    fig.savefig(out_dir / f"{name}_episode.png", dpi=90)
    plt.close(fig)

    # Heatmap of comfort loss: hour of day x day of episode, plus a zone x day map.
    days = T // 288
    if days >= 1:
        Ls = L[: days * 288].sum(1).reshape(days, 288)
        hourly = Ls.reshape(days, 24, 12).sum(2)
        zday = L[: days * 288].reshape(days, 288, -1).sum(1)
        order = np.argsort(-zday.sum(0))[:25]
        fig, ax = plt.subplots(1, 2, figsize=(16, 6))
        im = ax[0].imshow(hourly.T, aspect="auto", origin="lower", cmap="magma_r")
        ax[0].set_xlabel("day of episode")
        ax[0].set_ylabel("hour of day")
        ax[0].set_title("comfort loss by hour x day")
        plt.colorbar(im, ax=ax[0])
        im = ax[1].imshow(zday[:, order].T, aspect="auto", cmap="magma_r")
        ax[1].set_yticks(range(len(order)))
        ax[1].set_yticklabels([f"{d['zone_ids'][i]} (AHU {d['zone_ahu'][i]})" for i in order],
                              fontsize=7)
        ax[1].set_xlabel("day of episode")
        ax[1].set_title("comfort loss by zone x day (25 worst zones)")
        plt.colorbar(im, ax=ax[1])
        fig.suptitle(d["key"])
        fig.tight_layout()
        fig.savefig(out_dir / f"{name}_heatmap.png", dpi=90)
        plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", type=Path)
    ap.add_argument("--plots", type=Path, default=None)
    ap.add_argument("--n-worst", type=int, default=3)
    ap.add_argument("--report", type=Path, default=None)
    a = ap.parse_args(argv)

    files = sorted(a.traces.glob("*.npz"))
    if not files:
        print(f"no traces in {a.traces}")
        return 1
    runs = [load(f) for f in files]
    lengths = {d["T"] for d in runs}
    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f"{len(runs)} trace(s) of {runs[0]['meta']['policy']}, steps {sorted(lengths)}")
        sec1_breakdown(runs)
        sec2_violations(runs)
        sec3_offhours(runs)
        sec4_cold(runs)
        sec5_hot(runs)
    text = buf.getvalue()
    print(text)
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(text, encoding="utf-8")
    if a.plots:
        a.plots.mkdir(parents=True, exist_ok=True)
        for d in sorted(runs, key=lambda d: -d["score"])[: a.n_worst]:
            plot_scenario(d, a.plots)
            print(f"plotted {d['key']} -> {a.plots}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
