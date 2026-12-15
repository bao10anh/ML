#!/usr/bin/env python3
"""Build the report's figures, tables and numbers from the experiment outputs.

    .venv/Scripts/python paper/make_figures.py            # every input must be complete
    .venv/Scripts/python paper/make_figures.py --partial  # draft from whatever has finished

Every number the report quotes comes from here, so the text cannot drift from
the data. The report's subject is v5a, the final submission (Kaggle public
0.01239). Reads (never writes):

  paper/kaggle_scores.csv                         public leaderboard score of every notebook
  experiments/results/v5a_train_8640.csv          v5a, 30 train scenarios x 8640 steps
  experiments/results/transfer_train.csv          v1, 30 train scenarios x 8640 steps
  experiments/results/v5a_val_8640.csv            v5a on the validation scenarios
  experiments/results/val_v1_vs_pid_water.csv     v1 and pid_water on the same scenarios
  experiments/baselines/train_*8640*.csv          baselines re-run on the current simulator
  baseline_returns.json                           starter-kit baseline returns (older simulator)
  experiments/results/{v4,v5}_{train,tune}_1wk.csv, ablation_v3_tune_1wk.csv
                                                  one-week screens of every version
  experiments/traces/{v5_v4c_train,v5a_train}/    one-week traces of v4c and v5a

Writes:

  paper/figures/fig_kaggle.pdf          public score of every submitted version
  paper/figures/fig_vs_baseline.pdf     per-scenario score, v1 and v5a against the best baseline
  paper/figures/fig_loss_by_station.pdf v5a's loss split into comfort / energy / carbon
  paper/figures/fig_setback.pdf         one cold week, v4c against v5a (the v5 change)
  paper/generated/numbers.tex           \\newcommand macros for every quoted number
  paper/generated/tab_versions.tex      Table: versions, Kaggle and local one-week scores
  paper/generated/tab_calib.tex         Table: Kaggle change against train and TUNE changes
  paper/generated/tab_baselines.tex     Table: v5a and v1 against the four baselines
  paper/generated/tab_stations.tex      Table: v5a per station
  paper/generated/tab_config.tex        Table: v5a's constants
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
OUT_FIG = ROOT / "paper" / "figures"
OUT_GEN = ROOT / "paper" / "generated"
STEPS = 8640
WEEK = 2016
STATIONS = ["fairbanks", "denver", "atlanta", "phoenix", "singapore"]
BASELINES = ["pid_water", "fixed_setpoint", "pid", "bang_bang"]
FINAL = "experiments.variants:V5A"

# Policy name of every version in the one-week screens: (train csv, TUNE csv, name).
# v5a was screened as V5_RF and v5 as V5_RFC: the same configurations
# (experiments/NOTES.md, "Kiểm tra đóng gói").
SCREENS = {
    "v2": ("v4_train_1wk", "ablation_v3_tune_1wk", "transfer_v2"),
    "v3a": ("v4_train_1wk", "ablation_v3_tune_1wk", "experiments.variants:V3A"),
    "v3b": ("v4_train_1wk", "ablation_v3_tune_1wk", "experiments.variants:V3B"),
    "v3c": ("v4_train_1wk", "ablation_v3_tune_1wk", "experiments.variants:V3C"),
    "v4": ("v4_train_1wk", "v4_tune_1wk", "transfer_v4"),
    "v4c": ("v4_train_1wk", "v4_tune_1wk", "experiments.variants:V4_V3C"),
    "v5": ("v5_train_1wk", "v5_tune_1wk", "experiments.variants:V5_RFC"),
    "v5a": ("v5_train_1wk", "v5_tune_1wk", "experiments.variants:V5_RF"),
}
LABEL = {"v2": "v2", "v3a": "v3a", "v3b": "v3b", "v3c": "v3c", "v4": "v4",
         "v4c": "v4c", "v5": "v5", "v5a": "v5a (final)"}

# Reference palette (dataviz skill, light mode). Slots 1-3 validate all-pairs:
# node scripts/validate_palette.js "#257de0,#f47230,#00b894" --pairs all.
SERIES = ["#257de0", "#f47230", "#00b894"]
INK, INK2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
CONTEXT = "#9a9a9a"   # the comparison series (v4c, v1): recessive gray
SURFACE = "#ffffff"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "text.color": INK,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "grid.linestyle": "-",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

PARTIAL = False
PREVIEW = None   # --preview DIR: also write PNG copies there, to look at


def save(fig, name: str) -> None:
    fig.savefig(OUT_FIG / f"{name}.pdf")
    if PREVIEW:
        fig.savefig(Path(PREVIEW) / f"{name}.png", dpi=200)


def need(cond: bool, msg: str) -> None:
    if cond:
        return
    if PARTIAL:
        print(f"WARNING (partial draft): {msg}", file=sys.stderr)
    else:
        raise SystemExit(f"incomplete input: {msg} (use --partial for a draft)")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f) if not r.get("error")]


def key(r: dict) -> str:
    return f"{r['building']}/{r['weather']}"


def runs(path: Path, policy: str, steps: int = STEPS) -> dict[str, dict]:
    return {key(r): r for r in read_csv(path)
            if r["policy"] == policy and int(r["steps"]) == steps}


def score(r: dict) -> float:
    return float(r["score"])


def load_kaggle() -> dict[str, dict]:
    rows = read_csv(ROOT / "paper" / "kaggle_scores.csv")
    return {r["version"]: {**r, "public_score": float(r["public_score"])} for r in rows}


def load_screens() -> dict[str, dict[str, float]]:
    """Mean one-week score of every version on train (30) and TUNE (10)."""
    sets = {"train": {}, "tune": {}}
    for v, (tr, tu, pol) in SCREENS.items():
        sets["train"][v] = runs(RES / f"{tr}.csv", pol, WEEK)
        sets["tune"][v] = runs(RES / f"{tu}.csv", pol, WEEK)
    out = {}
    for name, per_v in sets.items():
        common = set.intersection(*(set(d) for d in per_v.values()))
        want = 30 if name == "train" else 10
        need(len(common) == want, f"{name} screens share {len(common)} scenarios, want {want}")
        for v, d in per_v.items():
            out.setdefault(v, {})[name] = float(np.mean([score(d[k]) for k in common]))
            out[v][f"n_{name}"] = len(common)
    return out


def load_train():
    v5a = runs(RES / "v5a_train_8640.csv", FINAL)
    v1 = runs(RES / "transfer_train.csv", "transfer")
    need(len(v1) == 30, f"v1 has {len(v1)}/30 train rows")
    need(len(v5a) == 30, f"v5a has {len(v5a)}/30 train rows")
    shipped = json.load(open(ROOT / "baseline_returns.json"))
    rerun: dict[str, dict[str, float]] = {}
    for f in sorted((ROOT / "experiments" / "baselines").glob("train_*8640*.csv")):
        for r in read_csv(f):
            if int(r["steps"]) == STEPS:
                rerun.setdefault(key(r), {})[r["policy"]] = score(r)
    keys = sorted(v1)
    base, src = {}, {}
    for k in keys:
        base[k], src[k] = {}, {}
        for p in BASELINES:
            if p in rerun.get(k, {}):
                base[k][p], src[k][p] = rerun[k][p], "rerun"
            else:
                base[k][p], src[k][p] = abs(shipped[k][p]) / STEPS, "shipped"
    return keys, v1, v5a, base, src


def load_val():
    v1, pw = {}, {}
    for r in read_csv(RES / "val_v1_vs_pid_water.csv"):
        if int(r["steps"]) == STEPS:
            (v1 if r["policy"] == "transfer" else pw)[key(r)] = score(r)
    v5a = {k: score(r) for k, r in runs(RES / "v5a_val_8640.csv", FINAL).items()}
    keys = sorted(set(v1) & set(pw))
    need(all(k in v5a for k in keys), f"v5a has {sum(k in v5a for k in keys)}/{len(keys)} val rows")
    keys = [k for k in keys if k in v5a] or keys
    return keys, v1, pw, v5a


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def fig_kaggle(kag):
    order = ["v2", "v3c", "v3a", "v3b", "v4", "v4c", "v5", "v5a"]
    vals = np.array([kag[v]["public_score"] for v in order])
    fig, ax = plt.subplots(figsize=(3.3, 2.15))
    y = np.arange(len(order))[::-1]
    colors = [SERIES[0] if v == "v5a" else CONTEXT for v in order]
    ax.barh(y, vals, height=0.62, color=colors, edgecolor=SURFACE, linewidth=1.0)
    for yy, v, s in zip(y, order, vals):
        d = 100 * (s / kag["v2"]["public_score"] - 1)
        txt = f"{s:.5f}" + ("" if v == "v2" else f"  ({d:+.1f}%)".replace("-", "−"))
        ax.text(s + 0.0002, yy, txt, va="center", fontsize=7, color=INK)
    ax.set_yticks(y, [LABEL[v] for v in order])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, vals.max() * 1.42)
    ax.set_xlabel("Kaggle public score (lower is better)")
    ax.grid(True, axis="x")
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    save(fig, "fig_kaggle")
    plt.close(fig)


def fig_vs_baseline(keys, v1, v5a, base):
    x = np.array([min(base[k].values()) for k in keys])
    fig, ax = plt.subplots(figsize=(2.9, 2.75))
    lo, hi = 1.5e-3, 0.3
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=1.1, ls=(0, (6, 4)), zorder=1)
    ax.text(lo * 1.5, lo * 1.5 * 1.2, "no improvement (y = x)", color=INK2, fontsize=7,
            rotation=45, ha="left", va="bottom", rotation_mode="anchor")
    for f in (2, 10):
        ax.plot([lo, hi], [lo / f, hi / f], color=AXIS, lw=0.7, zorder=0)
    y1 = np.array([score(v1[k]) for k in keys])
    ax.scatter(x, y1, s=20, color=CONTEXT, edgecolor=SURFACE, linewidth=1.0, zorder=2,
               label="v1")
    ks = [k for k in keys if k in v5a]
    if ks:
        xs = np.array([min(base[k].values()) for k in ks])
        y5 = np.array([score(v5a[k]) for k in ks])
        ax.scatter(xs, y5, s=22, color=SERIES[0], edgecolor=SURFACE, linewidth=1.0,
                   zorder=3, label="v5a (final)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("best baseline score (per scenario)")
    ax.set_ylabel("TransferPolicy score")
    ax.grid(True, which="major")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", handletextpad=0.2)
    save(fig, "fig_vs_baseline")
    plt.close(fig)


def station_table(rows: dict[str, dict]):
    out = {}
    total = sum(score(r) for r in rows.values())
    for st in STATIONS:
        rs = [r for r in rows.values() if r["station"] == st]
        if not rs:
            continue
        out[st] = {c: float(np.mean([float(r[c]) for r in rs]))
                   for c in ("score", "comfort_loss", "energy_loss", "carbon_loss")}
        out[st]["n"] = len(rs)
        out[st]["share"] = sum(score(r) for r in rs) / total
    return out


def fig_loss_by_station(st_rows):
    order = sorted(st_rows, key=lambda s: st_rows[s]["score"])  # largest on top
    parts = [("comfort_loss", "comfort"), ("energy_loss", "energy cost"),
             ("carbon_loss", "carbon")]
    fig, ax = plt.subplots(figsize=(5.4, 1.75))
    ypos = np.arange(len(order))
    left = np.zeros(len(order))
    for (col, label), color in zip(parts, SERIES):
        vals = np.array([st_rows[s][col] for s in order])
        ax.barh(ypos, vals, left=left, height=0.56, color=color, edgecolor=SURFACE,
                linewidth=1.2, label=label)
        left += vals
    for yy, s in zip(ypos, order):
        ax.text(left[yy] + 0.0003, yy, f"{st_rows[s]['score']:.4f}", va="center",
                fontsize=7, color=INK)
    ax.set_yticks(ypos, [s.capitalize() for s in order])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("mean score over the station's 6 scenarios (lower is better)")
    ax.set_xlim(0, max(left) * 1.18)
    ax.grid(True, axis="x")
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.legend(ncol=3, loc="lower right", bbox_to_anchor=(1.0, 1.0), handlelength=1.0,
              columnspacing=1.2)
    save(fig, "fig_loss_by_station")
    plt.close(fig)


def fig_setback(scenario: str):
    """One week of a cold scenario, v4c against v5a: the v5 change at work."""
    fa = ROOT / "experiments/traces/v5_v4c_train" / f"{scenario}.npz"
    fb = ROOT / "experiments/traces/v5a_train" / f"{scenario}.npz"
    need(fa.exists() and fb.exists(), f"traces for {scenario}")
    if not (fa.exists() and fb.exists()):
        return {}
    a, b = np.load(fa, allow_pickle=False), np.load(fb, allow_pickle=False)
    meta = json.loads(str(a["meta"]))
    n = min(len(a["hour"]), len(b["hour"]))
    t = np.arange(n) / 288.0                                     # days
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    lo_c = meta["comfort_temp_window"][0] - 273.15
    lo_e = meta["eco_temp_window"][0] - 273.15

    fig, axes = plt.subplots(2, 1, figsize=(5.4, 2.9), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.3, 1.0], hspace=0.15))
    ax = axes[0]
    for d, lab, col, lw in ((a, "v4c", CONTEXT, 1.1), (b, "v5a", SERIES[0], 1.3)):
        ax.plot(t, d["z_temp"][:n].mean(1) - 273.15, color=col, lw=lw, label=lab)
    ax.axhline(lo_c, color=INK2, lw=0.9, ls=(0, (6, 4)), label="comfort band, lower edge")
    ax.axhline(lo_e, color=INK2, lw=0.9, ls=(0, (2, 3)), label="setback band, lower edge")
    ax.set_ylabel("mean zone air (°C)")
    ax.legend(loc="lower left", ncol=4, bbox_to_anchor=(0.0, 1.0), handlelength=1.8,
              columnspacing=1.0)
    oat = float(np.mean(a["p_oat"][:n]) - 273.15)

    ax = axes[1]
    for d, col, lw in ((a, CONTEXT, 1.0), (b, SERIES[0], 1.1)):
        ax.plot(t, d["p_gas_w"][:n] / 1000.0, color=col, lw=lw)
    ax.set_ylabel("boiler gas (kW)")
    ax.set_ylim(bottom=0)
    dow0 = int(a["dow"][0])
    ticks = np.arange(0, int(t[-1]) + 1)
    h0 = float(a["hour"][0])
    ax.set_xticks(ticks - h0 / 24.0 + (1.0 if h0 > 0 else 0.0))
    ax.set_xticklabels([days[(dow0 + i + (1 if h0 > 0 else 0)) % 7] for i in ticks])
    ax.set_xlim(0, t[-1])
    for x in axes:
        x.grid(True)
        x.set_axisbelow(True)
    fig.align_ylabels(axes)
    save(fig, "fig_setback")
    plt.close(fig)

    gas_a = float(a["p_gas_w"][:n].sum())
    gas_b = float(b["p_gas_w"][:n].sum())
    ra, rb = float(a["p_reward"][:n].sum()), float(b["p_reward"][:n].sum())
    empty = a["z_occ"][:n].sum(1) <= 0
    return dict(
        setbackScenario=scenario.replace("__", " / ").replace("_", r"\_"),
        setbackOat=f"${oat:.0f}$",
        setbackGasPct=f"{100 * (gas_b / gas_a - 1):.1f}".replace("-", "$-$"),
        setbackScorePct=f"{100 * (rb / ra - 1):.1f}".replace("-", "$-$"),
        setbackMinA=f"{float(np.min(a['z_temp'][:n].mean(1)[empty]) - 273.15):.1f}",
        setbackMinB=f"{float(np.min(b['z_temp'][:n].mean(1)[empty]) - 273.15):.1f}",
    )


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def pct(a: float, b: float) -> str:
    return f"{100 * (a / b - 1):+.1f}\\%".replace("-", "$-$").replace("+", "$+$")


def write_versions(kag, scr):
    order = ["v2", "v3a", "v3b", "v3c", "v4", "v4c", "v5", "v5a"]
    desc = {
        "v2": "base controller (Section~\\ref{sec:method})",
        "v3a": "v2 + stable zone loops",
        "v3b": "v2 + cooling aim 0.15",
        "v3c": "v2 + hot-water supply",
        "v4": "v3a + v3b + heating aim, per-zone pre-heat, short-zone guard, days off",
        "v4c": "v4 + v3c",
        "v5": "v4c + deeper empty-building setback, heating and cooling",
        "v5a": "v4c + deeper empty-building setback, heating only",
    }
    k2, t2, u2 = kag["v2"]["public_score"], scr["v2"]["train"], scr["v2"]["tune"]
    lines = [r"\begin{tabular}{l@{\hspace{0.6em}}p{4.3cm}rrrrrr}", r"\toprule",
             r" & & \multicolumn{2}{c}{Kaggle public} & \multicolumn{2}{c}{Train, 1 week}"
             r" & \multicolumn{2}{c}{TUNE, 1 week} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
             r"Version & Change & Score & vs v2 & Score & vs v2 & Score & vs v2 \\",
             r"\midrule"]
    for v in order:
        k, t, u = kag[v]["public_score"], scr[v]["train"], scr[v]["tune"]
        name = r"\textbf{v5a}" if v == "v5a" else v
        ks = rf"\textbf{{{k:.5f}}}" if v == "v5a" else f"{k:.5f}"
        cells = [name, desc[v], ks, "" if v == "v2" else pct(k, k2),
                 f"{t:.5f}", "" if v == "v2" else pct(t, t2),
                 f"{u:.5f}", "" if v == "v2" else pct(u, u2)]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT_GEN / "tab_versions.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_calibration(kag, scr):
    """Kaggle change against the train and TUNE changes, per step of the history.

    Writing the Kaggle change as w * train + (1 - w) * TUNE gives each change
    its weight w on the training buildings.
    """
    steps = [("v3a", "v2", "stable zone loops"), ("v3b", "v2", "cooling aim"),
             ("v4", "v2", "v4 bundle"), ("v3c", "v2", "hot-water supply"),
             ("v4c", "v4", "hot-water supply"), ("v5a", "v4c", "deeper heating setback"),
             ("v5", "v5a", "cooling setback")]
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Change & Versions & Kaggle & Train & TUNE & $w$ \\", r"\midrule"]
    ws = {}
    for a, b, name in steps:
        dk = 100 * (kag[a]["public_score"] / kag[b]["public_score"] - 1)
        dt = 100 * (scr[a]["train"] / scr[b]["train"] - 1)
        du = 100 * (scr[a]["tune"] / scr[b]["tune"] - 1)
        w = (dk - du) / (dt - du)
        ws[(a, b)] = w
        f = lambda x: f"{x:+.1f}\\%".replace("-", "$-$").replace("+", "$+$")  # noqa: E731
        wt = f"{w:.2f}".replace("-", "$-$")
        lines.append(f"{name} & {a} vs {b} & {f(dk)} & {f(dt)} & {f(du)} & {wt}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT_GEN / "tab_calib.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ws


def write_baselines(keys, v1, v5a, base, src, val):
    vkeys, vv1, vpw, vv5 = val
    lines = [r"\begin{tabular}{lrrr}", r"\toprule",
             r"Policy & Train: mean $\downarrow$ & Train: worst $\downarrow$"
             r" & Validation: mean $\downarrow$ \\", r"\midrule"]

    def row(name, s, vmean=None, bold=False):
        if not len(s):
            s = [float("nan")]
        m = f"{np.mean(s):.5f}"
        if bold:
            name, m = rf"\textbf{{{name}}}", rf"\textbf{{{m}}}"
        vm = "--" if vmean is None else f"{vmean:.5f}"
        return f"{name} & {m} & {max(s):.4f} & {vm} \\\\"

    ks = [k for k in keys if k in v5a]
    lines.append(row("TransferPolicy v5a (final)", [score(v5a[k]) for k in ks],
                     np.mean([vv5[k] for k in vkeys if k in vv5]) if vv5 else None, True))
    lines.append(row("TransferPolicy v1", [score(v1[k]) for k in keys],
                     np.mean([vv1[k] for k in vkeys])))
    for p in BASELINES:
        s = [base[k][p] for k in keys]
        mark = "" if all(src[k][p] == "rerun" for k in keys) else r"$^\dagger$"
        name = rf"\texttt{{{p.replace('_', r'\_')}}}{mark}"
        lines.append(row(name, s, np.mean([vpw[k] for k in vkeys]) if p == "pid_water" else None))
    best = [min(base[k].values()) for k in keys]
    lines.append(r"\midrule")
    lines.append(f"Best baseline per scenario & {np.mean(best):.5f} & {max(best):.4f} & -- \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT_GEN / "tab_baselines.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_stations(st_rows, rows):
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Station & Score $\downarrow$ & Comfort & Energy cost & Carbon & Share of total loss \\",
             r"\midrule"]
    for st in sorted(st_rows, key=lambda s: -st_rows[s]["score"]):
        r = st_rows[st]
        lines.append(rf"{st.capitalize()} & {r['score']:.4f} & {r['comfort_loss']:.4f} & "
                     rf"{r['energy_loss']:.4f} & {r['carbon_loss']:.4f} & {100 * r['share']:.0f}\% \\")
    allr = {c: np.mean([float(r[c]) for r in rows.values()])
            for c in ("score", "comfort_loss", "energy_loss", "carbon_loss")}
    lines += [r"\midrule",
              rf"All {len(rows)} & {allr['score']:.4f} & {allr['comfort_loss']:.4f} & "
              rf"{allr['energy_loss']:.4f} & {allr['carbon_loss']:.4f} & 100\% \\",
              r"\bottomrule", r"\end{tabular}"]
    (OUT_GEN / "tab_stations.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def final_config() -> tuple[dict, dict]:
    """v5a's effective constants: the policy file's defaults plus the V5A overrides."""
    sys.path.insert(0, str(ROOT))
    from experiments import variants  # noqa: E402
    from smart_buildings.baselines.transfer_policy import DEFAULT_CONFIG
    cfg = {**DEFAULT_CONFIG, **variants.V5A.overrides}
    changed = {k: v for k, v in variants.V5A.overrides.items() if DEFAULT_CONFIG[k] != v}
    return cfg, changed


def write_config_table(cfg: dict):
    # The three v5 switches that were screened and left off are listed in the
    # text, not here: at 0 they do nothing.
    off = {"NIGHT_CYCLE_K", "NIGHT_CYCLE_COOL", "SAT_MIXED_START", "COOL_I_RESET"}
    items = [(k, v) for k, v in cfg.items() if k not in off]
    half = (len(items) + 1) // 2
    cols = [items[:half], items[half:]]
    lines = [r"\begin{tabular}{lr@{\hspace{2.5em}}lr}", r"\toprule",
             r"Constant & Value & Constant & Value \\", r"\midrule"]
    for i in range(half):
        cells = []
        for col in cols:
            if i < len(col):
                k, v = col[i]
                cells += [rf"\texttt{{{k.replace('_', r'\_')}}}", f"{v:g}"]
            else:
                cells += ["", ""]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT_GEN / "tab_config.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(items), len(off)


def write_numbers(nums: dict):
    out = ["% Generated by paper/make_figures.py -- do not edit by hand."]
    for name, val in nums.items():
        out.append(rf"\newcommand{{\{name}}}{{{val}}}")
    (OUT_GEN / "numbers.tex").write_text("\n".join(out) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
def main():
    global PARTIAL, PREVIEW
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true",
                    help="build a draft from whatever runs have finished")
    ap.add_argument("--preview", default=None, help="also write PNG copies to this folder")
    args = ap.parse_args()
    PARTIAL, PREVIEW = args.partial, args.preview
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_GEN.mkdir(parents=True, exist_ok=True)
    for old in ("fig_v1_vs_baseline.pdf", "fig_trace_fairbanks.pdf"):
        (OUT_FIG / old).unlink(missing_ok=True)

    kag = load_kaggle()
    scr = load_screens()
    keys, v1, v5a, base, src = load_train()
    val = load_val()

    fig_kaggle(kag)
    fig_vs_baseline(keys, v1, v5a, base)
    final_rows = v5a if v5a else v1
    st_rows = station_table(final_rows)
    fig_loss_by_station(st_rows)
    sb = fig_setback("building_train_2__fairbanks_2")
    write_versions(kag, scr)
    ws = write_calibration(kag, scr)
    write_baselines(keys, v1, v5a, base, src, val)
    write_stations(st_rows, final_rows)
    cfg, changed = final_config()
    n_config, n_off = write_config_table(cfg)

    tex = lambda s: s.replace("_", r"\_")  # noqa: E731
    ks = [k for k in keys if k in v5a]
    f5 = np.array([score(v5a[k]) for k in ks]) if ks else np.array([np.nan])
    f1 = np.array([score(v1[k]) for k in ks]) if ks else np.array([np.nan])
    best = np.array([min(base[k].values()) for k in ks]) if ks else np.array([np.nan])
    pw = np.array([base[k]["pid_water"] for k in ks]) if ks else np.array([np.nan])
    worst_k = ks[int(np.argmax(f5))] if ks else "?"
    tot = {c: np.mean([float(r[c]) for r in final_rows.values()])
           for c in ("score", "comfort_loss", "energy_loss", "carbon_loss")}
    pol_ms = [1000 * float(r["policy_seconds"]) / int(r["steps"]) for r in final_rows.values()]
    n_pw_rerun = sum(src[k]["pid_water"] == "rerun" for k in keys)
    n_pid_rerun = sum(src[k]["pid"] == "rerun" and src[k]["bang_bang"] == "rerun" for k in keys)
    vkeys, vv1, vpw, vv5 = val
    vk5 = [k for k in vkeys if k in vv5]
    v5v = np.array([vv5[k] for k in vk5]) if vk5 else np.array([np.nan])
    vpwv = np.array([vpw[k] for k in vk5]) if vk5 else np.array([np.nan])
    v1v = np.array([vv1[k] for k in vk5]) if vk5 else np.array([np.nan])
    kv = lambda v: kag[v]["public_score"]  # noqa: E731
    kd = lambda a, b, n=1: f"{100 * (1 - kv(a) / kv(b)):.{n}f}"  # noqa: E731  reduction, %
    sd = lambda a, b, s: f"{100 * (1 - scr[a][s] / scr[b][s]):.1f}"  # noqa: E731

    nums = {
        # Kaggle
        "kagFinal": f"{kv('v5a'):.5f}",
        "kagVFive": f"{kv('v5'):.5f}",
        "kagVTwo": f"{kv('v2'):.5f}",
        "kagVFourC": f"{kv('v4c'):.5f}",
        "kagVFour": f"{kv('v4'):.5f}",
        "kagRedVTwo": kd("v5a", "v2"),
        "kagRedVFourC": kd("v5a", "v4c", 2),
        "kagCoolFloatPct": f"{100 * (kv('v5') / kv('v5a') - 1):.2f}",
        "kagNSubmitted": f"{len(kag)}",
        "wComfortLo": f"{min(ws[k] for k in [('v3a', 'v2'), ('v3b', 'v2'), ('v4', 'v2')]):.2f}",
        "wComfortHi": f"{max(ws[k] for k in [('v3a', 'v2'), ('v3b', 'v2'), ('v4', 'v2')]):.2f}",
        "wWater": f"{ws[('v3c', 'v2')]:.2f}",
        "wSetback": f"{ws[('v5a', 'v4c')]:.2f}",
        # local one-week screens
        "scrTrainRedVTwo": sd("v5a", "v2", "train"),
        "scrTuneRedVTwo": sd("v5a", "v2", "tune"),
        "scrTrainCoolFloat": sd("v5", "v5a", "train"),
        "scrTuneCoolFloat": sd("v5", "v5a", "tune"),
        # full train episodes
        "finTrainScore": f"{tot['score']:.5f}",
        "finTrainWorst": f"{np.max(f5):.4f}",
        "finWorstScenario": tex(worst_k),
        "finComfortPct": f"{100 * tot['comfort_loss'] / tot['score']:.0f}",
        "finEnergyPct": f"{100 * tot['energy_loss'] / tot['score']:.0f}",
        "finCarbonPct": f"{100 * tot['carbon_loss'] / tot['score']:.0f}",
        "finVsVOneRed": f"{100 * (1 - np.mean(f5) / np.mean(f1)):.0f}",
        "finVsVOneWins": f"{int((f5 < f1).sum())}",
        "finWins": f"{int((f5 < best).sum())}",
        "finN": f"{len(ks)}",
        "finBestRatio": f"{np.mean(best) / np.mean(f5):.1f}",
        "finMedianRatio": f"{np.median(best / f5):.1f}",
        "finPidWaterRatio": f"{np.mean(pw) / np.mean(f5):.1f}",
        "bestBaseline": f"{np.mean(best):.5f}",
        "nPidWaterRerun": f"{n_pw_rerun}",
        "nDaggerRerun": f"{n_pid_rerun}",
        "fairbanksShare": f"{100 * st_rows.get('fairbanks', {}).get('share', float('nan')):.0f}",
        "vOneTrainScore": f"{np.mean([score(r) for r in v1.values()]):.5f}",
        # validation
        "valN": f"{len(vk5)}",
        "valFinal": f"{np.mean(v5v):.4f}",
        "valVOne": f"{np.mean(v1v):.4f}",
        "valPidWater": f"{np.mean(vpwv):.4f}",
        "valWins": f"{int((v5v < vpwv).sum())}",
        "valRatio": f"{np.mean(vpwv) / np.mean(v5v):.1f}",
        # runtime
        "policyMsMean": f"{np.mean(pol_ms):.2f}",
        "policyMsMax": f"{max(float(r['policy_ms_max']) for r in final_rows.values()):.0f}",
        # config
        "nConfig": f"{n_config}",
        "nConfigOff": f"{n_off}",
        **sb,
    }
    write_numbers(nums)
    for k, v in nums.items():
        print(f"{k:22s} {v}")
    print("v5a overrides vs live defaults:", changed)
    print("figures:", ", ".join(p.name for p in sorted(OUT_FIG.glob("*.pdf"))))


if __name__ == "__main__":
    main()
