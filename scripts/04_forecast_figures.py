"""Figures for the identification results.

Outputs:
    figures/fig_forecast_example.png   25 ms Ip / I_sol forecasts along one validation shot
    figures/fig_nrmse_bars.png         plasma-phase vs all-window NRMSE per model
    figures/fig_error_by_phase.png     where the Ip error comes from (ramp-up / flat-top / termination)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ipctrl.data.preprocess import ShotData  # noqa: E402
from ipctrl.eval.windows import N_OUT, task21_windows  # noqa: E402
from ipctrl.models.baselines import ARXModel, PersistenceModel  # noqa: E402
from ipctrl.models.circuit import PlasmaModelA, TransformerModelAB  # noqa: E402
from ipctrl.models.common import gather, true_outputs  # noqa: E402

FIG, RES = ROOT / "figures", ROOT / "results"
SUPP = FIG / "supplementary"  # figures not used in the paper
SUPP.mkdir(parents=True, exist_ok=True)
from ipctrl import plotstyle as S  # noqa: E402

S.apply()
MODEL_COLOR = {"ARX (ridge)": S.C["orange"], "A+B: transformer circuit + NBI": S.C["blue"],
               "Persistence": S.C["grey"]}
SHOW = {
    "Persistence": "Persistence",
    "ARX (ridge)": "ARX (ridge)",
    "A+B: transformer circuit + NBI": "A+B transformer (ours)",
    "A2: plasma circuit (+ NBI + l_i-dependent inductance), measured V_loop": "A, measured $V_{loop}$ (ours)",
}


def load(sel, protocol, split):
    return [ShotData.from_npz(np.load(ROOT / "data/processed" / f"{s}.npz"))
            for s in sel.loc[(sel.protocol == protocol) & (sel.split == split), "shot_id"]]


def fig_forecast(models, sd):
    ks = task21_windows(sd).k
    ks = ks[:: 20]                      # one forecast every 20 ms
    fig, ax = plt.subplots(2, 1, figsize=(S.COL1, 2.9), sharex=True)
    ax[0].plot(sd.t, sd.ip / 1e3, color=S.C["text"], lw=0.8, label="measured")
    ax[1].plot(sd.t, sd.sol_current / 1e3, color=S.C["text"], lw=0.8, label="measured")
    for m in models:
        c = MODEL_COLOR.get(m.name, S.C["violet"])
        p = m.predict(sd, ks)
        tt = gather(sd.t, ks, 0, N_OUT)
        for j in range(ks.size):
            lab = SHOW.get(m.name, m.name) if j == 0 else None
            ax[0].plot(tt[j], p["ip"][j] / 1e3, color=c, lw=1.2, label=lab)
            if "sol_current" in p:
                ax[1].plot(tt[j], p["sol_current"][j] / 1e3, color=c, lw=1.2, label=lab)
    ax[0].set_ylabel(r"$I_p$ [kA]")
    ax[1].set_ylabel(r"$I_{sol}$ [kA]")
    ax[1].set_xlabel("time [s]")
    ax[0].legend(fontsize=6, loc="lower center", frameon=False)
    ax[0].set_title(f"25 ms forecasts every 20 ms, validation shot {sd.shot}")
    fig.align_ylabels(ax)
    m = sd.mask_plasma
    for a in ax:
        a.set_xlim(sd.t[m][0] - 0.01, sd.t[m][-1] + 0.03)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "fig_forecast_example.png")
    plt.close(fig)


def fig_bars():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, proto in zip(axes, ["random", "temporal"]):
        t = pd.read_csv(RES / f"nrmse_{proto}_val.csv", header=[0, 1], index_col=0)
        rows = [r for r in SHOW if r in t.index]
        x = np.arange(len(rows))
        ax.bar(x - 0.2, t.loc[rows, ("plasma", "ip")], 0.4, label="plasma phase")
        ax.bar(x + 0.2, t.loc[rows, ("all", "ip")], 0.4, label="all Task 2-1 windows")
        ax.set_xticks(x, [SHOW[r].replace(" (ours)", "\n(ours)") for r in rows], fontsize=7)
        ax.set_title(f"$I_p$ NRMSE, {proto} split (validation)")
    axes[0].set_ylabel("NRMSE")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(SUPP / "fig_nrmse_bars.png", dpi=200)
    plt.close(fig)


def fig_phase(models, shots):
    rows = []
    for sd in shots:
        ks = task21_windows(sd).k
        if not ks.size:
            continue
        y = true_outputs(sd, ks)["ip"]
        inside = gather(sd.mask_plasma.astype(float), ks, -1, N_OUT).min(1) > 0
        ip0 = sd.ip[ks - 1]
        first_flat = np.argmax(ip0 > 0.9 * np.nanmax(sd.ip))
        phase = np.where(~inside, "termination", np.where(np.arange(ks.size) < first_flat, "ramp-up", "flat-top"))
        for m in models:
            se = np.nanmean((m.predict(sd, ks)["ip"] - y) ** 2, 1)
            for ph in ["ramp-up", "flat-top", "termination"]:
                rows.append(dict(model=SHOW.get(m.name, m.name), phase=ph, sse=se[phase == ph].sum(), n=(phase == ph).sum()))
    df = pd.DataFrame(rows).groupby(["model", "phase"])[["sse", "n"]].sum()
    df["share"] = df.sse / df.groupby(level=0).sse.transform("sum")
    df["rmse_kA"] = np.sqrt(df.sse / df.n) / 1e3
    df.to_csv(RES / "ip_error_by_phase_random_val.csv")
    order = ["ramp-up", "flat-top", "termination"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    names = [SHOW.get(m.name, m.name) for m in models]
    x = np.arange(len(names))
    bottom = np.zeros(len(names))
    for ph in order:
        v = np.array([df.loc[(n, ph), "share"] for n in names])
        ax[0].bar(x, v, bottom=bottom, label=ph)
        bottom += v
    ax[0].set_xticks(x, [n.replace(" (ours)", "\n(ours)") for n in names], fontsize=7)
    ax[0].set_ylabel("share of squared $I_p$ error")
    ax[0].legend(fontsize=7)
    w = 0.8 / len(order)
    for i, ph in enumerate(order):
        ax[1].bar(x + (i - 1) * w, [df.loc[(n, ph), "rmse_kA"] for n in names], w, label=ph)
    ax[1].set_xticks(x, [n.replace(" (ours)", "\n(ours)") for n in names], fontsize=7)
    ax[1].set_ylabel("RMSE [kA]")
    n_win = df.xs(names[0], level=0).n
    ax[1].set_title(f"windows: " + ", ".join(f"{p} {int(n_win[p])}" for p in order), fontsize=8)
    fig.tight_layout()
    fig.savefig(SUPP / "fig_error_by_phase.png", dpi=200)
    plt.close(fig)
    print(df.round(3))


def main(example=None):
    sel = pd.read_csv(ROOT / "data/selection.csv")
    train, val = load(sel, "random", "train"), load(sel, "random", "val")
    wtrain = [task21_windows(s).k for s in train]
    models = [PersistenceModel(), ARXModel().fit(train, wtrain), TransformerModelAB(True).fit(train),
              PlasmaModelA("A2").fit(train)]
    sd = next((s for s in val if s.nbi_available and s.mask_plasma.sum() * 2.5e-4 > 0.3), val[0]) \
        if example is None else next(s for s in val if s.shot == example)
    fig_forecast(models[1:3] + models[:1], sd)
    fig_bars()
    fig_phase(models, val)


if __name__ == "__main__":
    main()
