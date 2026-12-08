"""Report-style versions of the figures that need data or simulation.

Re-uses the models/controllers of scripts 07 and 08 (same seeds, same chosen gains,
read back from results/closed_loop_test.csv), so numbers match the result tables.

Outputs:
    figures/fig_data_example.png        one MAST shot: Ip and reference, loop voltage, NBI power
    figures/fig_online_resistance.png   online R_p estimate on one shot + per-shot ohmic vs NBI medians
    figures/fig_pareto.png              closed-loop error vs actuator activity (tuning sweep)
    figures/fig_closed_loop_example.png drift scenario on one test shot
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ipctrl import plotstyle as S  # noqa: E402
from ipctrl.control.adaptive import NominalModel  # noqa: E402
from ipctrl.control.plant import make_plant, simulate  # noqa: E402
from ipctrl.models.circuit import PlasmaModelA  # noqa: E402

FIG, RES = ROOT / "figures", ROOT / "results"
C = S.C


def _module(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OE = _module("online_est", "07_online_estimation.py")
CL = _module("closed_loop", "08_closed_loop.py")
S.apply()   # after importing the scripts (they set their own rcParams)


def shade(ax, sd, label=None):
    m = sd.mask_plasma
    ax.axvspan(sd.t[m][0], sd.t[m][-1], color=C["shade"], zorder=0, lw=0, label=label)


def fig_data_example(sd):
    fig, ax = plt.subplots(3, 1, figsize=(S.COL1, 3.3), sharex=True,
                           gridspec_kw=dict(height_ratios=[1.3, 1, 0.7]))
    ax[0].plot(sd.t, sd.ip / 1e3, color=C["blue"], label="$I_p$ (measured)")
    ax[0].plot(sd.t, sd.ip_ref / 1e3, "--", color=C["text"], lw=1, label="$I_p$ reference (programme)")
    ax[0].set_ylabel("$I_p$ [kA]")
    ax[1].plot(sd.t, sd.v_loop, color=C["blue"], lw=1, label=r"$V_{loop}=-d\psi_{CC}/dt$")
    if "vloop_efit" in sd.eq:
        ok = np.isfinite(sd.eq["vloop_efit"])
        ax[1].plot(sd.t[ok], sd.eq["vloop_efit"][ok], color=C["orange"], lw=1.5, label="EFIT loop voltage")
    ax[1].set_ylim(-2, 8)
    ax[1].set_ylabel("$V_{loop}$ [V]")
    ax[2].plot(sd.t, sd.power_nbi / 1e6, color=C["blue"], lw=1)
    ax[2].set_ylabel("$P_{NBI}$ [MW]")
    ax[2].set_xlabel("time [s]")
    for i, a in enumerate(ax):
        shade(a, sd, "plasma phase" if i == 0 else None)
    ax[0].legend(loc="lower center", frameon=False, ncol=1, fontsize=6)
    ax[1].legend(loc="upper right", frameon=False, fontsize=6)
    ax[0].set_title(f"MAST shot {sd.shot}")
    fig.align_ylabels(ax)
    fig.tight_layout(pad=0.3, h_pad=0.4)
    fig.savefig(FIG / "fig_data_example.png")
    plt.close(fig)


def fig_online(sel):
    train = OE.load(sel, "random", "train")
    test = OE.load(sel, "random", "test")
    a0, a1 = PlasmaModelA("A0").fit(train), PlasmaModelA("A1").fit(train)
    obs0 = OE.ohmic_prior_observer(a0)
    for sd in test:     # same rule as script 07
        m = sd.mask_plasma & (sd.t > sd.t[sd.mask_plasma][0] + 0.03)
        nbi = sd.power_nbi > 0.5e6
        if sd.nbi_available and (m & nbi).sum() > 400 and (m & ~nbi).sum() > 200:
            break
    R, _ = OE.resistance(obs0, sd)
    m = sd.mask_plasma
    L = 1 / (1e5 * a1.W[0])
    R_a1 = -(a1.W[1] + a1.W[4] * sd.power_nbi / 1e6) * L * 1e6
    R0 = -obs0.base.W[1] / (1e5 * obs0.base.W[0]) * 1e6
    rr = pd.read_csv(RES / "online_resistance_test.csv")

    fig, ax = plt.subplots(1, 2, figsize=(S.COL1, 1.9), gridspec_kw=dict(width_ratios=[1.6, 1]))
    nb = sd.power_nbi > 0.5e6
    t0 = sd.t[m & nb]
    ax[0].axvspan(t0[0], t0[-1], color=C["shade"], lw=0, label="NBI on")
    ax[0].plot(sd.t[m], R[m], color=C["blue"], lw=1, label=r"online $\hat R_p$")
    ax[0].axhline(R0, color=C["text"], ls=":", lw=1, label="prior (A0)")
    ax[0].plot(sd.t[m], R_a1[m], "--", color=C["orange"], lw=1, label="offline A1")
    ax[0].set_ylim(0, max(5, np.nanpercentile(R[m], 99) * 1.15))
    ax[0].set_xlabel("time [s]")
    ax[0].set_ylabel(r"$R_p$ [$\mu\Omega$]")
    ax[0].set_title(f"test shot {sd.shot}")
    ax[0].legend(frameon=False, fontsize=5.5, loc="upper right", ncol=2)
    lim = [0, np.nanpercentile(rr[["R_ohmic_uOhm", "R_nbi_uOhm"]].to_numpy(), 98) * 1.1]
    for proto, col in [("random", C["blue"]), ("temporal", C["orange"])]:
        q = rr[rr.protocol == proto]
        ax[1].scatter(q.R_ohmic_uOhm, q.R_nbi_uOhm, s=8, color=col, label=proto, lw=0)
    ax[1].plot(lim, lim, color=C["text"], ls="--", lw=0.8)
    ax[1].set(xlim=lim, ylim=lim)
    ax[1].set_xlabel(r"ohmic phase [$\mu\Omega$]")
    ax[1].set_ylabel(r"NBI phase [$\mu\Omega$]")
    ax[1].set_title("median $\\hat R_p$ per shot")
    ax[1].legend(frameon=False, fontsize=6, loc="upper left", handletextpad=0.1)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(FIG / "fig_online_resistance.png")
    plt.close(fig)
    return sd


def fig_pareto():
    agg = pd.read_csv(RES / "closed_loop_tuning.csv")
    fig, ax = plt.subplots(figsize=(S.COL1, 2.2))
    for fam, mk in [("Fixed-parameter", "s"), ("PID", "o"), ("Adaptive (Lyapunov)", "^")]:
        g = agg[agg.family == fam].sort_values("rms_du_V_per_ms")
        ok = g.rms_err_kA < 60
        ax.scatter(g.rms_du_V_per_ms[ok], g.rms_err_kA[ok], s=5, marker=mk, color=S.CTRL[fam],
                   alpha=0.3, lw=0)
        front = g[g.rms_err_kA <= g.rms_err_kA.cummin()]
        ax.plot(front.rms_du_V_per_ms, front.rms_err_kA, marker=mk, ms=3.5, lw=1.5,
                color=S.CTRL[fam], label=fam.replace(" (Lyapunov)", ""))
    for b in [0.25, 0.5, 1.0]:
        ax.axvline(b, color=C["text"], ls=":", lw=0.8)
        ax.text(b, 1.6, f" {b:g}", fontsize=6, va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1.5, 60)
    ax.set_xlim(0.04, 8)
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    ax.yaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50]))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_xlabel("actuator activity, RMS $dV/dt$ [V/ms]")
    ax.set_ylabel("RMS tracking error [kA]")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "fig_pareto.png")
    plt.close(fig)


def fig_closed_loop(sel, shot=12255, budget=0.5):
    train = CL.load(sel, "random", "train")
    test = CL.load(sel, "random", "test")
    a1, a2 = PlasmaModelA("A1").fit(train), PlasmaModelA("A2").fit(train)
    nom = NominalModel.from_A1(a1.W)
    res = pd.read_csv(RES / "closed_loop_test.csv")
    chosen = {f: eval(g.params.iloc[0], {"np": np}) for f, g in res[res.budget == budget].groupby("family")}
    sd = next(s for s in test if s.shot == shot)
    pl = make_plant(sd, a2, "drift")
    fig, ax = plt.subplots(4, 1, figsize=(S.COL1, 3.9), sharex=True,
                           gridspec_kw=dict(height_ratios=[1.1, 1.3, 1, 0.55]))
    ax[0].plot(pl.t, pl.ip_ref / 1e3, color=C["text"], ls="--", lw=1, label="reference")
    for fam in ["Fixed-parameter", "PID", "Adaptive (Lyapunov)"]:
        ip, u = simulate(pl, CL.build(fam, chosen[fam], nom))
        lab = fam.replace(" (Lyapunov)", "")
        ax[0].plot(pl.t, ip / 1e3, color=S.CTRL[fam], lw=1, label=lab)
        ax[1].plot(pl.t, (ip - pl.ip_ref) / 1e3, color=S.CTRL[fam], lw=1)
        ax[2].plot(pl.t, u, color=S.CTRL[fam], lw=0.8)
    ax[3].plot(pl.t, pl.rho, color=C["text"], lw=1)
    ax[0].set_ylabel("$I_p$ [kA]")
    ax[0].legend(frameon=False, loc="lower right", ncol=2, fontsize=6)
    ax[1].set_ylabel("error [kA]")
    ax[1].set_ylim(-12, 8)
    ax[1].axhline(0, color=C["text"], lw=0.6)
    ax[2].set_ylabel("$u=V_{loop}$ [V]")
    ax[3].set_ylabel(r"$R_p/R_{p,0}$")
    ax[3].set_ylim(0.8, 2.2)
    ax[3].set_xlabel("time [s]")
    fig.align_ylabels(ax)
    fig.tight_layout(pad=0.3, h_pad=0.3)
    fig.savefig(FIG / "fig_closed_loop_example.png")
    plt.close(fig)


if __name__ == "__main__":
    sel = pd.read_csv(ROOT / "data/selection.csv")
    fig_pareto()
    sd = fig_online(sel)
    fig_data_example(sd)
    fig_closed_loop(sel)
    print("example shot for data/online figures:", sd.shot)
