"""Closed-loop comparison: PID vs fixed-parameter vs Lyapunov adaptive controller.

Plant: identified model A2 driven by each shot's measured l_i(t), P_NBI(t) and
identification residual (see ipctrl/control/plant.py); reference: the shot's
programmed MAST plasma-current reference. Controllers only know nominal model A1.

Tuning (training shots, nominal scenario): each controller family is swept over
its gains, giving an error-vs-activity Pareto front. All three are then compared
on the test shots at the same control-activity budget (RMS dV/dt).

Usage:  python scripts/08_closed_loop.py [--n-tune 30] [--budget 0.5]
Outputs: results/closed_loop_tuning.csv, results/closed_loop_test.csv,
         figures/fig_pareto.png, figures/fig_closed_loop_example.png
"""

from __future__ import annotations

import argparse
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ipctrl.control.adaptive import CEController, NominalModel, PIDController  # noqa: E402
from ipctrl.control.plant import make_plant, metrics, simulate  # noqa: E402
from ipctrl.data.preprocess import ShotData  # noqa: E402
from ipctrl.models.circuit import PlasmaModelA  # noqa: E402

FIG, RES = ROOT / "figures", ROOT / "results"
SUPP = FIG / "supplementary"  # figures not used in the paper
SUPP.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
SCENARIOS = ["nominal", "drift", "step"]
U_MAX = 10.0
THETA_BOX = (np.array([-5.0, -2.0, -5.0, -5.0]), np.array([5.0, 2.0, 5.0, 5.0]))


def load(sel, protocol, split):
    return [ShotData.from_npz(np.load(ROOT / "data/processed" / f"{s}.npz"))
            for s in sel.loc[(sel.protocol == protocol) & (sel.split == split), "shot_id"]]


def configs(nom: NominalModel):
    """Controller gain grids. Returns list of (family, params)."""
    out = []
    for k, kp_mult, ki_ratio, kd in itertools.product([6, 12, 25, 50, 100, 200, 400, 800, 1600], [1.0], [5, 20, 50, 100, 200], [0.0, 2e-3]):
        out.append(("PID", dict(kp=kp_mult * k / nom.g0, ki=ki_ratio * k / nom.g0, kd=kd * k / nom.g0)))
    for k in [6, 12, 25, 50, 100, 200, 400, 800, 1600]:
        out.append(("Fixed-parameter", dict(k=k)))
    for k, g, s in itertools.product([6, 12, 25, 50, 100, 200, 400, 800, 1600], [2, 5, 20, 100, 500, 2000], [0.0, 0.5]):
        out.append(("Adaptive (Lyapunov)", dict(k=k, gamma=g, sigma=s)))
    return out


def build(family, params, nom):
    if family == "PID":
        return PIDController(u_max=U_MAX, **params)
    if family == "Fixed-parameter":
        return CEController(nom, k=params["k"], u_max=U_MAX)
    return CEController(nom, k=params["k"], gamma=np.full(4, params["gamma"]), sigma=params["sigma"],
                        u_max=U_MAX, theta_box=THETA_BOX)


def _run(args):
    family, params, nom, plant = args
    c = build(family, params, nom)
    ip, u = simulate(plant, c)
    return metrics(plant, ip, u)


def evaluate(cfgs, plants, nom, workers=4):
    jobs = [(f, p, nom, pl) for (f, p) in cfgs for pl in plants]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_run, jobs, chunksize=8))
    rows = []
    for j, ((f, p, _, pl), m) in enumerate(zip(jobs, res)):
        rows.append(dict(family=f, params=str(p), shot=pl.shot, **m))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tune", type=int, default=30)
    ap.add_argument("--budget", type=float, default=None,
                    help="RMS dV/dt budget [V/ms]; default: the PID family's best-error activity")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    sel = pd.read_csv(ROOT / "data/selection.csv")
    train, test = load(sel, "random", "train"), load(sel, "random", "test")
    a1, a2 = PlasmaModelA("A1").fit(train), PlasmaModelA("A2").fit(train)
    nom = NominalModel.from_A1(a1.W)

    # ---- tuning on training shots (nominal scenario) -----------------------------
    rng = np.random.default_rng(0)
    tune_shots = [train[i] for i in rng.choice(len(train), a.n_tune, replace=False)]
    tune_plants = [make_plant(sd, a2, "nominal") for sd in tune_shots]
    cfgs = configs(nom)
    tun = evaluate(cfgs, tune_plants, nom, a.workers)
    agg = tun.groupby(["family", "params"])[["rms_err_kA", "rms_du_V_per_ms", "sat_frac"]].mean().reset_index()
    agg.to_csv(RES / "closed_loop_tuning.csv", index=False)
    budgets = [a.budget] if a.budget else [0.25, 0.5, 1.0]
    chosen_by_b = {}
    for b in budgets:
        chosen_by_b[b] = {}
        for fam, g in agg.groupby("family"):
            ok = g[g.rms_du_V_per_ms <= b]
            if not len(ok):
                raise RuntimeError(f"{fam}: no configuration meets the {b} V/ms budget; extend its grid")
            best = ok.nsmallest(1, "rms_err_kA").iloc[0]
            chosen_by_b[b][fam] = eval(best.params, {"np": np})  # params stored as str(dict)
            print(f"budget {b:.2f} V/ms | {fam:20s} {best.params}: tune err {best.rms_err_kA:.2f} kA, "
                  f"activity {best.rms_du_V_per_ms:.3f}")

    # Pareto figure: lower envelope of each family + budget lines
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    for fam, mk in [("PID", "o"), ("Fixed-parameter", "s"), ("Adaptive (Lyapunov)", "^")]:
        g = agg[agg.family == fam].sort_values("rms_du_V_per_ms")
        ax.scatter(g.rms_du_V_per_ms, g.rms_err_kA, s=10, marker=mk, alpha=0.35)
        front = g[g.rms_err_kA <= g.rms_err_kA.cummin()]
        ax.plot(front.rms_du_V_per_ms, front.rms_err_kA, marker=mk, ms=4, label=fam)
    for b in budgets:
        ax.axvline(b, color="k", ls=":", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("control activity: RMS dV/dt [V/ms]")
    ax.set_ylabel("RMS tracking error [kA]")
    ax.set_title(f"gain sweep, {a.n_tune} training shots (nominal)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(SUPP / "fig_pareto_raw.png", dpi=200)
    plt.close(fig)

    # ---- test shots, all scenarios, each budget --------------------------------------
    plants = {sc: [make_plant(sd, a2, sc) for sd in test] for sc in SCENARIOS}
    rows = []
    for b, chosen in chosen_by_b.items():
        for sc in SCENARIOS:
            df = evaluate([(f, p) for f, p in chosen.items()], plants[sc], nom, a.workers)
            rows.append(df.assign(scenario=sc, budget=b))
    res = pd.concat(rows)
    res.to_csv(RES / "closed_loop_test.csv", index=False)
    summ = res.groupby(["budget", "scenario", "family"])[["rms_err_kA", "rms_err_flat_kA", "max_err_kA",
                                                           "rms_du_V_per_ms", "sat_frac"]].mean()
    summ.to_csv(RES / "closed_loop_test_summary.csv")
    pd.set_option("display.width", 200)
    print(summ.round(3).to_string())
    stats = []
    for (b, sc), g0 in res.groupby(["budget", "scenario"]):
        g = g0.pivot_table(index="shot", columns="family", values="rms_err_kA")
        for other in ["PID", "Fixed-parameter"]:
            d = g["Adaptive (Lyapunov)"] - g[other]
            stats.append(dict(budget=b, scenario=sc, versus=other, mean_diff_kA=d.mean(),
                              frac_adaptive_better=np.mean(d < 0), wilcoxon_p=wilcoxon(d).pvalue))
    st = pd.DataFrame(stats)
    st.to_csv(RES / "closed_loop_test_paired.csv", index=False)
    print(st.round(4).to_string(index=False))
    chosen = chosen_by_b[0.5 if 0.5 in chosen_by_b else budgets[0]]

    # example figure ------------------------------------------------------------------
    sd = next(s for s in test if s.nbi_available and s.mask_plasma.sum() > 1200)
    fig, ax = plt.subplots(3, 1, figsize=(7, 6.5), sharex=True)
    pl = make_plant(sd, a2, "drift")
    ax[0].plot(pl.t, pl.ip_ref / 1e3, "k--", lw=1, label="reference (MAST programme)")
    for fam, c in [("PID", "C0"), ("Fixed-parameter", "C1"), ("Adaptive (Lyapunov)", "C2")]:
        ctrl = build(fam, chosen[fam], nom)
        ip, u = simulate(pl, ctrl)
        ax[0].plot(pl.t, ip / 1e3, c, lw=1, label=fam)
        ax[1].plot(pl.t, (ip - pl.ip_ref) / 1e3, c, lw=1)
        ax[2].plot(pl.t, u, c, lw=0.8)
        if fam.startswith("Adaptive"):
            th = np.array(ctrl.history)
    ax2 = ax[1].twinx()
    ax2.plot(pl.t, pl.rho, "0.5", lw=1)
    ax2.set_ylabel(r"resistance factor $\rho(t)$", color="0.4")
    ax2.grid(False)
    ax[0].set_ylabel(r"$I_p$ [kA]")
    ax[1].set_ylabel("tracking error [kA]")
    ax[2].set_ylabel(r"$u = V_{loop}$ [V]")
    ax[2].set_xlabel("time [s]")
    ax[0].legend(fontsize=7)
    ax[0].set_title(f"closed loop, drift scenario, test shot {sd.shot}")
    fig.tight_layout()
    fig.savefig(SUPP / "fig_closed_loop_example_raw.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
