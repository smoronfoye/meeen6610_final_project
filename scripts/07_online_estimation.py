"""Open-loop run of the Lyapunov adaptive law on real MAST shots.

1. Forecast value: Task 2-1 plasma-phase Ip NRMSE of fixed vs online-adapted
   models (A+B benchmark-compliant; A1 with measured loop voltage), and the same
   comparison at longer free-run horizons (100 / 200 ms).
2. Physical estimates: the adapted plasma resistance R_hat(t) along each shot,
   compared between NBI-heated and ohmic phases (Spitzer: heating lowers R_p).

Gains (Gamma = 10, a_m = 200 /s) were chosen on the random-split validation shots.

Usage:  python scripts/07_online_estimation.py --split test
Outputs: results/online_<split>.csv, results/online_resistance_<split>.csv,
         figures/fig_online_estimation.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ipctrl.models.adaptive_forecast as AF  # noqa: E402
import ipctrl.models.circuit as C  # noqa: E402
import ipctrl.models.common as CM  # noqa: E402
from ipctrl.data.preprocess import DT, ShotData  # noqa: E402
from ipctrl.data.splits import signal_std  # noqa: E402
from ipctrl.eval.windows import N_OUT, task21_windows  # noqa: E402

GAMMA, A_M = [10.0] * 4, 200.0
FIG, RES = ROOT / "figures", ROOT / "results"
SUPP = FIG / "supplementary"  # figures not used in the paper
SUPP.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})


def load(sel, protocol, split):
    return [ShotData.from_npz(np.load(ROOT / "data/processed" / f"{s}.npz"))
            for s in sel.loc[(sel.protocol == protocol) & (sel.split == split), "shot_id"]]


def set_horizon(h):
    for mod in (C, AF, CM):
        mod.N_OUT = h


def forecast_table(models, shots, protocol):
    sig = signal_std("summary-ip", protocol)
    rows = []
    for h_ms in (25, 100, 200):
        h = int(round(h_ms * 1e-3 / DT))
        set_horizon(h)
        for sd in shots:
            if h_ms == 25:      # official Task 2-1 windows inside the plasma phase
                ks = task21_windows(sd).k
                ks = ks[CM.gather(sd.mask_plasma.astype(float), ks, -1, N_OUT).min(1) > 0]
            else:               # free-run windows every 5 ms inside the plasma phase
                idx = np.flatnonzero(sd.mask_plasma)
                ks = np.arange(idx[0] + 20, idx[-1] - h, 20)
            if not ks.size:
                continue
            y = CM.gather(sd.ip, ks, 0, h)
            for m in models:
                e = m.predict(sd, ks)["ip"] - y
                rmse = np.sqrt(np.mean(np.nanmean(e ** 2, 1)))
                rows.append(dict(horizon_ms=h_ms, model=m.name, shot=sd.shot, nrmse=rmse / sig))
    set_horizon(N_OUT)
    return pd.DataFrame(rows)


def ohmic_prior_observer(a0: C.PlasmaModelA) -> AF.AdaptiveA:
    """Observer whose prior has NO heating dependence (model A0: constant R_p).

    Only the resistive term w_Ip adapts (offset and NBI gains fixed; Ip and the offset
    regressor are nearly collinear in flat-top, i.e. not persistently exciting), so
    any change of R_hat with NBI power is learned online from the data."""
    base = C.PlasmaModelA("A1")
    base.W = np.array([a0.W[0], a0.W[1], a0.W[2], 0.0, 0.0])
    return AF.AdaptiveA(base, gamma=[100.0, 0.0, 0.0, 0.0], a_m=A_M)  # faster gain for tracking R_p


def resistance(a1_adapt: AF.AdaptiveA, sd: ShotData):
    """R_hat(t) [micro-ohm] from adapted parameters of dIp/dt = 1e5 W0 V + (w0 + w3 p) Ip + ..."""
    w = a1_adapt.estimates(sd)
    W0 = a1_adapt.base.W[0]
    p = sd.power_nbi / 1e6
    # dIp/dt = 1e5 W0 V + (w0 + w3 p) Ip  =>  L = 1/(1e5 W0),  R = -(w0 + w3 p) L
    L = 1.0 / (1e5 * W0)
    return -(w[:, 0] + w[:, 3] * p) * L * 1e6, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["val", "test"])
    a = ap.parse_args()
    sel = pd.read_csv(ROOT / "data/selection.csv")
    tabs, rrows, example = [], [], None
    for protocol in ("random", "temporal"):
        train, ev = load(sel, protocol, "train"), load(sel, protocol, a.split)
        ab = C.TransformerModelAB(True).fit(train)
        a1 = C.PlasmaModelA("A1").fit(train)
        aab, aa1 = AF.AdaptiveAB(ab, GAMMA, A_M), AF.AdaptiveA(a1, GAMMA, A_M)
        obs0 = ohmic_prior_observer(C.PlasmaModelA("A0").fit(train))
        df = forecast_table([ab, aab, a1, aa1], ev, protocol).assign(protocol=protocol)
        tabs.append(df)
        for sd in ev:
            R, _ = resistance(obs0, sd)
            m = sd.mask_plasma & (sd.t > sd.t[sd.mask_plasma][0] + 0.03)   # skip early ramp-up transient
            nbi = sd.power_nbi > 0.5e6
            if (m & nbi).sum() > 200 and (m & ~nbi).sum() > 200:
                rrows.append(dict(protocol=protocol, shot=sd.shot, R_ohmic_uOhm=np.median(R[m & ~nbi]),
                                  R_nbi_uOhm=np.median(R[m & nbi])))
            if example is None and protocol == "random" and sd.nbi_available and (m & nbi).sum() > 400 \
                    and (m & ~nbi).sum() > 200:
                example = (sd, obs0, a1)
    df = pd.concat(tabs)
    summ = df.groupby(["protocol", "horizon_ms", "model"]).nrmse.mean().unstack("model")
    summ.to_csv(RES / f"online_{a.split}.csv")
    pd.set_option("display.width", 220)
    print(summ.round(4).to_string())
    # paired test, adaptive vs fixed, per protocol/horizon
    for (proto, h), g in df.groupby(["protocol", "horizon_ms"]):
        for fixed, adapt in [(ab.name, aab.name), (a1.name, aa1.name)]:
            x = g[g.model == fixed].set_index("shot").nrmse
            y = g[g.model == adapt].set_index("shot").nrmse
            d = (y - x).dropna()
            print(f"{proto:8s} {h:3d} ms {adapt[:22]:22s}: mean diff {d.mean():+.4f}, "
                  f"better in {np.mean(d < 0):.0%} of shots, Wilcoxon p={wilcoxon(d).pvalue:.3g}")

    rr = pd.DataFrame(rrows)
    rr.to_csv(RES / f"online_resistance_{a.split}.csv", index=False)
    d = rr.R_nbi_uOhm - rr.R_ohmic_uOhm
    print(f"\nadapted R_p: ohmic median {rr.R_ohmic_uOhm.median():.2f} uOhm, NBI median {rr.R_nbi_uOhm.median():.2f} uOhm; "
          f"lower with NBI in {np.mean(d < 0):.0%} of {len(rr)} shots (Wilcoxon p={wilcoxon(d).pvalue:.2g})")

    # figure ------------------------------------------------------------------
    sd, aa1, a1 = example   # aa1: ohmic-prior observer
    R, w = resistance(aa1, sd)
    m = sd.mask_plasma
    L = 1 / (1e5 * a1.W[0])
    R_fixed = -(a1.W[1] + a1.W[4] * sd.power_nbi / 1e6) * L * 1e6
    fig = plt.figure(figsize=(9, 3.2))
    ax = fig.add_subplot(1, 2, 1)
    ax.plot(sd.t[m], R[m], label=r"adapted $\hat R_p(t)$ (prior: constant $R_p$)")
    R0 = -aa1.base.W[1] / (1e5 * aa1.base.W[0]) * 1e6
    ax.axhline(R0, color="C1", ls=":", label="prior (A0, no NBI term)")
    ax.plot(sd.t[m], R_fixed[m], "--", color="C3", label="offline A1 fit (NBI term)")
    ax.set_ylabel(r"$R_p$ [$\mu\Omega$]")
    ax.set_xlabel("time [s]")
    ax.set_ylim(0, max(6, np.nanpercentile(R[m], 99) * 1.2))
    ax2 = ax.twinx()
    ax2.fill_between(sd.t[m], 0, sd.power_nbi[m] / 1e6, color="C2", alpha=0.2, label=r"$P_{NBI}$")
    ax2.set_ylabel(r"$P_{NBI}$ [MW]")
    ax2.grid(False)
    ax.legend(fontsize=6, loc="upper right")
    ax.set_title(f"online estimate, shot {sd.shot}")
    ax = fig.add_subplot(1, 2, 2)
    lim = [0, np.nanpercentile(rr[["R_ohmic_uOhm", "R_nbi_uOhm"]].to_numpy(), 98) * 1.1]
    for proto, mk in [("random", "o"), ("temporal", "s")]:
        q = rr[rr.protocol == proto]
        ax.scatter(q.R_ohmic_uOhm, q.R_nbi_uOhm, s=10, marker=mk, label=f"{proto} {a.split} shots")
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel(r"median $\hat R_p$, ohmic phase [$\mu\Omega$]")
    ax.set_ylabel(r"median $\hat R_p$, NBI phase [$\mu\Omega$]")
    ax.legend(fontsize=7)
    ax.set_title("adapted resistance per shot")
    fig.tight_layout()
    fig.savefig(SUPP / "fig_online_estimation.png", dpi=200)


if __name__ == "__main__":
    main()
