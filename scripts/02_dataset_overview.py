"""Dataset overview figures and summary table.

Outputs:
    figures/fig_example_shot.png     signals used by models A and B for one shot
    figures/fig_dataset_stats.png    distribution of kept shots
    figures/fig_physics_check.png    first look at the circuit relations behind A and B
    data/dataset_summary.csv         shot counts per protocol / split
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

FIG = ROOT / "figures"
SUPP = FIG / "supplementary"  # figures not used in the paper
SUPP.mkdir(parents=True, exist_ok=True)
PROC = ROOT / "data" / "processed"
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})


def load(shot: int) -> ShotData:
    return ShotData.from_npz(np.load(PROC / f"{shot}.npz"))


def shade(ax, sd):
    m = sd.mask_plasma
    if m.any():
        ax.axvspan(sd.t[m][0], sd.t[m][-1], color="0.9", zorder=0)


def fig_example(shot: int):
    sd = load(shot)
    fig, ax = plt.subplots(4, 1, figsize=(7, 8), sharex=True)
    ax[0].plot(sd.t, sd.ip / 1e3, label=r"$I_p$")
    ax[0].plot(sd.t, sd.ip_ref / 1e3, "--", label=r"$I_p^{ref}$")
    ax[0].set_ylabel("kA")
    ax[1].plot(sd.t, sd.v_loop, lw=0.8, label=r"$V_{loop}=-d\psi_{CC03}/dt$ (model A input)")
    if "vloop_efit" in sd.eq:
        ax[1].plot(sd.t, sd.eq["vloop_efit"], "k.", ms=2, label="EFIT loop voltage")
    ax[1].set_ylim(-2, 8)
    ax[1].set_ylabel("V")
    ax[2].plot(sd.t, sd.sol_current / 1e3, label=r"$I_{sol}$ [kA]")
    ax2 = ax[2].twinx()
    ax2.plot(sd.t, -sd.dsol_dt / 1e6, "C3", lw=0.8, label=r"$-dI_{sol}/dt$ [MA/s] (model B input)")
    ax2.set_ylim(-0.5, 0.5)
    ax2.grid(False)
    ax[2].set_ylabel("kA")
    ax[3].plot(sd.t, sd.power_nbi / 1e6, label=r"$P_{NBI}$ [MW]")
    if "li" in sd.eq:
        ax[3].plot(sd.t, sd.eq["li"], ".", ms=2, label=r"$l_i$ (EFIT)")
    ax[3].set_ylim(0, 4)
    ax[3].set_xlabel("time [s]")
    for a in ax:
        shade(a, sd)
        a.legend(loc="upper right", fontsize=7)
    ax2.legend(loc="lower right", fontsize=7)
    ax[0].set_title(f"MAST shot {shot} (grey: plasma window used for identification)")
    fig.tight_layout()
    fig.savefig(SUPP / "fig_example_shot.png", dpi=200)
    plt.close(fig)


def fig_stats(q: pd.DataFrame):
    k = q[q.keep]
    fig, ax = plt.subplots(1, 3, figsize=(9, 2.6))
    ax[0].hist(k.ip_max_kA, 30)
    ax[0].set_xlabel(r"max $I_p$ [kA]")
    ax[1].hist(k.plasma_duration_s * 1e3, 30)
    ax[1].set_xlabel("plasma window [ms]")
    ax[2].hist(k.nbi_max_MW, 30)
    ax[2].set_xlabel(r"max $P_{NBI}$ [MW]")
    ax[0].set_ylabel("shots")
    fig.suptitle(f"{len(k)} shots kept ({k.nbi.mean():.0%} with NBI)")
    fig.tight_layout()
    fig.savefig(SUPP / "fig_dataset_stats.png", dpi=200)
    plt.close(fig)


def per_shot_fit(sd: ShotData):
    """Constant-parameter fit of the circuit equation in the plasma window.

    A:  dIp/dt = a * V_loop - b * Ip            (a = 1/L, b = R/L)
    B:  dIp/dt = c * (-dI_sol/dt) - b * Ip
    Returns R^2 of each fit.
    """
    m = sd.mask_plasma & np.isfinite(sd.v_loop) & np.isfinite(sd.dip_dt)
    if m.sum() < 200:
        return np.nan, np.nan
    y = sd.dip_dt[m]
    out = []
    for u in (sd.v_loop[m], -sd.dsol_dt[m]):
        X = np.column_stack([u, -sd.ip[m]])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        r = y - X @ coef
        out.append(1 - r.var() / y.var())
    return tuple(out)


def fig_physics(q: pd.DataFrame, example: int):
    sd = load(example)
    m = sd.mask_plasma
    shots = q.loc[q.keep, "shot"].to_numpy()
    r2 = np.array([per_shot_fit(load(int(s))) for s in shots])
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].scatter(-sd.dsol_dt[m] / 1e6, sd.v_loop[m], s=2, c=sd.t[m], cmap="viridis")
    ax[0].set_xlabel(r"$-dI_{sol}/dt$ [MA/s]")
    ax[0].set_ylabel(r"$V_{loop}$ [V]")
    ax[0].set_title(f"shot {example}: transformer coupling")
    bins = np.linspace(-0.5, 1, 31)
    ax[1].hist(r2[:, 0], bins, alpha=0.6, label="A: $V_{loop}$")
    ax[1].hist(r2[:, 1], bins, alpha=0.6, label=r"B: $-dI_{sol}/dt$")
    ax[1].set_xlabel(r"per-shot $R^2$ of $dI_p/dt$ (constant $L_p,R_p$)")
    ax[1].legend()
    ax[1].set_title("simplest circuit fit, all kept shots")
    fig.tight_layout()
    fig.savefig(SUPP / "fig_physics_check.png", dpi=200)
    plt.close(fig)
    return np.nanmedian(r2, axis=0)


def main(example: int = 27570):
    FIG.mkdir(exist_ok=True)
    q = pd.read_csv(ROOT / "data" / "shot_quality.csv")
    sel = pd.read_csv(ROOT / "data" / "selection.csv")
    m = sel.merge(q[["shot", "keep", "nbi"]], left_on="shot_id", right_on="shot")
    summ = m.groupby(["protocol", "split"]).agg(selected=("keep", "size"), kept=("keep", "sum"),
                                                with_nbi=("nbi", lambda s: int(s[m.loc[s.index, "keep"]].sum())))
    summ.to_csv(ROOT / "data" / "dataset_summary.csv")
    print(summ)
    if example not in set(q.loc[q.keep, "shot"]):
        example = int(q.loc[q.keep & q.nbi, "shot"].iloc[0])
    fig_example(example)
    fig_stats(q)
    med = fig_physics(q, example)
    print(f"median per-shot R^2  A: {med[0]:.3f}  B: {med[1]:.3f}")


if __name__ == "__main__":
    main()
