"""Equilibrium outputs of Task 2-1 (shape parameters and J_tor metrics).

The 15 equilibrium outputs are EFIT reconstructions (5 ms cadence). They are
*outputs only* in Task 2-1, so no persistence model exists; a forecaster must
reconstruct them from magnetics and extrapolate 25 ms ahead. The circuit models
say nothing about plasma shape, so we use a linear (ridge) reconstruction-
forecaster as the data-driven complement of the physics current model:

    features: magnetics (91 flux-loop / pickup-coil channels) at the last input
              sample and their 5 ms change, last coil/plasma currents, and the
              mean coil voltages / NBI power over the forecast window
    targets : every equilibrium channel at each of the 5 EFIT samples in the
              25 ms output window (fit column by column on valid targets)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ipctrl.data.fairmast import EQ_OUTPUTS
from ipctrl.data.preprocess import DT, ShotData
from ipctrl.eval.windows import N_IN, N_OUT
from ipctrl.models.common import actuators, gather, state

ROOT = Path(__file__).resolve().parents[3]
EQ_DIR = ROOT / "data" / "processed_eq"
N_EQ_OUT = 5        # 25 ms at the 5 ms EFIT cadence
EQ_DT = 0.005


class EqData:
    """Magnetics and EFIT outputs of one shot (native time bases)."""

    def __init__(self, shot: int):
        d = np.load(EQ_DIR / f"{shot}.npz")
        self.mag_t, self.mag = d["mag_t"], d["mag"].astype(float)
        self.eq_t = d["eq_t"]
        self.eq = {k: d[f"eq_{k}"].reshape(len(self.eq_t), -1) for k in EQ_OUTPUTS}

    def mag_at(self, times):
        idx = np.clip(np.searchsorted(self.mag_t, times) - 1, 0, len(self.mag_t) - 1)
        return self.mag[idx]                      # last magnetics sample at or before each time

    def targets(self, t_cut):
        """TokaMark output window on the EFIT grid: (n_win, 5, channels) per signal."""
        start = np.round((t_cut - self.eq_t[0]) / EQ_DT).astype(int)
        idx = np.clip(start[:, None] + np.arange(N_EQ_OUT)[None], 0, len(self.eq_t) - 1)
        return {k: v[idx] for k, v in self.eq.items()}


def eq_channels():
    return {k: (2 if k.startswith("x_point") else 1) for k in EQ_OUTPUTS}


class EquilibriumRidge:
    name = "ridge reconstruction"

    def __init__(self, lam: float = 1e-3):
        self.lam = lam
        self.ch = eq_channels()

    def features(self, sd: ShotData, eqd: EqData, ks):
        t_last = sd.t[ks - 1]
        m1 = eqd.mag_at(t_last)
        m0 = eqd.mag_at(t_last - N_IN * DT)
        x = state(sd)[ks - 1] / 1e5
        u = actuators(sd)
        ufut = np.nanmean(gather(np.nan_to_num(u), ks, 0, N_OUT), 1) / np.array([1e3] * 4 + [1e6])
        return np.column_stack([m1, m1 - m0, x, ufut])

    def _flat_targets(self, eqd, sd, ks):
        tg = eqd.targets(sd.t[ks])
        return np.concatenate([tg[k].reshape(len(ks), -1) for k in EQ_OUTPUTS], 1)

    def fit(self, shots, windows):
        F, Y = [], []
        for sd, ks in zip(shots, windows):
            if ks.size:
                eqd = EqData(sd.shot)
                F.append(self.features(sd, eqd, ks))
                Y.append(self._flat_targets(eqd, sd, ks))
        F, Y = np.concatenate(F), np.concatenate(Y)
        self.mu = np.nanmedian(F, 0)
        self.mu = np.where(np.isfinite(self.mu), self.mu, 0.0)
        F = np.where(np.isfinite(F), F, self.mu)
        self.sd = F.std(0) + 1e-9
        Z = np.column_stack([(F - self.mu) / self.sd, np.ones(len(F))])
        # robust target range: drop non-physical EFIT values (|z| > 6 sigma of the column)
        self.W = np.zeros((Z.shape[1], Y.shape[1]))
        for j in range(Y.shape[1]):
            y = Y[:, j]
            ok = np.isfinite(y)
            if ok.sum() < 100:
                continue
            med, s = np.median(y[ok]), np.std(y[ok]) + 1e-12
            ok &= np.abs(y - med) < 6 * s
            Zj = Z[ok]
            A = Zj.T @ Zj
            self.W[:, j] = np.linalg.solve(A + self.lam * np.trace(A) / A.shape[0] * np.eye(A.shape[0]), Zj.T @ y[ok])
        return self

    def predict(self, sd: ShotData, ks):
        eqd = EqData(sd.shot)
        F = self.features(sd, eqd, ks)
        F = np.where(np.isfinite(F), F, self.mu)
        Z = np.column_stack([(F - self.mu) / self.sd, np.ones(len(F))])
        P = Z @ self.W
        out, j = {}, 0
        for k in EQ_OUTPUTS:
            n = N_EQ_OUT * self.ch[k]
            out[k] = P[:, j:j + n].reshape(len(ks), N_EQ_OUT, self.ch[k])
            j += n
        return out


class EquilibriumMean:
    """TokaMark 'Mean' baseline for equilibrium outputs."""

    name = "Mean"

    def __init__(self, protocol: str):
        import yaml

        from ipctrl.data.splits import fetch

        st = yaml.safe_load(fetch(f"stats_{protocol}").read_text())
        self.mu = {k: st[f"equilibrium-{k}"]["mean"] for k in EQ_OUTPUTS}
        self.ch = eq_channels()

    def fit(self, *a):
        return self

    def predict(self, sd, ks):
        return {k: np.full((len(ks), N_EQ_OUT, self.ch[k]), self.mu[k]) for k in EQ_OUTPUTS}


class EquilibriumGBT(EquilibriumRidge):
    """Gradient-boosted trees (one per equilibrium channel) on the same features.

    The 25 ms output window holds 5 EFIT samples of slowly varying shape
    quantities; each tree predicts the window mean of one channel, which is
    then used for all 5 samples.
    """

    name = "gradient-boosted trees"

    def __init__(self, max_iter=300, max_rows=150_000, seed=0):
        super().__init__()
        self.max_iter, self.max_rows, self.seed = max_iter, max_rows, seed

    def fit(self, shots, windows):
        from sklearn.ensemble import HistGradientBoostingRegressor

        F, Y = [], []
        for sd, ks in zip(shots, windows):
            if ks.size:
                eqd = EqData(sd.shot)
                F.append(self.features(sd, eqd, ks))
                tg = eqd.targets(sd.t[ks])
                with np.errstate(all="ignore"):
                    Y.append(np.concatenate([np.nanmean(tg[k], 1) for k in EQ_OUTPUTS], 1))
        F, Y = np.concatenate(F), np.concatenate(Y)
        with np.errstate(all="ignore"):
            self.mu = np.nanmedian(F, 0)
        self.mu = np.where(np.isfinite(self.mu), self.mu, 0.0)
        F = np.where(np.isfinite(F), F, self.mu)
        self.keep = F.std(0) > 0                     # drop constant / missing channels
        F = F[:, self.keep]
        rng = np.random.default_rng(self.seed)
        if len(F) > self.max_rows:
            idx = rng.choice(len(F), self.max_rows, replace=False)
            F, Y = F[idx], Y[idx]
        self.models = []
        for j in range(Y.shape[1]):
            y = Y[:, j]
            ok = np.isfinite(y)
            med, s = np.median(y[ok]), np.std(y[ok]) + 1e-12
            ok &= np.abs(y - med) < 6 * s
            m = HistGradientBoostingRegressor(max_iter=self.max_iter, learning_rate=0.1,
                                              early_stopping=True, random_state=self.seed)
            self.models.append(m.fit(F[ok], y[ok]) if ok.sum() > 100 else None)
        return self

    def predict(self, sd: ShotData, ks):
        eqd = EqData(sd.shot)
        F = self.features(sd, eqd, ks)
        F = np.where(np.isfinite(F), F, self.mu)[:, self.keep]
        out, j = {}, 0
        for k in EQ_OUTPUTS:
            cols = []
            for _ in range(self.ch[k]):
                m = self.models[j]
                cols.append(m.predict(F) if m is not None else np.full(len(ks), np.nan))
                j += 1
            P = np.stack(cols, 1)                       # (n, ch)
            out[k] = np.repeat(P[:, None, :], N_EQ_OUT, axis=1)
        return out
