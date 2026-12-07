"""Reference forecasters for Task 2-1 currents: mean, persistence and linear ARX."""

from __future__ import annotations

import numpy as np

from ipctrl.data.preprocess import ShotData
from ipctrl.eval.windows import N_IN, N_OUT
from ipctrl.models.common import N_X, actuators, gather, last_input, split_outputs, state

X_SCALE = 1e5            # A
U_SCALE = np.array([1e3, 1e3, 1e3, 1e3, 1e6])  # V, V, V, V, W


class MeanModel:
    """TokaMark 'Mean' baseline: predict the published training-set mean of each signal."""

    name = "Mean"

    def __init__(self, protocol: str = "random"):
        self.protocol = protocol

    def fit(self, shots=None, windows=None):
        import yaml

        from ipctrl.data.splits import fetch

        st = yaml.safe_load(fetch(f"stats_{self.protocol}").read_text())
        self.mu = np.empty(N_X)
        self.mu[0] = st["pf_active-solenoid_current"]["mean"]
        self.mu[1:-1] = st["pf_active-coil_current"]["mean"]
        self.mu[-1] = st["summary-ip"]["mean"]
        return self

    def predict(self, sd: ShotData, ks):
        return split_outputs(np.broadcast_to(self.mu, (ks.size, N_OUT, N_X)).copy())


class PersistenceModel:
    """Hold the last observed value over the whole horizon."""

    name = "Persistence"

    def fit(self, shots, windows):
        return self

    def predict(self, sd: ShotData, ks):
        x0 = last_input(sd, ks)
        return split_outputs(np.repeat(x0[:, None, :], N_OUT, axis=1))


class ARXModel:
    """Multi-output ridge regression from the same information the circuit model uses.

    Features: last state, the 5 ms state history (every 1 ms, relative to the
    last value), and actuators (coil voltages, NBI) over the 5 ms input and the
    25 ms forecast window (every 1 ms). Targets: x(k+j) - x(k-1), j = 0..99.
    Normal equations are accumulated shot by shot so memory stays small.
    """

    name = "ARX (ridge)"

    def __init__(self, lam: float = 1e-2, sub: int = 4):
        self.lam, self.sub = lam, sub

    def _features(self, sd, ks):
        x = state(sd) / X_SCALE
        u = actuators(sd) / U_SCALE
        x0 = x[ks - 1]
        hist = gather(x, ks, -N_IN, 0)[:, :: self.sub] - x0[:, None, :]
        act = gather(np.nan_to_num(u), ks, -N_IN, N_OUT)[:, :: self.sub]
        F = np.concatenate([x0, hist.reshape(ks.size, -1), act.reshape(ks.size, -1), np.ones((ks.size, 1))], 1)
        return np.nan_to_num(F), x0

    def fit(self, shots, windows):
        A = B = None
        for sd, ks in zip(shots, windows):
            if not ks.size:
                continue
            F, x0 = self._features(sd, ks)
            Y = gather(state(sd) / X_SCALE, ks, 0, N_OUT) - x0[:, None, :]
            Y = Y.reshape(ks.size, -1)
            ok = np.isfinite(Y).all(1)
            F, Y = F[ok], Y[ok]
            A = F.T @ F if A is None else A + F.T @ F
            B = F.T @ Y if B is None else B + F.T @ Y
        reg = self.lam * np.trace(A) / A.shape[0]
        self.W = np.linalg.solve(A + reg * np.eye(A.shape[0]), B)
        return self

    def predict(self, sd: ShotData, ks):
        F, x0 = self._features(sd, ks)
        Y = (F @ self.W).reshape(ks.size, N_OUT, N_X) + x0[:, None, :]
        return split_outputs(Y * X_SCALE)
