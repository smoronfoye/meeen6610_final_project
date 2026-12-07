"""TokaMark NRMSE (Rousseau et al. 2026, Eq. 2-3).

For signal k and shot s with windows i = 1..M:
    RMSE_{k,i}   = sqrt(mean over samples (and channels) in window i of err^2)
    RMSE_k(s)    = sqrt(mean_i RMSE_{k,i}^2)
    NRMSE_k(s)   = RMSE_k(s) / sigma_k          (sigma_k: TokaMark global std)
    SignalNRMSE  = mean_s NRMSE_k(s)
    TaskNRMSE    = mean_s mean_k NRMSE_k(s)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ipctrl.data.fairmast import EQ_OUTPUTS
from ipctrl.data.splits import signal_std

# Our names -> TokaMark signal names
TOKAMARK_NAME = {
    "ip": "summary-ip",
    "sol_current": "pf_active-solenoid_current",
    "coil_current": "pf_active-coil_current",
}


def window_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """y arrays shaped (n_windows, n_samples[, n_channels]) -> per-window RMSE."""
    err = (y_pred - y_true).reshape(y_true.shape[0], -1)
    return np.sqrt(np.nanmean(err ** 2, axis=1))


def shot_rmse(rmse_windows: np.ndarray) -> float:
    return float(np.sqrt(np.nanmean(rmse_windows ** 2)))


class NRMSEAccumulator:
    """Collects per-shot RMSEs for several models and signals."""

    def __init__(self, protocol: str):
        self.protocol = protocol
        self.rows = []
        self._std = {}

    def sigma(self, signal: str) -> float:
        if signal not in self._std:
            name = TOKAMARK_NAME.get(signal, f"equilibrium-{signal}" if signal in EQ_OUTPUTS else signal)
            self._std[signal] = signal_std(name, self.protocol)
        return self._std[signal]

    def add(self, model: str, signal: str, shot: int, y_true, y_pred):
        if len(y_true) == 0:
            return
        r = shot_rmse(window_rmse(y_true, y_pred))
        self.rows.append(dict(model=model, signal=signal, shot=shot, rmse=r, nrmse=r / self.sigma(signal)))

    def per_shot(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def task_nrmse(self, signals=None) -> pd.Series:
        """TaskNRMSE per model: mean over shots of the mean NRMSE over the task's signals."""
        df = self.per_shot()
        if signals is not None:
            df = df[df.signal.isin(signals)]
        per_shot = df.groupby(["model", "shot"]).nrmse.mean()
        return per_shot.groupby(level=0).mean()

    def summary(self) -> pd.DataFrame:
        df = self.per_shot()
        tab = df.pivot_table(index="model", columns="signal", values="nrmse", aggfunc="mean")
        return tab
