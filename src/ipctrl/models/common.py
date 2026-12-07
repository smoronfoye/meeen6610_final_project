"""Shared helpers: state vector layout and window extraction."""

from __future__ import annotations

import numpy as np

from ipctrl.data.preprocess import ShotData
from ipctrl.eval.windows import N_IN, N_OUT

# State vector x = [I_sol, I_coil (10), I_p]
N_COIL = 10
IDX_SOL = 0
IDX_COIL = slice(1, 1 + N_COIL)
IDX_IP = 1 + N_COIL
N_X = 2 + N_COIL
N_V = 4  # coil voltages P1 (solenoid), P2, P4, P5


def state(sd: ShotData) -> np.ndarray:
    return np.column_stack([sd.sol_current, sd.coil_current, sd.ip])


def state_dot(sd: ShotData) -> np.ndarray:
    return np.column_stack([sd.dsol_dt, sd.dcoil_dt, sd.dip_dt])


def actuators(sd: ShotData) -> np.ndarray:
    """Benchmark actuators on the grid: 4 coil voltages [V] and NBI power [W]."""
    return np.column_stack([sd.coil_voltage, sd.power_nbi])


def split_outputs(X: np.ndarray) -> dict:
    """(n, T, N_X) state trajectories -> Task 2-1 current outputs."""
    return {"sol_current": X[..., IDX_SOL], "coil_current": X[..., IDX_COIL], "ip": X[..., IDX_IP]}


def gather(a: np.ndarray, ks: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Stack a[k+lo : k+hi] for every k (clipped at the array edges like TokaMark)."""
    idx = ks[:, None] + np.arange(lo, hi)[None, :]
    idx = np.clip(idx, 0, a.shape[0] - 1)
    return a[idx]


def true_outputs(sd: ShotData, ks: np.ndarray) -> dict:
    return split_outputs(gather(state(sd), ks, 0, N_OUT))


def last_input(sd: ShotData, ks: np.ndarray) -> np.ndarray:
    return state(sd)[ks - 1]


__all__ = ["N_IN", "N_OUT"]
