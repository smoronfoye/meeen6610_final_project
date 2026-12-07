"""TokaMark Task 2-1 window segmentation on our 4 kHz grid.

Follows ``tokamark/tools/TokaMark_dataset.py`` (markovian task, delta = 0):

* cut times ``t_cut`` every 1 ms from ``t_start + 5 ms`` to ``t_end - 25 ms``;
* input window   = the 5 ms (20 samples) strictly before ``t_cut``;
* actuator window = input window + the 25 ms (100 samples) after ``t_cut``;
* output window  = the 25 ms (100 samples) from ``t_cut``.

A window is kept (sparse test mode) only if every output signal has at least
one valid sample in it. Equilibrium outputs only exist where EFIT converged,
so in practice windows cover the plasma phase. We use the native EFIT
time base and its ``elongation`` validity as the equilibrium availability
proxy, and the end of valid EFIT / current data as ``t_end``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ipctrl.data.fairmast import open_shot
from ipctrl.data.preprocess import DT, ShotData

N_IN = int(round(0.005 / DT))     # 20
N_OUT = int(round(0.025 / DT))    # 100
STRIDE = int(round(0.001 / DT))   # 4


@dataclass
class Windows:
    shot: int
    k: np.ndarray        # index of the first output sample (t_cut) on the grid


def efit_validity(shot: int):
    g = open_shot(shot)
    t = np.asarray(g["equilibrium/time"][:], float)
    v = np.isfinite(np.asarray(g["equilibrium/elongation"][:], float))
    return t, v


def task21_windows(sd: ShotData) -> Windows:
    t = sd.t
    te, ve = efit_validity(sd.shot)
    if not ve.any():
        return Windows(sd.shot, np.array([], int))
    # global end = latest valid sample over all outputs (the current signals outlast EFIT)
    t_end = t[np.isfinite(sd.ip)][-1]
    k_start = N_IN
    k_stop = int(np.searchsorted(t, t_end)) - N_OUT
    ks = np.arange(k_start, max(k_start, k_stop), STRIDE)
    if ks.size == 0:
        return Windows(sd.shot, ks)
    # equilibrium availability: at least one valid EFIT time in [t_cut, t_cut + 25 ms)
    tv = te[ve]
    lo = np.searchsorted(tv, t[ks] - 1e-9)
    hi = np.searchsorted(tv, t[ks] + N_OUT * DT - 1e-9)
    keep = hi > lo
    return Windows(sd.shot, ks[keep])
