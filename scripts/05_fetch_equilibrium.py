"""Day 3: fetch the extra signals needed for the equilibrium part of Task 2-1.

For every selected shot, saves data/processed_eq/<shot>.npz with
    mag_t, mag      : magnetics on their native 5 kHz time base, (T, 91) float32
                      [15 flux loops | 40 CCBV | 18 OBR | 18 OBV pickup coils]
    eq_t            : native EFIT time base (5 ms)
    eq_<name>       : the 15 Task 2-1 equilibrium outputs (x-point signals have 2 channels)
Saddle-coil voltages (50 kHz) are not used.
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ipctrl.data.fairmast import EQ_OUTPUTS, open_shot  # noqa: E402

OUT = ROOT / "data" / "processed_eq"
MAG = ["flux_loop_flux", "b_field_pol_probe_ccbv_field", "b_field_pol_probe_obr_field", "b_field_pol_probe_obv_field"]
N_MAG = [15, 40, 18, 18]


def fetch(shot: int):
    out = OUT / f"{shot}.npz"
    if out.exists():
        return shot, None
    try:
        g = open_shot(shot)
        mt = np.asarray(g["magnetics/time"][:], float)
        blocks = []
        for name, n in zip(MAG, N_MAG):
            key = f"magnetics/{name}"
            if key in g:
                a = np.asarray(g[key][:], np.float32)
                a = a.T if a.shape[0] != mt.size else a
                if a.shape[1] != n:           # channel count differs in some campaigns
                    b = np.full((mt.size, n), np.nan, np.float32)
                    b[:, : min(n, a.shape[1])] = a[:, :n]
                    a = b
            else:
                a = np.full((mt.size, n), np.nan, np.float32)
            blocks.append(a)
        d = {"mag_t": mt, "mag": np.concatenate(blocks, 1), "eq_t": np.asarray(g["equilibrium/time"][:], float)}
        n_t = d["eq_t"].size
        for name in EQ_OUTPUTS:
            key = f"equilibrium/{name}"
            if key not in g:                      # e.g. limiter plasmas without x-point data
                d[f"eq_{name}"] = np.full((n_t, 2) if name.startswith("x_point") else n_t, np.nan)
                continue
            a = np.asarray(g[key][:], float)
            d[f"eq_{name}"] = a.T if a.ndim == 2 else a      # (T,) or (T, 2)
        np.savez_compressed(out, **d)
        return shot, None
    except Exception as e:
        return shot, f"{type(e).__name__}: {e}"


def main(workers: int = 12):
    OUT.mkdir(parents=True, exist_ok=True)
    shots = sorted(pd.read_csv(ROOT / "data" / "selection.csv").shot_id.unique())
    errs = []
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(fetch, int(s)) for s in shots]
        for i, f in enumerate(as_completed(futs), 1):
            s, e = f.result()
            if e:
                errs.append((s, e))
            if i % 100 == 0 or i == len(shots):
                print(f"  {i}/{len(shots)} ({len(errs)} errors)", flush=True)
    for s, e in errs[:10]:
        print(s, e)


if __name__ == "__main__":
    main()
