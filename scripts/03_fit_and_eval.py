"""Day 2: fit the circuit models and baselines, evaluate Task 2-1 current NRMSE.

Usage:
    python scripts/03_fit_and_eval.py --split val      # model development
    python scripts/03_fit_and_eval.py --split test     # final numbers (run once)

Outputs (results/):
    nrmse_<protocol>_<split>.csv           SignalNRMSE per model (+ mean over current signals)
    nrmse_per_shot_<protocol>_<split>.csv  per-shot NRMSE (for spread / paired comparisons)
    model_params_<protocol>.json           identified physical parameters
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ipctrl.data.preprocess import ShotData  # noqa: E402
from ipctrl.eval.metrics import NRMSEAccumulator  # noqa: E402
from ipctrl.eval.windows import N_OUT, task21_windows  # noqa: E402
from ipctrl.models.baselines import ARXModel, MeanModel, PersistenceModel  # noqa: E402
from ipctrl.models.circuit import CircuitModelB, PlasmaModelA, TransformerModelAB  # noqa: E402
from ipctrl.models.common import gather, true_outputs  # noqa: E402

PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
CURRENTS = ["ip", "sol_current", "coil_current"]


def load_split(sel, protocol, split):
    shots = sel.loc[(sel.protocol == protocol) & (sel.split == split), "shot_id"].tolist()
    sds = [ShotData.from_npz(np.load(PROC / f"{s}.npz")) for s in shots]
    wins = [task21_windows(sd).k for sd in sds]
    return sds, wins


def run(protocol: str, split: str, sel: pd.DataFrame):
    t0 = time.time()
    train, wtrain = load_split(sel, protocol, "train")
    evals, weval = load_split(sel, protocol, split)
    print(f"[{protocol}] {len(train)} train shots ({sum(w.size for w in wtrain)} windows), "
          f"{len(evals)} {split} shots ({sum(w.size for w in weval)} windows)  [{time.time()-t0:.0f}s]")

    models = [
        MeanModel(protocol), PersistenceModel(), ARXModel(),
        CircuitModelB(use_nbi=False), CircuitModelB(use_nbi=True),
        TransformerModelAB(use_nbi=False), TransformerModelAB(use_nbi=True),
        PlasmaModelA("A0"), PlasmaModelA("A1"), PlasmaModelA("A2"),
    ]
    for m in models:
        t1 = time.time()
        m.fit(train, wtrain)
        print(f"  fitted {m.name:60s} {time.time()-t1:5.1f}s")

    # 'all'    : every Task 2-1 window (official protocol)
    # 'plasma' : windows whose 25 ms output lies inside the plasma window, i.e.
    #            excluding the current quench / termination at the end of the shot
    accs = {"all": NRMSEAccumulator(protocol), "plasma": NRMSEAccumulator(protocol)}
    for sd, ks in zip(evals, weval):
        if not ks.size:
            continue
        inside = gather(sd.mask_plasma.astype(float), ks, -1, N_OUT).min(1) > 0
        truth = true_outputs(sd, ks)
        for m in models:
            pred = m.predict(sd, ks)
            for sig in CURRENTS:
                if sig in pred:
                    accs["all"].add(m.name, sig, sd.shot, truth[sig], pred[sig])
                    if inside.any():
                        accs["plasma"].add(m.name, sig, sd.shot, truth[sig][inside], pred[sig][inside])

    RES.mkdir(exist_ok=True)
    tabs = []
    for scope, acc in accs.items():
        tab = acc.summary()[CURRENTS]
        tab["mean_currents"] = tab[CURRENTS].mean(axis=1, skipna=False)
        tab = tab.loc[[m.name for m in models]]
        tab.columns = pd.MultiIndex.from_product([[scope], tab.columns])
        tabs.append(tab)
        acc.per_shot().assign(scope=scope).to_csv(
            RES / f"nrmse_per_shot_{protocol}_{split}_{scope}.csv", index=False)
    tab = pd.concat(tabs, axis=1)
    tab.to_csv(RES / f"nrmse_{protocol}_{split}.csv")

    params = {m.name: m.physical_params() for m in models if isinstance(m, PlasmaModelA)}
    for m in models:
        if isinstance(m, TransformerModelAB):
            params[m.name + " (plasma eq.)"] = {
                "m_solenoid": float(m.m[0]), "m_coils": [round(float(v), 4) for v in m.m[1:]],
                "r_per_s": float(-m.r), "theta_nbi": [float(v) for v in m.th]}
        if isinstance(m, CircuitModelB):
            ev = m.eig.real
            params[m.name] = {"n_train_rows": [int(v) for v in m.n_train],
                              "slowest_tau_ms": float(1e3 / np.min(np.abs(ev[ev < 0]))) if (ev < 0).any() else None,
                              "fastest_tau_ms": float(1e3 / np.max(np.abs(ev))),
                              "n_unstable_eig": int((ev > 0).sum()), "max_real_eig": float(ev.max())}
    (RES / f"model_params_{protocol}.json").write_text(json.dumps(params, indent=2))
    pd.set_option("display.width", 200)
    show = tab.copy()
    show.index = [i[:34] for i in show.index]
    print(show.round(4).to_string())
    print(json.dumps(params, indent=1))
    return tab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--protocol", default="both", choices=["random", "temporal", "both"])
    args = ap.parse_args()
    sel = pd.read_csv(ROOT / "data" / "selection.csv")
    for p in (["random", "temporal"] if args.protocol == "both" else [args.protocol]):
        run(p, args.split, sel)


if __name__ == "__main__":
    main()
