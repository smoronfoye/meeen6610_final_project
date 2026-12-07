"""Full TokaMark Task 2-1: currents + 15 equilibrium outputs, with paired statistics.

Usage:
    python scripts/06_full_task.py --split val
    python scripts/06_full_task.py --split test      # final numbers

Combined forecasters (currents model + equilibrium model):
    Mean                 TokaMark Mean constants for every signal
    ARX + ridge eq.      fully data-driven linear model
    A+B + ridge eq.      ours: physics circuit for currents, ridge for shape

Outputs (results/):
    task21_<protocol>_<split>.csv           SignalNRMSE (all windows and plasma phase) + TaskNRMSE
    task21_per_shot_<protocol>_<split>.csv  per-shot NRMSE
    paired_<protocol>_<split>.csv           A+B vs ARX / persistence, per signal, paired tests
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ipctrl.data.fairmast import EQ_OUTPUTS  # noqa: E402
from ipctrl.data.preprocess import ShotData  # noqa: E402
from ipctrl.eval.metrics import NRMSEAccumulator  # noqa: E402
from ipctrl.eval.windows import N_OUT, task21_windows  # noqa: E402
from ipctrl.models.baselines import ARXModel, MeanModel, PersistenceModel  # noqa: E402
from ipctrl.models.circuit import TransformerModelAB  # noqa: E402
from ipctrl.models.common import gather, true_outputs  # noqa: E402
from ipctrl.models.equilibrium import EqData, EquilibriumGBT, EquilibriumMean, EquilibriumRidge  # noqa: E402

PROC, RES = ROOT / "data" / "processed", ROOT / "results"
CURRENTS = ["ip", "sol_current", "coil_current"]
SIGNALS = CURRENTS + EQ_OUTPUTS
PUBLISHED = {  # TokaMark Table 3 (Task 2-1 TaskNRMSE) and Table D.1/D.3 (summary-ip)
    "random": {"Mean": 0.8174, "CNN": 0.2751, "CNN+LSTM": 0.2197, "ip": {"Mean": 0.979, "CNN": 0.282, "CNN+LSTM": 0.143}},
    "temporal": {"Mean": 0.8966, "CNN": 1.7570, "CNN+LSTM": 0.5597, "ip": {"Mean": 0.773, "CNN": 1.293, "CNN+LSTM": 0.235}},
}


def load(sel, protocol, split):
    shots = sel.loc[(sel.protocol == protocol) & (sel.split == split), "shot_id"].tolist()
    sds = [ShotData.from_npz(np.load(PROC / f"{s}.npz")) for s in shots]
    return sds, [task21_windows(sd).k for sd in sds]


def bootstrap_ci(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, x.size)).mean(1)
    return np.percentile(m, [2.5, 97.5])


def paired(per_shot: pd.DataFrame, ours: str, others, scope: str):
    rows = []
    for other in others:
        for sig in ["ip", "sol_current", "coil_current", "TASK"]:
            if sig == "TASK":
                a = per_shot[per_shot.model == ours].groupby("shot").nrmse.mean()
                b = per_shot[per_shot.model == other].groupby("shot").nrmse.mean()
            else:
                a = per_shot[(per_shot.model == ours) & (per_shot.signal == sig)].set_index("shot").nrmse
                b = per_shot[(per_shot.model == other) & (per_shot.signal == sig)].set_index("shot").nrmse
            j = a.index.intersection(b.index)
            d = (a[j] - b[j]).dropna().to_numpy()
            if d.size < 5:
                continue
            lo, hi = bootstrap_ci(d)
            rows.append(dict(scope=scope, ours=ours, versus=other, signal=sig, n_shots=d.size,
                             mean_diff=d.mean(), ci95_lo=lo, ci95_hi=hi,
                             frac_shots_better=(d < 0).mean(), wilcoxon_p=wilcoxon(d).pvalue))
    return rows


def run(protocol, split, sel):
    train, wtr = load(sel, protocol, "train")
    evals, wev = load(sel, protocol, split)
    cur = {"Mean": MeanModel(protocol).fit(), "Persistence": PersistenceModel(),
           "ARX": ARXModel().fit(train, wtr), "A+B": TransformerModelAB(True).fit(train)}
    eqm = {"Mean": EquilibriumMean(protocol), "ridge": EquilibriumRidge().fit(train, wtr),
           "GBT": EquilibriumGBT().fit(train, wtr)}
    combos = {
        "Mean": ("Mean", "Mean"),
        "Persistence (currents only)": ("Persistence", None),
        "ARX + ridge eq.": ("ARX", "ridge"),
        "A+B + ridge eq. (ours)": ("A+B", "ridge"),
        "ARX + GBT eq.": ("ARX", "GBT"),
        "A+B + GBT eq. (ours)": ("A+B", "GBT"),
    }
    accs = {"all": NRMSEAccumulator(protocol), "plasma": NRMSEAccumulator(protocol)}
    for sd, ks in zip(evals, wev):
        if not ks.size:
            continue
        inside = gather(sd.mask_plasma.astype(float), ks, -1, N_OUT).min(1) > 0
        truth = true_outputs(sd, ks)
        truth.update(EqData(sd.shot).targets(sd.t[ks]))
        cpred = {k: m.predict(sd, ks) for k, m in cur.items()}
        epred = {k: m.predict(sd, ks) for k, m in eqm.items()}
        for name, (c, e) in combos.items():
            pred = dict(cpred[c])
            if e:
                pred.update(epred[e])
            for sig in SIGNALS:
                if sig not in pred:
                    continue
                y, p = truth[sig], pred[sig]
                accs["all"].add(name, sig, sd.shot, y, p)
                if inside.any():
                    accs["plasma"].add(name, sig, sd.shot, y[inside], p[inside])

    out, pair_rows = [], []
    for scope, acc in accs.items():
        tab = acc.summary().reindex(columns=SIGNALS)
        tab["TASK (18 signals)"] = acc.task_nrmse(SIGNALS)
        tab["currents (3)"] = acc.task_nrmse(CURRENTS)
        tab["equilibrium (15)"] = acc.task_nrmse(EQ_OUTPUTS)
        tab.loc["Persistence (currents only)", ["TASK (18 signals)", "equilibrium (15)"]] = np.nan
        tab = tab.loc[list(combos)]
        tab.insert(0, "scope", scope)
        out.append(tab)
        ps = acc.per_shot().assign(scope=scope)
        ps.to_csv(RES / f"task21_per_shot_{protocol}_{split}_{scope}.csv", index=False)
        pair_rows += paired(ps, "A+B + ridge eq. (ours)", ["ARX + ridge eq."], scope)
        pair_rows += paired(ps, "A+B + GBT eq. (ours)", ["ARX + GBT eq."], scope)
        pair_rows += [r for r in paired(ps, "A+B + ridge eq. (ours)", ["Persistence (currents only)"], scope)
                      if r["signal"] != "TASK"]   # persistence has no equilibrium outputs
    tab = pd.concat(out)
    tab.to_csv(RES / f"task21_{protocol}_{split}.csv")
    pr = pd.DataFrame(pair_rows)
    pr.to_csv(RES / f"paired_{protocol}_{split}.csv", index=False)

    pd.set_option("display.width", 220)
    cols = ["scope", "ip", "sol_current", "coil_current", "currents (3)", "equilibrium (15)", "TASK (18 signals)"]
    print(f"\n=== {protocol} / {split}: {len(evals)} shots, {sum(k.size for k in wev)} windows")
    print(tab[cols].round(4).to_string())
    pub = PUBLISHED[protocol]
    print(f"published TaskNRMSE: Mean {pub['Mean']}, CNN {pub['CNN']}, CNN+LSTM {pub['CNN+LSTM']};  "
          f"Ip: {pub['ip']}")
    print(pr[pr.signal.isin(["ip", "TASK"])].round(4).to_string(index=False))
    return tab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--protocol", default="both", choices=["random", "temporal", "both"])
    a = ap.parse_args()
    RES.mkdir(exist_ok=True)
    sel = pd.read_csv(ROOT / "data" / "selection.csv")
    for p in (["random", "temporal"] if a.protocol == "both" else [a.protocol]):
        run(p, a.split, sel)


if __name__ == "__main__":
    main()
