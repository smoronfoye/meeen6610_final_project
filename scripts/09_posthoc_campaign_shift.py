"""Post-hoc analysis: campaign shift on the temporal split (M5-M7 train -> M8-M9 test).

Designed AFTER seeing that the A+B transformer model, better than ARX on the
temporal validation shots (same campaigns as training), is worse than ARX on the
temporal test shots (later campaigns). Hypothesis: the coil-plasma coupling m
depends on the machine configuration and shifted between campaigns, while the
plasma's own L_p, R_p (model A) transfer.

Test: adapt the coupling online with the same Lyapunov observer
(``AdaptiveABFull``). Gains were fixed on validation shots (Gamma_m = 100,
Gamma_w = 10, a_m = 200); the test set is only used for this one evaluation.

Usage: python scripts/09_posthoc_campaign_shift.py
Output: results/posthoc_campaign_shift.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ipctrl.data.preprocess import ShotData  # noqa: E402
from ipctrl.eval.metrics import NRMSEAccumulator  # noqa: E402
from ipctrl.eval.windows import N_OUT, task21_windows  # noqa: E402
from ipctrl.models.adaptive_forecast import AdaptiveA, AdaptiveAB, AdaptiveABFull  # noqa: E402
from ipctrl.models.baselines import ARXModel  # noqa: E402
from ipctrl.models.circuit import PlasmaModelA, TransformerModelAB  # noqa: E402
from ipctrl.models.common import gather, true_outputs  # noqa: E402


def load(sel, protocol, split):
    return [ShotData.from_npz(np.load(ROOT / "data/processed" / f"{s}.npz"))
            for s in sel.loc[(sel.protocol == protocol) & (sel.split == split), "shot_id"]]


def main():
    sel = pd.read_csv(ROOT / "data/selection.csv")
    camp = pd.read_csv(ROOT / "data/metadata/TokaMark_temporal_data_splits.csv")[["shot_id", "campaign"]]
    rows = []
    for protocol in ("random", "temporal"):
        train = load(sel, protocol, "train")
        wtr = [task21_windows(s).k for s in train]
        ab = TransformerModelAB(True).fit(train)
        a1 = PlasmaModelA("A1").fit(train)
        models = [ARXModel().fit(train, wtr), ab, AdaptiveAB(ab, [10] * 4, 200),
                  AdaptiveABFull(ab, gamma_m=100, gamma_w=10, a_m=200), a1, AdaptiveA(a1, [10] * 4, 200)]
        for split in ("val", "test"):
            acc = NRMSEAccumulator(protocol)
            for sd in load(sel, protocol, split):
                ks = task21_windows(sd).k
                ks = ks[gather(sd.mask_plasma.astype(float), ks, -1, N_OUT).min(1) > 0]
                if not ks.size:
                    continue
                y = true_outputs(sd, ks)["ip"]
                for m in models:
                    acc.add(m.name, "ip", sd.shot, y, m.predict(sd, ks)["ip"])
            df = acc.per_shot().assign(protocol=protocol, split=split)
            rows.append(df)
    df = pd.concat(rows).merge(camp, left_on="shot", right_on="shot_id", how="left")
    df.to_csv(ROOT / "results/posthoc_campaign_shift_per_shot.csv", index=False)
    summ = df.groupby(["protocol", "split", "model"]).nrmse.mean().unstack("model")
    summ.to_csv(ROOT / "results/posthoc_campaign_shift.csv")
    pd.set_option("display.width", 250)
    summ.columns = [c[:28] for c in summ.columns]
    print(summ.round(4).to_string())
    t = df[(df.protocol == "temporal") & (df.split == "test")].pivot_table(index="shot", columns="model", values="nrmse")
    full, fixed, arx = "A+B fully adaptive (coupling + resistance)", "A+B: transformer circuit + NBI", "ARX (ridge)"
    for a, b in [(full, fixed), (full, arx)]:
        d = t[a] - t[b]
        print(f"temporal test: {a[:26]} - {b[:26]}: mean {d.mean():+.4f}, better in {np.mean(d < 0):.0%}, "
              f"p={wilcoxon(d).pvalue:.2g}")
    by_c = df[(df.protocol == "temporal") & (df.split == "test")].groupby(["campaign", "model"]).nrmse.mean().unstack()
    by_c.columns = [c[:28] for c in by_c.columns]
    print(by_c.round(4).to_string())


if __name__ == "__main__":
    main()
