"""Day 1: select shots, download the needed signals, align them and save.

Usage:
    python scripts/01_build_dataset.py --train 300 --val 50 --test 100 --workers 8

Outputs (under data/):
    selection.csv          shot_id, protocol, split   (sampled from TokaMark splits)
    processed/<shot>.npz   aligned 4 kHz signals + derived quantities
    shot_quality.csv       per-shot quality metrics and the keep/drop decision
"""

from __future__ import annotations

import argparse
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ipctrl.data.fairmast import load_shot  # noqa: E402
from ipctrl.data.preprocess import build_shot, quality_report  # noqa: E402
from ipctrl.data.splits import select_shots  # noqa: E402

PROC = ROOT / "data" / "processed"

# Quality thresholds for keeping a shot.
MIN_PLASMA_S = 0.08
MIN_IP_KA = 200.0
MAX_NAN_FRAC = 0.05


def process(shot: int) -> dict:
    out = PROC / f"{shot}.npz"
    try:
        if out.exists():
            from ipctrl.data.preprocess import ShotData

            sd = ShotData.from_npz(np.load(out, allow_pickle=False))
        else:
            sd = build_shot(load_shot(shot))
            if sd is None:
                return {"shot": shot, "error": "missing required signal"}
            np.savez_compressed(out, **sd.to_npz_dict())
        return quality_report(sd)
    except Exception as e:  # keep going; record the failure
        return {"shot": shot, "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc(limit=2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=300)
    ap.add_argument("--val", type=int, default=50)
    ap.add_argument("--test", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    PROC.mkdir(parents=True, exist_ok=True)
    sel_path = ROOT / "data" / "selection.csv"
    if sel_path.exists():
        sel = pd.read_csv(sel_path)
    else:
        sel = select_shots({"train": args.train, "val": args.val, "test": args.test}, seed=args.seed)
        sel.to_csv(sel_path, index=False)
    shots = sorted(sel.shot_id.unique())
    print(f"{len(shots)} unique shots selected")

    reports = []
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(process, int(s)): s for s in shots}
        for i, f in enumerate(as_completed(futs), 1):
            reports.append(f.result())
            if i % 25 == 0 or i == len(shots):
                n_err = sum("error" in r for r in reports)
                print(f"  {i}/{len(shots)} done ({n_err} errors)", flush=True)

    q = pd.DataFrame(reports)
    if "error" not in q:
        q["error"] = np.nan
    q["keep"] = (
        q["error"].isna()
        & (q["plasma_duration_s"] >= MIN_PLASMA_S)
        & (q["ip_max_kA"] >= MIN_IP_KA)
        & (q["nan_frac"] <= MAX_NAN_FRAC)
    )
    q = q.drop(columns=[c for c in ["tb"] if c in q]).sort_values("shot")
    q.to_csv(ROOT / "data" / "shot_quality.csv", index=False)

    m = sel.merge(q[["shot", "keep"]], left_on="shot_id", right_on="shot", how="left")
    print("\nKept shots per protocol/split:")
    print(m.groupby(["protocol", "split"])["keep"].agg(["sum", "count"]))
    errs = q[q["error"].notna()]
    if len(errs):
        print(f"\n{len(errs)} shots failed, e.g.:\n", errs[["shot", "error"]].head())


if __name__ == "__main__":
    main()
