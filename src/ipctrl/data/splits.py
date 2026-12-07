"""TokaMark train/val/test splits and signal-availability metadata.

We reuse the official TokaMark shot-level splits so that our numbers are
comparable with the published Task 2-1 baselines. The metadata CSVs are
fetched from the TokaMark GitHub repository and cached under data/metadata.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[3]
META_DIR = ROOT / "data" / "metadata"
RAW = "https://raw.githubusercontent.com/UKAEA-IBM-STFC-Fusion-FMs/tokamark/main/src"
FILES = {
    "random": f"{RAW}/tokamark/metadata/TokaMark_data_splits.csv",
    "temporal": f"{RAW}/tokamark/metadata/TokaMark_temporal_data_splits.csv",
    "availability": f"{RAW}/MAST_tools/metadata/signal_availability.csv",
    "stats_random": f"{RAW}/tokamark/metadata/random_split_signals_stats.yaml",
    "stats_temporal": f"{RAW}/tokamark/metadata/temporal_split_signals_stats.yaml",
}

# TokaMark signal names this project needs in every selected shot.
REQUIRED_SIGNALS = [
    "summary-ip", "pulse_schedule-i_plasma", "pf_active-coil_current",
    "pf_active-solenoid_current", "pf_active-coil_voltage", "magnetics-flux_loop_flux",
    "equilibrium-li",
]


def fetch(name: str) -> Path:
    META_DIR.mkdir(parents=True, exist_ok=True)
    url = FILES[name]
    path = META_DIR / url.rsplit("/", 1)[1]
    if not path.exists():
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


def load_split(protocol: str = "random") -> pd.DataFrame:
    df = pd.read_csv(fetch(protocol))
    df["split"] = np.select([df.train, df.val, df.test], ["train", "val", "test"], default="none")
    return df[["shot_id", "split"]]


def load_availability() -> pd.DataFrame:
    return pd.read_csv(fetch("availability"))


def signal_std(signal: str, protocol: str = "random") -> float:
    """Global std used by TokaMark to normalise RMSE into NRMSE."""
    import yaml

    stats = yaml.safe_load(fetch(f"stats_{protocol}").read_text())
    return float(stats[signal]["std"])


def select_shots(n_per_split: dict, seed: int = 0) -> pd.DataFrame:
    """Sample shots for both protocols among shots with all required signals.

    Returns a long table: shot_id, protocol, split.
    """
    avail = load_availability()
    ok = avail.loc[avail[REQUIRED_SIGNALS].all(axis=1), "shot_id"]
    rng = np.random.default_rng(seed)
    rows = []
    for protocol in ("random", "temporal"):
        sp = load_split(protocol)
        sp = sp[sp.shot_id.isin(ok)]
        for split, n in n_per_split.items():
            pool = sp.loc[sp.split == split, "shot_id"].to_numpy()
            pick = rng.choice(pool, size=min(n, pool.size), replace=False)
            rows += [(int(s), protocol, split) for s in np.sort(pick)]
    return pd.DataFrame(rows, columns=["shot_id", "protocol", "split"])
