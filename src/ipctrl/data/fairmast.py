"""Minimal reader for the TokaMark/FAIR-MAST per-shot zarr stores.

The TokaMark benchmark data is served as one consolidated zarr (v2) store per
shot at ``https://s3.echo.stfc.ac.uk/mast/tokamark/v1/<shot>.zarr``. We read it
over plain HTTPS with ``requests`` (which honours the environment's proxy and CA
settings) and cache every chunk we touch on local disk, so only the arrays we
actually use are ever downloaded.
"""

from __future__ import annotations

import os
import time
from collections.abc import MutableMapping
from pathlib import Path

import numpy as np
import requests
import zarr

BASE_URL = "https://s3.echo.stfc.ac.uk/mast/tokamark/v1"
DEFAULT_CACHE = Path(os.environ.get("IPCTRL_CACHE", Path(__file__).resolve().parents[3] / "data" / "cache"))

# Signals used by this project, as (zarr group, array name).
SIGNALS = {
    # plasma current and its reference
    "ip": ("summary", "ip"),
    "ip_ref": ("pulse_schedule", "i_plasma"),
    # coil currents / voltages (pf_active time base, ~4 kHz)
    "sol_current": ("pf_active", "solenoid_current"),
    "coil_current": ("pf_active", "coil_current"),
    "coil_voltage": ("pf_active", "coil_voltage"),
    # magnetics (flux loops give the loop voltage via -dpsi/dt)
    "flux_loop": ("magnetics", "flux_loop_flux"),
    # heating / fuelling
    "power_nbi": ("summary", "power_nbi"),
    "ne_line": ("summary", "line_average_n_e"),
    "ne_ref": ("pulse_schedule", "n_e_line"),
    # slow equilibrium quantities (EFIT, ~200 Hz)
    "li": ("equilibrium", "li"),
    "minor_radius": ("equilibrium", "minor_radius"),
    "magnetic_axis_r": ("equilibrium", "magnetic_axis_r"),
    "elongation": ("equilibrium", "elongation"),
    "vloop_efit": ("equilibrium", "vloop_dynamic"),
}

# Task 2-1 equilibrium outputs (for the full-task evaluation).
EQ_OUTPUTS = [
    "elongation", "elongation_axis", "triangularity_upper", "triangularity_lower",
    "x_point_r", "x_point_z", "minor_radius", "magnetic_axis_r", "magnetic_axis_z",
    "q95", "beta_tor", "beta_pol", "beta_normal", "bvac_rmag", "bphi_rmag",
]

_session = requests.Session()


class CachedHTTPStore(MutableMapping):
    """Read-only zarr store: HTTP GET with an on-disk cache of every key."""

    def __init__(self, url: str, cache_dir: Path, retries: int = 4):
        self.url = url.rstrip("/")
        self.cache_dir = Path(cache_dir)
        self.retries = retries

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / key

    def __getitem__(self, key: str) -> bytes:
        path = self._cache_path(key)
        if path.exists():
            return path.read_bytes()
        for attempt in range(self.retries):
            try:
                r = _session.get(f"{self.url}/{key}", timeout=60)
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue
            if r.status_code in (403, 404):
                raise KeyError(key)
            if r.status_code == 200:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(path.suffix + ".tmp")
                tmp.write_bytes(r.content)
                tmp.replace(path)
                return r.content
            time.sleep(2 ** attempt)
        raise OSError(f"failed to fetch {self.url}/{key}")

    def __contains__(self, key) -> bool:  # avoid a network round trip per probe
        try:
            self[key]
            return True
        except KeyError:
            return False

    def __setitem__(self, key, value):
        raise PermissionError("read-only store")

    def __delitem__(self, key):
        raise PermissionError("read-only store")

    def __iter__(self):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError


def open_shot(shot: int, cache_dir: Path = DEFAULT_CACHE) -> zarr.Group:
    store = CachedHTTPStore(f"{BASE_URL}/{shot}.zarr", Path(cache_dir) / f"{shot}.zarr")
    return zarr.open_consolidated(store, mode="r")


def _time_for(group: zarr.Group, grp: str, name: str) -> np.ndarray:
    dims = group[f"{grp}/{name}"].attrs.get("_ARRAY_DIMENSIONS", [])
    tdim = next((d for d in dims if d.startswith("time")), "time")
    return np.asarray(group[f"{grp}/{tdim}"][:], dtype=float)


def load_signal(group: zarr.Group, key: str):
    """Return (time, values, channel_names) for a project signal key or 'grp/name'."""
    grp, name = SIGNALS.get(key, tuple(key.split("/", 1)))
    arr = group[f"{grp}/{name}"]
    values = np.asarray(arr[:], dtype=float)
    t = _time_for(group, grp, name)
    dims = arr.attrs.get("_ARRAY_DIMENSIONS", [])
    channels = None
    if values.ndim == 2:
        cdim = dims[0] if dims else None
        if cdim and f"{grp}/{cdim}" in group:
            channels = [str(c) for c in group[f"{grp}/{cdim}"][:]]
        if values.shape[1] == t.size and values.shape[0] != t.size:
            values = values.T  # always return (time, channel)
    return t, values, channels


def load_shot(shot: int, keys=None, cache_dir: Path = DEFAULT_CACHE) -> dict:
    """Load a set of signals for one shot. Missing signals are returned as None."""
    g = open_shot(shot, cache_dir)
    keys = list(SIGNALS) if keys is None else keys
    out = {"shot": shot}
    for k in keys:
        try:
            out[k] = load_signal(g, k)
        except KeyError:
            out[k] = None
    return out
