"""Align raw TokaMark signals onto one time base and derive model quantities.

All signals are mapped onto the pf_active / summary time base (dt = 0.25 ms,
4 kHz), which is where plasma current, coil currents and coil voltages live.

Derived quantities
------------------
* ``v_loop``   : loop voltage  V = -d(psi)/dt from the central-column flux loop
                 (``AMB_FL/CC03``; the flux is total flux in Wb, so no 2*pi).
* ``dip_dt``   : time derivative of the plasma current (Savitzky-Golay).
* ``dsol_dt``  : time derivative of the solenoid (P1) current.
* ``dcoil_dt`` : time derivatives of the PF coil currents.
* EFIT quantities (li, minor radius, ...) are linearly interpolated from their
  ~200 Hz grid, with NaN outside the span of valid reconstructions.

Plasma window
-------------
``mask_plasma`` marks samples where the plasma current is established
(Ip > ip_min) and before the current quench at the end of the shot, where the
reduced circuit model is not expected to hold.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import savgol_filter

DT = 2.5e-4  # 4 kHz common grid
FLUX_LOOP_CHANNEL = "AMB_FL/CC03"
SG_WINDOW_S = 2.0e-3  # Savitzky-Golay window for derivatives (2 ms)
SG_ORDER = 2


@dataclass
class ShotData:
    shot: int
    t: np.ndarray
    ip: np.ndarray
    ip_ref: np.ndarray
    sol_current: np.ndarray
    coil_current: np.ndarray          # (T, n_coils)
    coil_names: list
    coil_voltage: np.ndarray          # (T, 4)  P1 (solenoid), P2, P4, P5
    voltage_names: list
    v_loop: np.ndarray
    power_nbi: np.ndarray
    nbi_available: bool
    ne_line: np.ndarray
    eq: dict = field(default_factory=dict)  # EFIT quantities on the common grid
    dip_dt: np.ndarray = None
    dsol_dt: np.ndarray = None
    dcoil_dt: np.ndarray = None
    mask_plasma: np.ndarray = None

    def to_npz_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "eq"}
        d["coil_names"] = np.array(self.coil_names)
        d["voltage_names"] = np.array(self.voltage_names)
        for k, v in self.eq.items():
            d[f"eq_{k}"] = v
        return d

    @classmethod
    def from_npz(cls, npz) -> "ShotData":
        d = {k: npz[k] for k in npz.files}
        eq = {k[3:]: d.pop(k) for k in list(d) if k.startswith("eq_")}
        d["shot"] = int(d["shot"])
        d["nbi_available"] = bool(d["nbi_available"])
        d["coil_names"] = [str(c) for c in d["coil_names"]]
        d["voltage_names"] = [str(c) for c in d["voltage_names"]]
        return cls(eq=eq, **d)


def _sg_deriv(x: np.ndarray, dt: float, window_s: float = SG_WINDOW_S) -> np.ndarray:
    n = int(round(window_s / dt)) | 1
    n = max(n, SG_ORDER + 2 | 1)
    x = _fill_nan(x)
    return savgol_filter(x, n, SG_ORDER, deriv=1, delta=dt, axis=0)


def _fill_nan(x: np.ndarray) -> np.ndarray:
    """Linear interpolation over interior NaNs (edges held constant)."""
    x = np.array(x, dtype=float, copy=True)
    if x.ndim == 2:
        return np.column_stack([_fill_nan(x[:, i]) for i in range(x.shape[1])])
    bad = ~np.isfinite(x)
    if bad.all():
        return np.zeros_like(x)
    if bad.any():
        idx = np.arange(x.size)
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def _interp(t_new, t, x, left=np.nan, right=np.nan):
    if x.ndim == 2:
        return np.column_stack([_interp(t_new, t, x[:, i], left, right) for i in range(x.shape[1])])
    ok = np.isfinite(x) & np.isfinite(t)
    if ok.sum() < 2:
        return np.full(t_new.shape, np.nan)
    return np.interp(t_new, t[ok], x[ok], left=left, right=right)


def _interp_efit(t_new, t, x, max_gap=0.0125):
    """Interpolate a slow EFIT signal; NaN where the nearest valid point is far."""
    y = _interp(t_new, t, x)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return y
    tv = t[ok]
    j = np.clip(np.searchsorted(tv, t_new), 1, tv.size - 1)
    gap = np.minimum(np.abs(t_new - tv[j - 1]), np.abs(tv[j] - t_new))
    y[gap > max_gap] = np.nan
    return y


def plasma_window(t, ip, ip_min=1.0e5, quench_rate=-2.0e7, guard=5e-3):
    """Boolean mask of the 'established plasma' phase.

    Starts when Ip first exceeds ``ip_min``; ends ``guard`` seconds before the
    current quench, detected as the first time after peak Ip that dIp/dt falls
    below ``quench_rate`` (A/s) or Ip drops below ``ip_min``.
    """
    mask = np.zeros(t.size, dtype=bool)
    ip_f = _fill_nan(ip)
    above = np.flatnonzero(ip_f > ip_min)
    if above.size < 10:
        return mask
    i0 = above[0]
    dip = _sg_deriv(ip_f, np.median(np.diff(t)))
    ipk = i0 + int(np.argmax(ip_f[i0:]))
    after = np.arange(ipk, t.size)
    end_cands = after[(dip[after] < quench_rate) | (ip_f[after] < ip_min)]
    i1 = end_cands[0] if end_cands.size else t.size - 1
    t_end = t[i1] - guard
    mask[i0:] = True
    mask &= t <= t_end
    mask &= ip_f > ip_min
    return mask


def build_shot(raw: dict) -> ShotData | None:
    """Convert the dict returned by ``fairmast.load_shot`` into aligned ShotData."""
    need = ["ip", "ip_ref", "sol_current", "coil_current", "coil_voltage", "flux_loop"]
    if any(raw.get(k) is None for k in need):
        return None
    t_ip, ip, _ = raw["ip"]
    t = np.arange(t_ip[0], t_ip[-1] + 0.5 * DT, DT)
    on = lambda key: _interp(t, *raw[key][:2])

    tf, flux, chf = raw["flux_loop"]
    ch = chf.index(FLUX_LOOP_CHANNEL) if chf and FLUX_LOOP_CHANNEL in chf else 0
    v_loop_native = -_sg_deriv(flux[:, ch], np.median(np.diff(tf)))
    v_loop = _interp(t, tf, v_loop_native)

    tc, cc, coil_names = raw["coil_current"]
    tv, cv, v_names = raw["coil_voltage"]
    v_names = [n.replace("/xdc/pf/f/", "P").replace("XDC_PF_F_", "").upper() for n in v_names]
    coil_names = [n.replace("AMC_", "").replace(" FEED CURRENT", "") for n in coil_names]

    nbi_available = raw.get("power_nbi") is not None
    power_nbi = on("power_nbi") if nbi_available else np.zeros_like(t)
    power_nbi = np.clip(_fill_nan(power_nbi), 0, None)

    eq = {}
    for k in ["li", "minor_radius", "magnetic_axis_r", "elongation", "vloop_efit"]:
        if raw.get(k) is not None:
            te, xe, _ = raw[k]
            eq[k] = _interp_efit(t, te, xe)

    ip_a = on("ip")
    sol = on("sol_current")
    coil = _interp(t, tc, cc)
    sd = ShotData(
        shot=int(raw["shot"]), t=t, ip=ip_a, ip_ref=on("ip_ref"), sol_current=sol,
        coil_current=coil, coil_names=coil_names, coil_voltage=_interp(t, tv, cv),
        voltage_names=v_names, v_loop=v_loop, power_nbi=power_nbi,
        nbi_available=nbi_available,
        ne_line=on("ne_line") if raw.get("ne_line") is not None else np.full_like(t, np.nan),
        eq=eq,
    )
    sd.dip_dt = _sg_deriv(ip_a, DT)
    sd.dsol_dt = _sg_deriv(sol, DT)
    sd.dcoil_dt = _sg_deriv(coil, DT)
    sd.mask_plasma = plasma_window(t, ip_a)
    return sd


def quality_report(sd: ShotData) -> dict:
    """Simple per-shot quality metrics used for shot selection."""
    m = sd.mask_plasma
    dur = m.sum() * DT
    rep = {
        "shot": sd.shot,
        "plasma_duration_s": dur,
        "ip_max_kA": float(np.nanmax(sd.ip) / 1e3),
        "nbi": sd.nbi_available and float(np.nanmax(sd.power_nbi)) > 1e5,
        "nbi_max_MW": float(np.nanmax(sd.power_nbi) / 1e6),
    }
    if dur > 0:
        rep["nan_frac"] = float(np.mean([
            np.isnan(sd.ip[m]).mean(), np.isnan(sd.v_loop[m]).mean(),
            np.isnan(sd.sol_current[m]).mean(), np.isnan(sd.coil_voltage[m]).mean(),
        ]))
        li = sd.eq.get("li")
        rep["li_valid_frac"] = float(np.isfinite(li[m]).mean()) if li is not None else 0.0
        rep["vloop_median"] = float(np.nanmedian(sd.v_loop[m]))
    else:
        rep.update(nan_frac=1.0, li_valid_frac=0.0, vloop_median=np.nan)
    return rep
