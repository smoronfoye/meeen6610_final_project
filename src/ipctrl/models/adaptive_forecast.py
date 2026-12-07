"""Forecasters whose plasma parameters are adapted online by the Lyapunov observer.

The offline fit gives one parameter vector for all shots. Here the resistive /
offset part of the plasma equation, w = [r, c, theta_p, theta_pIp] multiplying
phi = [Ip, 1, P_NBI, P_NBI Ip], is re-estimated causally along each shot by
``lyapunov_observer``; each 25 ms forecast starting at t_cut uses w_hat(t_cut - dt),
which depends only on data before the forecast window.

AdaptiveAB  : A+B transformer model (benchmark-compliant). The observer's known
              part is m^T dx_c/dt from a causal 1 ms backward difference of the
              measured coil currents.
AdaptiveA   : model A1 with measured loop voltage (controller model).
"""

from __future__ import annotations

import numpy as np

from ipctrl.control.adaptive import lyapunov_observer
from ipctrl.data.preprocess import DT, ShotData
from ipctrl.eval.windows import N_OUT
from ipctrl.models.circuit import IDX_IP, N_V, P_SCALE, X_SCALE, PlasmaModelA, TransformerModelAB
from ipctrl.models.common import actuators, gather, last_input, split_outputs, state

LAG = 4  # 1 ms backward difference


def _phi(ip, p):
    ip_s, p_s = np.nan_to_num(ip) / X_SCALE, np.nan_to_num(p) / P_SCALE
    return np.column_stack([ip_s, np.ones_like(ip_s), p_s, p_s * ip_s])


def _active(sd):
    return np.nan_to_num(sd.ip) > 1e5          # causal: plasma current established


class AdaptiveAB:
    def __init__(self, base: TransformerModelAB, gamma=(20.0, 20.0, 20.0, 20.0), a_m=100.0, sigma=0.0):
        self.base, self.gamma, self.a_m, self.sigma = base, np.asarray(gamma, float), a_m, sigma
        self.name = "A+B adaptive (Lyapunov observer)"

    def fit(self, *a):
        return self

    def estimates(self, sd: ShotData):
        x = state(sd)
        xc = np.nan_to_num(x[:, :IDX_IP]) / X_SCALE
        xd_c = np.zeros_like(xc)
        xd_c[LAG:] = (xc[LAG:] - xc[:-LAG]) / (LAG * DT)
        base = xd_c @ self.base.m
        w0 = np.array([self.base.r, self.base.c0, *self.base.th])
        return lyapunov_observer(sd.ip, base, _phi(sd.ip, sd.power_nbi), w0, self.gamma,
                                 _active(sd), self.a_m, self.sigma)

    def predict(self, sd: ShotData, ks):
        W = self.estimates(sd)[ks - 1]
        u = actuators(sd)
        V = gather(u[:, :N_V], ks, -1, N_OUT - 1)
        P = gather(u[:, N_V], ks, -1, N_OUT - 1)
        return split_outputs(self.base.simulate(last_input(sd, ks), V, P, w=W))


class AdaptiveA:
    def __init__(self, base: PlasmaModelA, gamma=(20.0, 20.0, 20.0, 20.0), a_m=100.0, sigma=0.0):
        assert base.variant == "A1"
        self.base, self.gamma, self.a_m, self.sigma = base, np.asarray(gamma, float), a_m, sigma
        self.name = "A1 adaptive (Lyapunov observer), measured V_loop"

    def fit(self, *a):
        return self

    def estimates(self, sd: ShotData):
        W = self.base.W   # [V, Ip_s, 1, p, p Ip_s]
        base = W[0] * np.nan_to_num(sd.v_loop)
        w0 = W[1:5]
        return lyapunov_observer(sd.ip, base, _phi(sd.ip, sd.power_nbi), w0, self.gamma,
                                 _active(sd), self.a_m, self.sigma)

    def predict(self, sd: ShotData, ks):
        w = self.estimates(sd)[ks - 1]                      # (n, 4)
        a = self.base.W[0]
        VL = gather(np.nan_to_num(sd.v_loop), ks, -1, N_OUT - 1)
        P = gather(sd.power_nbi, ks, -1, N_OUT - 1) / P_SCALE
        ip = sd.ip[ks - 1] / X_SCALE
        out = np.empty_like(VL)
        for t in range(VL.shape[1]):
            f = a * VL[:, t] + w[:, 0] * ip + w[:, 1] + w[:, 2] * P[:, t] + w[:, 3] * P[:, t] * ip
            ip = ip + DT * f
            out[:, t] = ip
        return {"ip": out * X_SCALE}


class AdaptiveABFull(AdaptiveAB):
    """A+B with the coil-plasma coupling m adapted online as well (post-hoc variant).

    Same Lyapunov observer with phi = [dx_c/dt (11), Ip, 1, P, P Ip] and no known
    part; motivated by the coupling changing between MAST campaigns.
    """

    def __init__(self, base: TransformerModelAB, gamma_m=1.0, gamma_w=10.0, a_m=200.0, sigma=0.0):
        super().__init__(base, [gamma_w] * 4, a_m, sigma)
        self.gamma_full = np.r_[np.full(IDX_IP, gamma_m), np.full(4, gamma_w)]
        self.name = "A+B fully adaptive (coupling + resistance)"

    def estimates(self, sd: ShotData):
        x = state(sd)
        xc = np.nan_to_num(x[:, :IDX_IP]) / X_SCALE
        xd_c = np.zeros_like(xc)
        xd_c[LAG:] = (xc[LAG:] - xc[:-LAG]) / (LAG * DT)
        phi = np.column_stack([xd_c, _phi(sd.ip, sd.power_nbi)])
        w0 = np.r_[self.base.m, self.base.r, self.base.c0, self.base.th]
        return lyapunov_observer(sd.ip, np.zeros(len(xc)), phi, w0, self.gamma_full,
                                 _active(sd), self.a_m, self.sigma)

    def predict(self, sd: ShotData, ks):
        Wf = self.estimates(sd)[ks - 1]
        u = actuators(sd)
        V = gather(u[:, :N_V], ks, -1, N_OUT - 1)
        P = gather(u[:, N_V], ks, -1, N_OUT - 1)
        return split_outputs(self.base.simulate(last_input(sd, ks), V, P, w=Wf[:, IDX_IP:], m=Wf[:, :IDX_IP]))
