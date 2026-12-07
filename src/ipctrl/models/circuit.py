"""Physics-based reduced circuit models of the MAST plasma current.

Model B: coupled coil + plasma circuit (benchmark-compliant forecaster)
-----------------------------------------------------------------------
For magnetically coupled circuits  V = R i + L di/dt  (L, R const. over 25 ms)
    di/dt = L^{-1} V - L^{-1} R i
so every current derivative is linear in all currents and all coil voltages.
State x = [I_sol, I_coil(10), I_p], input V = coil voltages [P1, P2, P4, P5].

    coil rows   : dx_c/dt = A_c x + B_c V + c_c
    plasma row  : dIp/dt  = a_p x + b_p V + c_p + theta^T phi(z)

phi(z) carries the state dependence of the plasma resistance, which falls as the
plasma is heated: phi = [P_NBI, I_p P_NBI] (only actuators and states, so the
model stays usable inside the Task 2-1 information set). All coefficients are
found by (lightly regularised) least squares on measured current derivatives;
forecasts integrate the ODE from the last measured state with the known future
coil voltages and NBI power.

Model A: plasma circuit with the loop voltage as input (controller model)
--------------------------------------------------------------------------
    L_p dIp/dt = V_loop - R_p I_p - Ldot_p I_p
 => dIp/dt = g0 [ V_loop + theta^T phi(z) ],   g0 = 1/L_p
Here V_loop is measured by the central-column flux loop. Because V_loop is a
magnetic diagnostic, its future values are not part of the Task 2-1 inputs;
A is therefore evaluated with the measured loop voltage over the horizon
("input-given" forecast), which is exactly the setting of the controller.
"""

from __future__ import annotations

import numpy as np

from ipctrl.data.preprocess import DT, ShotData
from ipctrl.eval.windows import N_OUT
from ipctrl.models.common import IDX_IP, N_V, N_X, actuators, gather, last_input, split_outputs, state, state_dot

X_SCALE = 1e5   # A
V_SCALE = 1e3   # V
P_SCALE = 1e6   # W


def _ridge(F, y, lam):
    s = np.sqrt((F ** 2).mean(0)) + 1e-12
    Fs = F / s
    A = Fs.T @ Fs
    reg = lam * np.trace(A) / A.shape[0]
    reg_m = reg * np.eye(A.shape[0])
    return np.linalg.solve(A + reg_m, Fs.T @ y) / s[:, None]


class CircuitModelB:
    """Coupled coil-plasma circuit identified from data (forecaster for Task 2-1)."""

    # PF coils with no measured supply voltage (P3): their current is not driven by a
    # known input, so the model holds them at the last measured value.
    UNDRIVEN = ("P3",)

    def __init__(self, use_nbi: bool = True, lam: float = 1e-6, sub: int = 2):
        self.use_nbi, self.lam, self.sub = use_nbi, lam, sub
        self.name = "B: circuit + NBI" if use_nbi else "B: linear circuit"

    # features ---------------------------------------------------------------
    def _coil_feats(self, x, V):
        return np.column_stack([x / X_SCALE, V / V_SCALE, np.ones(len(x))])

    def _plasma_feats(self, x, V, P):
        cols = [x / X_SCALE, V / V_SCALE, np.ones(len(x))]
        if self.use_nbi:
            p = P / P_SCALE
            cols += [p, p * x[:, IDX_IP] / X_SCALE]
        return np.column_stack(cols)

    # fit --------------------------------------------------------------------
    def fit(self, shots, windows=None):
        Fc, Yc, Fp, Yp = [], [], [], []
        for sd in shots:
            x, xd, u = state(sd), state_dot(sd), actuators(sd)
            V, P = u[:, :N_V], u[:, N_V]
            idx = np.arange(0, len(x), self.sub)
            ok = np.isfinite(x[idx]).all(1) & np.isfinite(xd[idx]).all(1) & np.isfinite(V[idx]).all(1)
            i = idx[ok]
            Fc.append(self._coil_feats(x[i], V[i]))
            Yc.append(xd[i, :IDX_IP] / X_SCALE)
            j = i[sd.mask_plasma[i]]
            Fp.append(self._plasma_feats(x[j], V[j], P[j]))
            Yp.append(xd[j, IDX_IP:] / X_SCALE)
        Fc, Yc, Fp, Yp = map(np.concatenate, (Fc, Yc, Fp, Yp))
        names = list(shots[0].coil_names)
        self.held = [1 + i for i, n in enumerate(names) if n.startswith(self.UNDRIVEN)]
        self.Wc = _ridge(Fc, Yc, self.lam)            # (n_feat_c, 11)
        self.Wp = _ridge(Fp, Yp, self.lam)            # (n_feat_p, 1)
        self.n_train = (len(Fc), len(Fp))
        self._prepare()
        return self

    def _prepare(self):
        # continuous-time matrices in scaled units: xdot_s = A x_s + B v_s + c (+ NBI terms)
        A = np.zeros((N_X, N_X))
        B = np.zeros((N_X, N_V))
        c = np.zeros(N_X)
        A[:IDX_IP] = self.Wc[:N_X].T
        B[:IDX_IP] = self.Wc[N_X:N_X + N_V].T
        c[:IDX_IP] = self.Wc[N_X + N_V]
        A[IDX_IP] = self.Wp[:N_X, 0]
        B[IDX_IP] = self.Wp[N_X:N_X + N_V, 0]
        c[IDX_IP] = self.Wp[N_X + N_V, 0]
        for i in getattr(self, "held", []):
            A[i], B[i], c[i] = 0.0, 0.0, 0.0
        self.A, self.B, self.c = A, B, c
        self.e_p = self.Wp[N_X + N_V + 1:, 0] if self.use_nbi else np.zeros(2)
        lam = np.linalg.eigvals(A)
        self.eig = lam
        self.n_sub = int(np.ceil(np.max(np.abs(lam)) * DT / 0.5)) if lam.size else 1
        self.n_sub = max(1, min(self.n_sub, 50))

    # forecast ---------------------------------------------------------------
    def simulate(self, x0, V, P):
        """x0 (n, N_X) [A]; V (n, T, 4) [V]; P (n, T) [W] -> states (n, T, N_X) after each step."""
        n, T = V.shape[:2]
        xs = x0 / X_SCALE
        out = np.empty((n, T, N_X))
        h = DT / self.n_sub
        for t in range(T):
            v = np.nan_to_num(V[:, t] / V_SCALE)
            p = np.nan_to_num(P[:, t] / P_SCALE)
            for _ in range(self.n_sub):
                xd = xs @ self.A.T + v @ self.B.T + self.c
                xd[:, IDX_IP] += self.e_p[0] * p + self.e_p[1] * p * xs[:, IDX_IP]
                xs = xs + h * xd
            out[:, t] = xs
        return out * X_SCALE

    def predict(self, sd: ShotData, ks):
        u = actuators(sd)
        # inputs applied over steps k-1 ... k+N_OUT-2 (zero-order hold)
        V = gather(u[:, :N_V], ks, -1, N_OUT - 1)
        P = gather(u[:, N_V], ks, -1, N_OUT - 1)
        return split_outputs(self.simulate(last_input(sd, ks), V, P))


class TransformerModelAB(CircuitModelB):
    """Coil rows of B + transformer-form plasma equation (the A+B hybrid).

    Substituting the flux linkage of the plasma,  psi = sum_j M_pj I_j + L_p I_p,
    into the plasma circuit of model A gives
        dIp/dt = m^T dx_c/dt - r I_p + c + theta^T phi(z),   m_j = -M_pj / L_eff
    i.e. the plasma current responds to the *rate of change* of the coil
    currents (solenoid + PF), which model B forecasts well. phi = [P_NBI, P_NBI I_p].
    Forecasting integrates both: x_c from the coil rows, then
        I_p(t) = I_p(k-1) + m^T (x_c(t) - x_c(k-1)) + int(-r I_p + c + theta^T phi) dt
    so no derivative of a measured signal is needed at forecast time.
    """

    def __init__(self, use_nbi: bool = True, lam: float = 1e-6, sub: int = 2):
        super().__init__(use_nbi, lam, sub)
        self.name = "A+B: transformer circuit" + (" + NBI" if use_nbi else "")

    def _tp_feats(self, xd_c, ip, P):
        cols = [xd_c / X_SCALE, ip[:, None] / X_SCALE, np.ones((len(ip), 1))]
        if self.use_nbi:
            p = (P / P_SCALE)[:, None]
            cols += [p, p * ip[:, None] / X_SCALE]
        return np.column_stack(cols)

    def fit(self, shots, windows=None):
        super().fit(shots, windows)       # coil rows (and an unused state-space plasma row)
        F, Y = [], []
        for sd in shots:
            x, xd, P = state(sd), state_dot(sd), sd.power_nbi
            i = np.arange(0, len(x), self.sub)
            i = i[sd.mask_plasma[i]]
            i = i[np.isfinite(xd[i]).all(1) & np.isfinite(x[i]).all(1)]
            F.append(self._tp_feats(xd[i, :IDX_IP], x[i, IDX_IP], P[i]))
            Y.append(xd[i, IDX_IP] / X_SCALE)
        self.Wt = _ridge(np.concatenate(F), np.concatenate(Y)[:, None], self.lam)[:, 0]
        self.m = self.Wt[:IDX_IP]
        self.r, self.c0 = self.Wt[IDX_IP], self.Wt[IDX_IP + 1]
        self.th = self.Wt[IDX_IP + 2:] if self.use_nbi else np.zeros(2)
        return self

    def simulate(self, x0, V, P, w=None, m=None):
        """w: optional per-window plasma-row parameters (n, 4) = [r, c0, th_p, th_pIp];
        m: optional per-window coupling vectors (n, 11)."""
        n, T = V.shape[:2]
        xs = x0 / X_SCALE
        out = np.empty((n, T, N_X))
        h = DT / self.n_sub
        Ac, Bc, cc = self.A[:IDX_IP], self.B[:IDX_IP], self.c[:IDX_IP]
        r, c0, t0, t1 = (self.r, self.c0, self.th[0], self.th[1]) if w is None else w.T
        for t in range(T):
            v = np.nan_to_num(V[:, t] / V_SCALE)
            p = np.nan_to_num(P[:, t] / P_SCALE)
            for _ in range(self.n_sub):
                xd_c = xs @ Ac.T + v @ Bc.T + cc
                ip = xs[:, IDX_IP]
                coup = xd_c @ self.m if m is None else np.einsum("ij,ij->i", xd_c, m)
                dip = coup + r * ip + c0 + t0 * p + t1 * p * ip
                xs[:, :IDX_IP] += h * xd_c
                xs[:, IDX_IP] += h * dip
            out[:, t] = xs
        return out * X_SCALE


class PlasmaModelA:
    """Plasma circuit with loop voltage input; forecast given the measured V_loop."""

    VARIANTS = {
        "A0": "constant L_p, R_p",
        "A1": "+ NBI-dependent resistance",
        "A2": "+ NBI + l_i-dependent inductance",
    }

    def __init__(self, variant: str = "A1", lam: float = 1e-6, sub: int = 2):
        self.variant, self.lam, self.sub = variant, lam, sub
        self.name = f"{variant}: plasma circuit ({self.VARIANTS[variant]}), measured V_loop"

    def phi(self, vl, ip, P, li):
        """Regressors; the model is dIp/dt = W^T phi."""
        ip_s, p = ip / X_SCALE, P / P_SCALE
        cols = [vl, ip_s, np.ones_like(vl)]
        if self.variant in ("A1", "A2"):
            cols += [p, p * ip_s]
        if self.variant == "A2":
            dli = li - 1.0
            cols += [vl * dli, ip_s * dli]
        return np.column_stack(cols)

    @staticmethod
    def _li(sd):
        li = sd.eq.get("li", np.full_like(sd.t, np.nan))
        med = np.nanmedian(li) if np.isfinite(li).any() else 1.0
        return np.where(np.isfinite(li) & (li > 0.2) & (li < 3), li, med)

    def fit(self, shots, windows=None):
        F, Y = [], []
        for sd in shots:
            i = np.arange(0, len(sd.t), self.sub)
            i = i[sd.mask_plasma[i]]
            ok = np.isfinite(sd.v_loop[i]) & np.isfinite(sd.dip_dt[i]) & np.isfinite(sd.ip[i])
            i = i[ok]
            F.append(self.phi(sd.v_loop[i], sd.ip[i], sd.power_nbi[i], self._li(sd)[i]))
            Y.append(sd.dip_dt[i] / X_SCALE)
        F, Y = np.concatenate(F), np.concatenate(Y)[:, None]
        self.W = _ridge(F, Y, self.lam)[:, 0]
        return self

    def physical_params(self):
        """Nominal L_p [H] and R_p [Ohm] (at P_NBI = 0, l_i = 1)."""
        a, b = self.W[0], self.W[1]           # dIp/dt [1e5 A/s] = a V + b Ip[1e5 A]
        L = 1.0 / (a * X_SCALE)               # dIp/dt [A/s] = (1e5 a) V + b Ip
        R = -b * L
        return {"L_p_uH": L * 1e6, "R_p_uOhm": R * 1e6, "tau_LR_ms": 1e3 * L / R}

    def simulate(self, ip0, VL, P, LI):
        n, T = VL.shape
        ip = ip0.astype(float).copy()
        out = np.empty((n, T))
        for t in range(T):
            f = self.phi(VL[:, t], ip, P[:, t], LI[:, t]) @ self.W
            ip = ip + DT * f * X_SCALE
            out[:, t] = ip
        return out

    def predict(self, sd: ShotData, ks):
        VL = gather(np.nan_to_num(sd.v_loop), ks, -1, N_OUT - 1)
        P = gather(sd.power_nbi, ks, -1, N_OUT - 1)
        LI = gather(self._li(sd), ks, -1, N_OUT - 1)
        return {"ip": self.simulate(sd.ip[ks - 1], VL, P, LI)}
