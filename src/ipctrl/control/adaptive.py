"""Lyapunov-based adaptive plasma-current control and online estimation (model A).

Reduced model (model A, Sec. II of the proposal):
    dIp/dt = g0 [ u + theta^T phi(z) ] + d(t),     u = V_loop  (virtual input)
    phi(z) = [ Ip/1e5, P_NBI Ip/1e11, 1, P_NBI/1e6 ]
theta collects the (state-dependent) resistive terms; g0 = 1/L_p is the nominal
control effectiveness identified offline.

Controller (certainty equivalence + feedback linearisation)
    e      = Ip - Ip_ref
    u      = (1/g0) (dIp_ref/dt - k e) - theta_hat^T phi
    closed loop:  de/dt = -k e + g0 theta_tilde^T phi + d,   theta_tilde = theta - theta_hat
Lyapunov function
    V = e^2/2 + (g0/2) theta_tilde^T Gamma^{-1} theta_tilde
    dV/dt = -k e^2 + e d + g0 theta_tilde^T (phi e - Gamma^{-1} dtheta_hat/dt)
Adaptive law  dtheta_hat/dt = Gamma (phi e - sigma (theta_hat - theta_0)), then projection
    =>  dV/dt = -k e^2 + e d - g0 sigma theta_tilde^T (theta_hat - theta_0)
* d = 0, sigma = 0:  dV/dt = -k e^2 <= 0, V bounded, e in L2, de/dt bounded
  => e -> 0 (Barbalat); theta_hat bounded.
* |d| <= d_max, sigma > 0: uniformly ultimately bounded; e.g.
  |e| ultimately <= d_max/k + sqrt(g0 sigma/k) |theta - theta_0| (sigma-modification).
Projection onto a box keeps the estimates physical and never increases V.

Online estimator on measured data (series-parallel observer)
    dIp_hat/dt = -a_m (Ip_hat - Ip) + g0 [ V_loop + theta_hat^T phi ]
    eps = Ip_hat - Ip,   d eps/dt = -a_m eps - g0 theta_tilde^T phi
    V = eps^2/2 + (g0/2) theta_tilde^T Gamma^{-1} theta_tilde,  dtheta_hat/dt = -Gamma phi eps
    => dV/dt = -a_m eps^2 <= 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

IP_S, P_S = 1e5, 1e6


def regressor(ip, p_nbi):
    ip_s, p = np.asarray(ip) / IP_S, np.asarray(p_nbi) / P_S
    return np.stack([ip_s, p * ip_s, np.ones_like(ip_s), p], -1)


@dataclass
class NominalModel:
    """g0 [A/(V s)] and theta0 (in volts per regressor unit) from the offline fit of A1."""

    g0: float
    theta0: np.ndarray

    @classmethod
    def from_A1(cls, W: np.ndarray) -> "NominalModel":
        # A1: dIp/dt / 1e5 = W0 V + W1 Ip_s + W2 + W3 p + W4 p Ip_s
        a = W[0]
        g0 = a * IP_S
        theta0 = np.array([W[1], W[4], W[2], W[3]]) / a
        return cls(g0=g0, theta0=theta0)


class PIDController:
    name = "PID"

    def __init__(self, kp, ki, kd=0.0, u_max=10.0, dt=2.5e-4, tau_d=1e-3):
        self.kp, self.ki, self.kd, self.u_max, self.dt, self.tau_d = kp, ki, kd, u_max, dt, tau_d
        self.reset()

    def reset(self, *_):
        self.i, self.e_prev, self.de = 0.0, None, 0.0

    def __call__(self, t, ip, ip_ref, dip_ref, p_nbi):
        e = ip_ref - ip                                  # PID acts on the reference minus output
        if self.e_prev is not None:                       # filtered derivative
            a = self.dt / (self.tau_d + self.dt)
            self.de = (1 - a) * self.de + a * (e - self.e_prev) / self.dt
        self.e_prev = e
        u_unsat = self.kp * e + self.ki * self.i + self.kd * self.de
        u = float(np.clip(u_unsat, -self.u_max, self.u_max))
        if u == u_unsat or np.sign(e) != np.sign(u_unsat):  # conditional-integration anti-windup
            self.i += e * self.dt
        return u


class CEController:
    """Certainty-equivalence feedback-linearising controller; adaptive if Gamma > 0."""

    def __init__(self, nominal: NominalModel, k=100.0, gamma=None, sigma=0.0, u_max=10.0,
                 dt=2.5e-4, theta_box=None, name=None):
        self.nom, self.k, self.u_max, self.dt = nominal, k, u_max, dt
        self.gamma = np.zeros(4) if gamma is None else np.asarray(gamma, float)
        self.sigma = sigma
        self.box = theta_box
        self.adaptive = bool(np.any(self.gamma > 0))
        self.name = name or ("Adaptive (Lyapunov)" if self.adaptive else "Fixed-parameter")
        self.reset()

    def reset(self, theta_init=None):
        self.theta = self.nom.theta0.copy() if theta_init is None else np.array(theta_init, float)
        self.history = []

    def __call__(self, t, ip, ip_ref, dip_ref, p_nbi):
        e = ip - ip_ref
        phi = regressor(ip, p_nbi)
        u_des = (dip_ref - self.k * e) / self.nom.g0 - self.theta @ phi
        u = float(np.clip(u_des, -self.u_max, self.u_max))
        if self.adaptive:
            # e in units of 1e5 A keeps Gamma well scaled; freeze adaptation while saturated
            if u == u_des:
                dth = self.gamma * (phi * e / IP_S - self.sigma * (self.theta - self.nom.theta0))
                self.theta = self.theta + self.dt * dth
                if self.box is not None:
                    self.theta = np.clip(self.theta, self.box[0], self.box[1])
            self.history.append(self.theta.copy())
        return u


def online_estimate(t, ip, v_loop, p_nbi, nominal: NominalModel, gamma, a_m=200.0, sigma=0.0, theta_box=None):
    """Run the Lyapunov observer/adaptive law along measured data. Returns (theta_hat(t), ip_hat(t))."""
    n = len(t)
    th = nominal.theta0.copy()
    ip_hat = float(ip[0])
    TH, IPH = np.empty((n, 4)), np.empty(n)
    gamma = np.asarray(gamma, float)
    for i in range(n):
        TH[i], IPH[i] = th, ip_hat
        if i == n - 1:
            break
        dt = t[i + 1] - t[i]
        phi = regressor(ip[i], p_nbi[i])
        eps = (ip_hat - ip[i]) / IP_S
        ip_hat += dt * (-a_m * (ip_hat - ip[i]) + nominal.g0 * (v_loop[i] + th @ phi))
        th = th + dt * gamma * (-phi * eps - sigma * (th - nominal.theta0))
        if theta_box is not None:
            th = np.clip(th, theta_box[0], theta_box[1])
    return TH, IPH


def lyapunov_observer(ip, base_rate, phi, w0, gamma, active, a_m=200.0, sigma=0.0, dt=2.5e-4):
    """Generic series-parallel adaptive observer (causal), in units of 1e5 A.

    Model:  dIp_s/dt = base_rate(t) + w^T phi(t)       (Ip_s = Ip / 1e5)
    Observer and Lyapunov adaptive law (see module docstring):
        dIp_hat/dt = -a_m (Ip_hat - Ip_s) + base_rate + w_hat^T phi
        dw_hat/dt  = -Gamma phi (Ip_hat - Ip_s) - sigma Gamma (w_hat - w0)
    Adaptation runs only where ``active`` (plasma established); elsewhere the
    estimate is held and the observer state is re-initialised to the measurement.
    Returns w_hat (n, p): w_hat[i] uses data up to sample i only.
    """
    n, p = phi.shape
    ip_s = np.nan_to_num(np.asarray(ip, float) / IP_S)
    base_rate = np.nan_to_num(base_rate)
    phi = np.nan_to_num(phi)
    gamma = np.asarray(gamma, float)
    w = np.array(w0, float)
    x = ip_s[0]
    W = np.empty((n, p))
    for i in range(n):
        W[i] = w
        if not active[i]:
            x = ip_s[i]
            continue
        eps = x - ip_s[i]
        x += dt * (-a_m * eps + base_rate[i] + w @ phi[i])
        w = w + dt * gamma * (-phi[i] * eps - sigma * (w - w0))
    return W
