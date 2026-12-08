# Lyapunov-based adaptive plasma-current controller: derivation

Implementation: `src/ipctrl/control/adaptive.py`. Experiments: `scripts/07_online_estimation.py`
(observer on real data), `scripts/08_closed_loop.py` (closed loop).

## 1. Model

Plasma circuit (model A), with the loop voltage as the (virtual) control input u = V_loop:

    L_p dIp/dt = u - R_p(z) Ip - Ldot_p(z) Ip            (1)

Dividing by the nominal inductance and collecting all state-dependent resistive /
inductive terms into a linear-in-parameters form gives the proposal's model

    dIp/dt = g0 [ u + θᵀ φ(z) ] + d(t),                    (2)
    φ(z)   = [ Ip/10⁵,  P_NBI Ip/10¹¹,  1,  P_NBI/10⁶ ]ᵀ,

with g0 = 1/L̂_p > 0 known (identified offline: g0 = 1.76·10⁶ A V⁻¹ s⁻¹, L̂_p ≈ 0.57 µH),
θ ∈ R⁴ unknown (nominal θ0 from the offline fit of model A1), and d(t) the unmodelled part
(inductance mismatch, MHD, noise).

Assumptions
- A1: g0 > 0 known (sign of the control effectiveness is physical: a positive loop voltage drives current).
- A2: θ constant or slowly varying; |d(t)| ≤ d̄.
- A3: the reference I_ref(t) and its derivative are bounded (programmed MAST waveforms, smoothed over 10 ms).
- A4: φ is bounded whenever Ip is bounded (true: P_NBI is bounded).

## 2. Control law

Tracking error e = Ip − I_ref. Certainty-equivalence feedback linearisation:

    u = (1/g0) ( dI_ref/dt − k e ) − θ̂ᵀ φ,      k > 0.         (3)

Substituting (3) into (2), with θ̃ = θ − θ̂:

    de/dt = −k e + g0 θ̃ᵀ φ + d.                                  (4)

## 3. Adaptive law and stability

Lyapunov candidate (positive definite in (e, θ̃), Γ = Γᵀ > 0):

    V(e, θ̃) = ½ e² + (g0/2) θ̃ᵀ Γ⁻¹ θ̃.                            (5)

Along (4), with θ constant (dθ̃/dt = −dθ̂/dt):

    dV/dt = −k e² + e d + g0 θ̃ᵀ ( φ e − Γ⁻¹ dθ̂/dt ).               (6)

**Adaptive law.**

    dθ̂/dt = Γ ( φ e − σ (θ̂ − θ0) ),   followed by projection onto Θ = [θ_min, θ_max].   (7)

**Theorem 1 (ideal case: d ≡ 0, σ = 0, no projection active).**
dV/dt = −k e² ≤ 0, so V is non-increasing and e, θ̂ are bounded. Then e ∈ L2, and by (4)
de/dt is bounded (bounded e, θ̃, φ, I_ref). By Barbalat's lemma, e(t) → 0.
θ̂ is guaranteed bounded but not to converge to θ unless φ is persistently exciting.

**Theorem 2 (disturbance, σ-modification).** With |d| ≤ d̄ and σ > 0,

    dV/dt ≤ −k e² + |e| d̄ − g0 σ θ̃ᵀ(θ̂ − θ0)
          ≤ −(k/2) e² − (g0σ/2) |θ̃|² + d̄²/(2k) + (g0σ/2) |θ − θ0|²,

using θ̃ᵀ(θ̂ − θ0) = θ̃ᵀ(θ − θ0) − |θ̃|² and Young's inequality. Hence dV/dt < 0 outside a
compact set, and all signals are uniformly ultimately bounded, with

    limsup |e| ≲ d̄/k + sqrt(g0 σ / k) |θ − θ0|.

The second term is the price of σ-modification: a small steady bias when θ differs from the
prior θ0. This bias is the residual offset seen in the closed-loop drift scenario.

**Projection.** Standard parameter projection onto the convex box Θ ∋ θ satisfies
θ̃ᵀ Γ⁻¹ (proj(·) − ·) ≤ 0, so it never increases V. The bounds of Theorems 1 and 2 still hold,
and θ̂ stays physically plausible.

**Saturation.** The loop voltage is limited to |u| ≤ 10 V. Adaptation is frozen while
saturated (a simple anti-windup), and the proofs hold on intervals where u is not saturated.

## 4. Online estimator on measured data (open loop, Q9)

Series-parallel observer for (2) driven by the *measured* Ip and loop voltage:

    dÎp/dt = −a_m (Îp − Ip) + g0 [ V_loop + θ̂ᵀ φ ],    ε = Îp − Ip,
    dε/dt  = −a_m ε − g0 θ̃ᵀ φ.

With V = ½ ε² + (g0/2) θ̃ᵀ Γ⁻¹ θ̃ and dθ̂/dt = −Γ φ ε:  dV/dt = −a_m ε² ≤ 0, so
ε → 0 and θ̂ stays bounded (same Barbalat argument). The implementation
(`lyapunov_observer`) works in the generic form dIp/dt = known(t) + wᵀφ(t). It is used both for
model A (known part g0 V_loop) and for the benchmark-compliant A+B model (known part = coil
coupling mᵀ dx_c/dt from a causal 1 ms backward difference).

## 5. Practical observations (from the experiments)

- **Time-scale separation.** In the gain sweep (30 training shots), the adaptive loop fails
  (RMS error > 50 kA) whenever Γ exceeds k by about one or more decades (e.g. Γ = 500 with
  k ≤ 200, Γ = 2000 with k ≤ 400). The continuous-time proof does not capture 4 kHz sampling or
  actuator saturation. Rule of thumb: Γ ≲ k.
- **No parameter convergence.** On real shots, Ip is nearly constant in flat-top, so φ is not
  persistently exciting (the Ip and offset regressors are almost collinear). Consistent with
  Theorem 1, θ̂ does not converge to a unique R_p. The adaptation compensates the error; it is
  not a resistance diagnostic.
- **σ-modification bias.** Under a resistance drift, adaptation halves the fixed-parameter
  offset. The remaining bias (Theorem 2) means a tuned PI, with pure integral action, tracks a
  slowly drifting scalar plant equally well or slightly better at equal actuator activity.
