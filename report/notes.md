# Findings log (input for the IEEE report)

## Data (Day 1)
- Source: TokaMark v1 zarr stores (`s3.echo.stfc.ac.uk/mast/tokamark/v1/<shot>.zarr`), FAIR-MAST derived.
- 889 shots: 300/50/100 train/val/test per protocol (random, temporal), sampled from the
  official TokaMark splits among shots having all required signals. All passed quality checks.
- Common grid: 4 kHz (pf_active/summary time base). Loop voltage V = -dψ/dt of flux loop
  AMB_FL/CC03 (total flux in Wb, no 2π), Savitzky-Golay 2 ms; agrees with EFIT loop voltage.
- Sign convention: positive Ip is driven by a *falling* solenoid current (u_B = -dI_sol/dt).
- Plasma window: Ip > 100 kA until 5 ms before the current quench (dIp/dt < -20 MA/s).

## Benchmark protocol (Day 2)
- Task 2-1 (markovian): 5 ms input (magnetics, currents), actuators (4 coil voltages P1/P2/P4/P5
  + NBI) over input+output, 25 ms output, 1 ms stride. Windows require every output signal to
  have ≥1 valid sample → equilibrium availability restricts windows to the EFIT-converged plasma phase.
- NRMSE: per-window RMSE → per-shot RMS over windows → divide by TokaMark global σ → mean over shots.
- Check: our Mean baseline (TokaMark constants) gives Ip 0.90-0.94 (published 0.979, random) and
  0.72-0.80 (published 0.773, temporal) → protocol reproduced up to subset sampling.
- Loop voltage is a diagnostic: its future is NOT available in Task 2-1. Model A is therefore
  evaluated with measured V_loop over the horizon (controller setting, labelled non-compliant).

## Models
- Model B state-space (dx/dt = A x + B V + c, plasma row free): poor for Ip (worse than persistence).
- P3 coils have no measured supply voltage → undriven; holding them (persistence) fixes coil error.
- A+B transformer model: coil rows of B + dIp/dt = m^T dx_c/dt - r Ip + c + θ^T[P, P Ip].
  Equivalent to model A with the flux linkage ψ = Σ M_pj I_j + L_p Ip substituted.
- Model A fit (random train): L_p ≈ 0.58 µH, R_p ≈ 1.8 µΩ (A0), τ = L/R ≈ 0.32 s; NBI term lowers
  R_p (A1: 2.47 µΩ ohmic → ~1.7 µΩ at 1.4 MW). Solenoid coupling m_sol ≈ -20.
- Upper/lower coil coupling coefficients are collinear → individual values not interpretable.

## Key results (validation)
- Termination (current quench) windows: ~10% of windows, 77-93% of every model's squared Ip error.
  → report both "all windows" (official) and "plasma phase" scores.
- Ip plasma-phase NRMSE: persistence 0.150/0.139, ARX 0.090/0.119, A+B 0.064/0.079 (random/temporal).
- Solenoid NRMSE (all windows) 0.024/0.030 vs published CNN+LSTM 0.088/0.200.
- PF coils ≈ ARX in plasma phase; worse on all windows (termination couples into coils).
- Equilibrium (15 outputs): ridge 0.49/0.46 → gradient-boosted trees 0.38/0.43 (Mean ≈ 1.05).
- Full Task 2-1 (A+B + GBT eq.), all windows: 0.340 random (CNN 0.275, CNN+LSTM 0.220),
  0.384 temporal (CNN 1.757, CNN+LSTM 0.560). Better than both CNNs on the temporal split.

## Online adaptation on real data (Q9)
- Lyapunov series-parallel observer; gains chosen on random val (Γ=10, a_m=200).
- 25 ms Ip forecasts: adaptive beats fixed by ~3% (random, p<1e-3, 66-72% of shots);
  ~0-2% on temporal. At 100-200 ms horizons a frozen estimate is not better (params keep drifting).
- Resistance tracking with an ohmic (no-NBI) prior: no significant NBI vs ohmic difference
  (p≈0.4-0.8 for all gains) — within-shot parameters are not identifiable: Ip ≈ const in
  flat-top (Ip and offset regressors collinear, no persistent excitation). Matches theory: the
  Lyapunov law guarantees tracking-error convergence, not parameter convergence.
- With the A1 prior (has NBI term) the drop appears in 100% of shots — but that is the prior.
  Do not claim it as an online finding.

## Controller (Day 3-4)
- CE feedback linearisation + Lyapunov adaptation (σ-mod, projection, freeze on saturation).
- Plant for simulation: A2 (li-dependent inductance, NBI resistance) driven by measured li(t),
  P_NBI(t) of real shots, disturbance = A2 identification residual on that shot, references =
  programmed MAST Ip references. Controller knows only nominal A1. Scenarios: nominal, drift
  (R ×2 ramp), step (R ×1.8).
- Smoke test: adaptive ~2x lower RMS error than PID / fixed-parameter, but higher control
  activity → tune all controllers under an equal activity budget before comparing.

## Held-out TEST results (run once, Day 3)
Ip NRMSE (plasma phase / all windows), 100 test shots per protocol:
- random:   A+B 0.064 / 0.222, ARX 0.091 / 0.229, persistence 0.143 / 0.283, A1 (meas. V) 0.068
  A+B better than ARX on 94% of shots in plasma phase (p<1e-10), 69% on all windows (p=6e-4).
- temporal (train/val = M5-M7, test = M8-M9): A+B 0.110 / 0.217, ARX 0.088 / 0.166,
  persistence 0.125 / 0.258, **A1 (meas. V) 0.060**, A1 adaptive 0.057.
- Solenoid (all windows): 0.028 / 0.025 vs published CNN+LSTM 0.088 / 0.200.
- Full Task 2-1 (A+B currents + GBT equilibrium), all windows: random 0.317 (CNN 0.275,
  CNN+LSTM 0.220); temporal 0.500 (CNN 1.757, CNN+LSTM 0.560). Ridge eq. collapses on the temporal
  test (1.02, magnetics distribution shift); GBT 0.57.

## Campaign shift (post-hoc, designed after seeing the temporal test result)
- Temporal val shots come from the training campaigns, so validation could not reveal it.
- Per-coil errors on M8-M9: P4/P5 3-4x worse than ARX (0.45-0.63 vs 0.14-0.16 kA) → the shift is
  in the coil circuits (voltage → coil current; power-supply / connection / calibration change),
  not in the plasma. Model A (plasma L_p, R_p with measured V_loop) transfers: 0.060 on M8-M9.
- Adapting the coil-plasma coupling online (Γ_m=100 from val) does NOT fix it (0.115 vs 0.110):
  the hypothesis "coupling m shifted" is rejected; the coil rows would need adaptation (future work).

## Online adaptation, test
- A1 adaptive vs fixed, 25 ms: better in 61% (random, p=6e-4) and 72% (temporal, p=4e-8) of shots.
- A+B adaptive (r, c, θ only): no gain on test (random p=0.16; temporal worse, p=2e-5) — its error
  is dominated by the coil-circuit shift, which this observer does not adapt.
- Resistance with ohmic prior (Γ=100): lower with NBI in 60% of 82 test shots (p=0.018), but not on
  val (41% of 44, p=0.36) → weak/inconclusive evidence; report as such.

## Day 4: closed-loop control (scripts/08_closed_loop.py; derivation in report/controller_derivation.md)
- Plant: identified A2 model per test shot (real MAST I_ref, NBI, li), disturbance = A2 residual
  low-passed (5 ms). Scenarios: nominal; resistance drift ×1→2 (30-60% of shot); step ×1.8 at 40%.
- Tuning on 30 training shots (nominal) over gain grids; for each actuator budget (RMS dV/dt ≤ 0.25,
  0.5, 1.0 V/ms) pick the lowest-error config within budget. Test: 100 random-split test shots.
- RMS tracking error (kA), test, nominal / drift / step:
  - 0.25 V/ms: adaptive 14.8 / 15.5 / 15.5; fixed 17.3 / 23.9 / 22.4; PID 15.4 / 15.4 / 15.5
  - 0.5  V/ms: adaptive 7.95 / 8.16 / 8.14; fixed 8.56 / 10.0 / 9.69; PID 7.79 / 7.80 / 7.81
  - 1.0  V/ms: adaptive 5.28 / 5.32 / 5.32; fixed 5.44 / 5.77 / 5.69; PID 5.16 / 5.18 / 5.18
- Adaptive beats fixed-parameter on 91-98% of shots at every budget (largest under drift/step).
- Adaptive vs PID: tie at 0.25 V/ms; PID slightly better at 0.5 and 1.0 (0.13-0.36 kA; adaptive
  better on only 16-25% of shots). Pareto fronts nearly coincide. σ-modification leaves a ~2 kA
  bias under drift; PID's integral removes it.
- Practical stability: adaptive diverges when Γ ≫ k (e.g. Γ=500 needs k > 200), independent of σ:
  sampled-data + saturation effect outside the continuous-time proof.

## Day 5: report assets (scripts/10_report_assets.py) and first full draft (report/paper/main.tex)
- Test-set figures with 95% bootstrap CIs over shots: fig_ip_test, fig_task21_signals, fig_campaign.
- LaTeX tables generated from results CSVs: report/paper/tables/*.tex. All quoted numbers with CI:
  results/report_numbers.csv.
- TaskNRMSE with CI: A+B+GBT 0.317 [0.277, 0.365] random, 0.500 [0.458, 0.551] temporal.
  ARX+GBT is equal (0.318/0.492): the equilibrium regressor sets the task score, not the current model.
- Our Mean baseline TaskNRMSE 0.99/1.09 vs published 0.82/0.90 (Ip matches; gap is in eq. signals)
  → state as caveat when comparing to published numbers.
- Draft compiles to 5 pages (IEEEtran conference). Day 6: restyle older figures (pareto, closed-loop
  example, online estimation) to the report style, use the 6th page, proofread every number.

## Day 6: figure restyle and draft completion
- Shared style module src/ipctrl/plotstyle.py (IEEE widths, fixed colours: PID orange, fixed grey,
  adaptive blue; ARX orange, A+B blue, persistence grey).
- scripts/11_report_sim_figures.py regenerates fig_data_example, fig_online_resistance, fig_pareto,
  fig_closed_loop_example in report style (re-uses scripts 07/08 code and the chosen gains).
- Paper is 6 pages with 9 figures and 4 tables; numbers proofread against results/*.csv.

## Day 7: cleanup
- Unused figures moved to figures/supplementary/ (scripts 02/04/07/08 now write there); figures/ holds
  exactly the 8 paper figures. Makefile: `make all` rebuilds tables, test figures and the PDF from
  committed results; `make sim-figures` needs the processed data.
- README rewritten with test-set results, full layout and reproduction steps; scikit-learn added
  to requirements. Clean rebuild verified: identical figures/tables, 6-page PDF, no undefined refs.

## Paper restructure (to the course specification)
- Sections: Abstract, Introduction (problem + state of the art), Problem Formulation, Experiment
  (setup + data), Results, Conclusion (+ future directions). Title, author, index terms, model
  equations (İp = f0 + g0[u + θᵀφ] + d; u = R(x)i + d/dt[L(x)i]), MHD/Grad-Shafranov background,
  data-source text and references [1]-[6] taken from the project proposal.
- Changes of direction stated in the paper: future V_loop not available in Task 2-1 → model A is a
  non-compliant reference, A+B carries the benchmark; equilibrium outputs by data-driven regression;
  closed loop on identified per-shot plants (no access to a real tokamak).
- Forecast-example figure dropped to keep 6 pages (still in figures/).
