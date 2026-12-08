# Adaptive Nonlinear Control of Tokamak Plasma Current Using Experimental Data

MEEE6610 final project, Columbia University.

A physics-informed, data-driven model of plasma-current dynamics in the MAST
tokamak, identified from the open [TokaMark](https://github.com/UKAEA-IBM-STFC-Fusion-FMs/tokamark)
/ FAIR-MAST data, and a Lyapunov-based adaptive controller built on it.

## Approach

Plasma current obeys the plasma circuit equation

    V_loop = R_p I_p + d(L_p I_p)/dt + sum_k M_pk dI_k/dt

Two reduced models are identified from experimental data:

* **Model A (loop-voltage model)** — the effective input is the loop voltage
  `u = V_loop = -dpsi_CC/dt` measured by the central-column flux loop:

      dIp/dt = (1/L_p) [ u - R_p Ip - Ldot_p Ip ]  =  g0 [ u + theta^T phi(z) ]

  `theta` collects the uncertain resistive/inductive parameters; NBI power,
  density and internal inductance `li` enter through the basis `phi(z)`.
  This model carries the adaptive controller and the online estimator.

* **Model B (transformer model)** — the effective input is the solenoid
  current rate `u = -dI_sol/dt`, with PF-coil coupling as measured inputs:

      L_p dIp/dt + R_p Ip = -M_ps dI_sol/dt - sum_k M_pk dI_k/dt

  Used to forecast the solenoid / coil currents for TokaMark Task 2-1.

Evaluation follows TokaMark Task 2-1 (5 ms input, 25 ms forecast, NRMSE with
the TokaMark normalisation and official shot splits).

## Deliverables

* `report/paper/main.pdf` — 6-page IEEE-style report (source `main.tex`, tables generated in `tables/`)
* `report/controller_derivation.md` — full Lyapunov derivation of the controller and observer
* `report/notes.md` — day-by-day findings log, including negative results

## Layout

    src/ipctrl/data/fairmast.py         HTTP zarr reader with local cache (only the arrays used are downloaded)
    src/ipctrl/data/preprocess.py       4 kHz alignment, loop voltage, derivatives, plasma window
    src/ipctrl/data/splits.py           TokaMark splits, signal availability, NRMSE normalisation constants
    src/ipctrl/eval/windows.py          TokaMark Task 2-1 windows (5 ms in, 25 ms out, 1 ms stride)
    src/ipctrl/eval/metrics.py          TokaMark NRMSE aggregation
    src/ipctrl/models/baselines.py      Mean (TokaMark constants), persistence, ridge ARX
    src/ipctrl/models/circuit.py        model B (coil circuits), A+B transformer model, model A variants
    src/ipctrl/models/equilibrium.py    ridge / gradient-boosted regressors for the 15 EFIT outputs
    src/ipctrl/models/adaptive_forecast.py  Lyapunov-observer versions of models A1 and A+B
    src/ipctrl/control/adaptive.py      CE adaptive controller, fixed-parameter, PID, Lyapunov observer
    src/ipctrl/control/plant.py         closed-loop plant built from a real shot (A2 + residual disturbance)
    src/ipctrl/plotstyle.py             shared figure style

    scripts/01_build_dataset.py         select shots, download, preprocess, quality filter
    scripts/02_dataset_overview.py      dataset figures (supplementary)
    scripts/03_fit_and_eval.py          current models, Task 2-1 current NRMSE (--split val|test)
    scripts/04_forecast_figures.py      forecast example figure
    scripts/05_fetch_equilibrium.py     download the EFIT outputs and magnetics for Task 2-1
    scripts/06_full_task.py             full Task 2-1 (currents + equilibrium), paired statistics
    scripts/07_online_estimation.py     Lyapunov observer on real data (open loop)
    scripts/08_closed_loop.py           gain sweep and closed-loop comparison under actuator budgets
    scripts/09_posthoc_campaign_shift.py  per-campaign / per-coil diagnosis of the temporal-split shift
    scripts/10_report_assets.py         test-set figures with bootstrap CIs, LaTeX tables
    scripts/11_report_sim_figures.py    report-style data, online-estimation and closed-loop figures

`figures/` holds the figures used in the paper; `figures/supplementary/` the rest.

## Reproduce

    pip install -r requirements.txt
    python scripts/01_build_dataset.py --train 300 --val 50 --test 100 --workers 12
    python scripts/05_fetch_equilibrium.py
    python scripts/03_fit_and_eval.py --split test
    python scripts/06_full_task.py --split test
    python scripts/07_online_estimation.py --split test
    python scripts/08_closed_loop.py
    python scripts/09_posthoc_campaign_shift.py
    make sim-figures      # needs the processed data
    make all              # tables + test figures + paper (from committed results only)

The paper build needs `pdflatex` with the IEEEtran class (TeX Live `texlive-publishers`).
Data is streamed from `https://s3.echo.stfc.ac.uk/mast/tokamark/v1/<shot>.zarr`
and cached in `data/cache/` (not committed). The shot selection used in the
report is committed in `data/selection.csv`.

## Results (100 held-out test shots per protocol)

Ip NRMSE on Task 2-1 windows (σ = TokaMark normalisation). "plasma" excludes the
end-of-shot current quench, whose ~10 % of windows carry 77–93 % of every model's squared error.

| model | random: plasma | random: all | temporal: plasma | temporal: all |
|---|---:|---:|---:|---:|
| Persistence | 0.143 | 0.283 | 0.125 | 0.258 |
| ARX (ridge) | 0.091 | 0.229 | **0.088** | **0.166** |
| **A+B transformer circuit (ours)** | **0.064** | **0.222** | 0.110 | 0.217 |
| A2, measured V_loop (not benchmark-compliant) | 0.065 | 0.236 | 0.058 | 0.218 |
| CNN+LSTM (published) | – | 0.143 | – | 0.235 |

* Solenoid current NRMSE (all windows): 0.028 / 0.025 vs 0.088 / 0.200 for the published CNN+LSTM.
* Full Task 2-1 (A+B + gradient-boosted equilibrium): 0.317 random, 0.500 temporal
  (published CNN 0.275 / 1.757, CNN+LSTM 0.220 / 0.560). ARX + the same equilibrium model scores the
  same, so the equilibrium regressor sets the task score.
* The temporal-split degradation of A+B is in the P4/P5 coil circuits (campaign shift); the plasma
  model A transfers across campaigns.
* The online Lyapunov observer improves 25 ms Ip forecasts on 61–72 % of shots (A1), but the plasma
  resistance is not identifiable from flat-top data (no persistent excitation).

Closed-loop tracking (RMS error in kA at the 0.5 V/ms actuator budget, 100 test references):

| Controller | nominal | R drift ×2 | R step ×1.8 |
|---|---:|---:|---:|
| Adaptive (Lyapunov) | 7.95 | 8.16 | 8.14 |
| Fixed-parameter | 8.56 | 10.02 | 9.69 |
| PID | 7.79 | 7.80 | 7.81 |

Adaptive beats fixed-parameter on 91–98 % of shots at every budget; a tuned PID matches or slightly
beats it. Full tables: `results/`.

## Data credit

TokaMark (Rousseau et al., 2026) and FAIR-MAST (Jackson et al., 2024), data
licensed CC BY-SA 4.0.
