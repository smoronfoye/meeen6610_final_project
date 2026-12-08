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

## Layout

    src/ipctrl/data/fairmast.py     HTTP zarr reader with local cache (only the arrays used are downloaded)
    src/ipctrl/data/preprocess.py   alignment to a 4 kHz grid, loop voltage, derivatives, plasma window
    src/ipctrl/data/splits.py       TokaMark splits, signal availability, NRMSE normalisation constants
    scripts/01_build_dataset.py     select shots, download, preprocess, quality filter
    scripts/02_dataset_overview.py  figures describing the dataset
    src/ipctrl/eval/windows.py      TokaMark Task 2-1 windows (5 ms in, 25 ms out, 1 ms stride)
    src/ipctrl/eval/metrics.py      TokaMark NRMSE aggregation
    src/ipctrl/models/baselines.py  Mean (TokaMark constants), persistence, ridge ARX
    src/ipctrl/models/circuit.py    model B (coupled circuit), A+B transformer model, model A variants
    scripts/03_fit_and_eval.py      fit all models, Task 2-1 current NRMSE (val or test)
    scripts/04_forecast_figures.py  forecast / error-breakdown figures

## Reproduce

    pip install -r requirements.txt
    python scripts/01_build_dataset.py --train 300 --val 50 --test 100 --workers 12
    python scripts/02_dataset_overview.py
    python scripts/03_fit_and_eval.py --split val
    python scripts/04_forecast_figures.py

Data is streamed from `https://s3.echo.stfc.ac.uk/mast/tokamark/v1/<shot>.zarr`
and cached in `data/cache/` (not committed). The shot selection used in the
report is committed in `data/selection.csv`.

## Results so far (validation shots; test set held out)

Ip NRMSE on Task 2-1 windows (σ = TokaMark normalisation). "plasma" excludes
windows overlapping the end-of-shot current quench, which carries ~80-93% of
every model's squared Ip error.

| model                          | random: all | random: plasma | temporal: all | temporal: plasma |
|--------------------------------|------------:|---------------:|--------------:|-----------------:|
| Mean (TokaMark constants)      | 0.939 | 0.929 | 0.802 | 0.772 |
| Persistence                    | 0.284 | 0.150 | 0.305 | 0.139 |
| ARX (ridge)                    | 0.229 | 0.090 | 0.226 | 0.119 |
| **A+B transformer circuit**    | **0.222** | **0.064** | 0.258 | **0.079** |
| A (measured V_loop, not benchmark-compliant) | 0.234 | 0.064 | 0.265 | 0.069 |

Solenoid-current NRMSE of the circuit model: 0.024 / 0.030 (all windows), against 0.088 /
0.200 for the published CNN+LSTM. Full tables: `results/nrmse_<protocol>_val.csv`.

### Day 4: closed-loop tracking (100 test shots, RMS error in kA at 0.5 V/ms actuator budget)

| Controller | nominal | R drift ×2 | R step ×1.8 |
|---|---|---|---|
| Adaptive (Lyapunov) | 7.95 | 8.16 | 8.14 |
| Fixed-parameter | 8.56 | 10.02 | 9.69 |
| PID | 7.79 | 7.80 | 7.81 |

Adaptive beats fixed-parameter on 91–98 % of shots at every budget; a tuned PID matches it.
See `figures/fig_pareto.png` and `report/controller_derivation.md`.

## Data credit

TokaMark (Rousseau et al., 2026) and FAIR-MAST (Jackson et al., 2024), data
licensed CC BY-SA 4.0.
