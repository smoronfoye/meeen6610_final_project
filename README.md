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

## Reproduce

    pip install -r requirements.txt
    python scripts/01_build_dataset.py --train 300 --val 50 --test 100 --workers 12
    python scripts/02_dataset_overview.py

Data is streamed from `https://s3.echo.stfc.ac.uk/mast/tokamark/v1/<shot>.zarr`
and cached in `data/cache/` (not committed). The shot selection used in the
report is committed in `data/selection.csv`.

## Data credit

TokaMark (Rousseau et al., 2026) and FAIR-MAST (Jackson et al., 2024), data
licensed CC BY-SA 4.0.
