# Baseline sweep over training-set size and output noise (10 Dec 2026)

Command: `python experiments/sweep.py` (Linux, Python 3.13, scikit-learn 1.9.1,
one BLAS thread per process). Seeds fixed: train 1, extrapolation 2, CV 42.
Exact inputs, standard tasks.

- **baseline** = `baselines/generic.py` (black box, 5 averaged MLPs on log features).
- **exact law** = the simulator's own `truth(X)`, i.e. the noise floor for that cell.
- **gap** = baseline CV minus exact-law CV, in percentage points.
- CV is 5-fold relative RMSE against the noisy measurements; extrapolation is
  against the exact truth on the held-out range.

The n = 300, noise = 3% rows are the default settings and match the published
baseline numbers (heat exchanger 5.92%, pipe flow 8.96%, vibration 21.55%).

## heat_exchanger

| n_train | noise % | baseline CV % | exact law CV % | gap (pp) | baseline extrap % | baseline physics |
|---|---|---|---|---|---|---|
| 100 | 1.00 | 10.04 | 1.09 | 8.95 | 22.23 | FAIL: second_law, inlet_shift_invariance, UA_monotonic |
| 100 | 3.00 | 10.60 | 3.30 | 7.30 | 23.81 | FAIL: second_law, inlet_shift_invariance, UA_monotonic |
| 100 | 10.00 | 16.52 | 11.22 | 5.30 | 27.00 | FAIL: second_law, inlet_shift_invariance, UA_monotonic |
| 300 | 1.00 | 4.23 | 1.02 | 3.21 | 11.63 | FAIL: second_law, inlet_shift_invariance |
| 300 | 3.00 | 5.92 | 3.05 | 2.87 | 10.72 | FAIL: second_law, inlet_shift_invariance, UA_monotonic |
| 300 | 10.00 | 16.51 | 10.19 | 6.32 | 19.39 | FAIL: second_law, inlet_shift_invariance, UA_monotonic |
| 1000 | 1.00 | 2.19 | 1.02 | 1.17 | 5.58 | FAIL: second_law |
| 1000 | 3.00 | 3.96 | 3.07 | 0.89 | 6.10 | FAIL: second_law |
| 1000 | 10.00 | 14.23 | 10.33 | 3.90 | 15.57 | FAIL: second_law, inlet_shift_invariance, UA_monotonic |

## pipe_flow

| n_train | noise % | baseline CV % | exact law CV % | gap (pp) | baseline extrap % | baseline physics |
|---|---|---|---|---|---|---|
| 100 | 1.00 | 18.12 | 1.09 | 17.03 | 18.22 | FAIL: length_scaling |
| 100 | 3.00 | 18.66 | 3.30 | 15.36 | 18.99 | FAIL: length_scaling |
| 100 | 10.00 | 24.85 | 11.22 | 13.63 | 22.32 | FAIL: length_scaling |
| 300 | 1.00 | 7.77 | 1.02 | 6.75 | 8.15 | pass |
| 300 | 3.00 | 8.96 | 3.05 | 5.91 | 8.61 | pass |
| 300 | 10.00 | 18.31 | 10.19 | 8.12 | 20.43 | FAIL: length_scaling |
| 1000 | 1.00 | 1.58 | 1.02 | 0.56 | 3.20 | pass |
| 1000 | 3.00 | 3.78 | 3.07 | 0.71 | 4.20 | pass |
| 1000 | 10.00 | 14.39 | 10.33 | 4.06 | 15.46 | FAIL: length_scaling |

## vibration

| n_train | noise % | baseline CV % | exact law CV % | gap (pp) | baseline extrap % | baseline physics |
|---|---|---|---|---|---|---|
| 100 | 1.00 | 46.46 | 1.09 | 45.37 | 21.65 | FAIL: damping_bound, force_linearity |
| 100 | 3.00 | 44.06 | 3.30 | 40.76 | 24.23 | FAIL: damping_bound, force_linearity |
| 100 | 10.00 | 40.25 | 11.22 | 29.03 | 32.46 | FAIL: damping_bound, force_linearity |
| 300 | 1.00 | 18.43 | 1.02 | 17.41 | 7.37 | FAIL: damping_bound, force_linearity |
| 300 | 3.00 | 21.55 | 3.05 | 18.50 | 7.85 | FAIL: damping_bound, force_linearity |
| 300 | 10.00 | 27.31 | 10.19 | 17.12 | 17.01 | FAIL: damping_bound, force_linearity |
| 1000 | 1.00 | 4.65 | 1.02 | 3.63 | 7.61 | pass |
| 1000 | 3.00 | 6.18 | 3.07 | 3.11 | 7.42 | pass |
| 1000 | 10.00 | 14.88 | 10.33 | 4.55 | 12.84 | FAIL: damping_bound, force_linearity |

## What the table shows

- **The floor tracks the noise.** The exact law scores about 1%, 3% and 10% CV at
  1%, 3% and 10% output noise on every task (1.09 / 3.30 / 11.22% at n = 100,
  where the sample itself is small).
- **The physics gap grows as n shrinks, at 1% and 3% noise.** For example at 3%
  noise: heat exchanger 0.9 -> 2.9 -> 7.3 pp, pipe flow 0.7 -> 5.9 -> 15.4 pp,
  vibration 3.1 -> 18.5 -> 40.8 pp for n = 1000 -> 300 -> 100.
- **At 10% noise the trend is not monotonic.** Heat exchanger: 3.9 pp (n = 1000),
  6.3 pp (n = 300), 5.3 pp (n = 100). The black box fits noise at every size, so
  the gap is not a clean function of n there.
- **More data does not fix the physics checks.** The heat-exchanger baseline still
  breaks the second law at n = 1000 on every noise level. Vibration passes both
  checks at n = 1000 with 1% and 3% noise, and fails both at 10%.
