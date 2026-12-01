# Run report: Forced damped vibration

- Baseline: CV relative RMSE 0.2174, physics check failed
- Best passing model: 0.0305
- Measurement noise floor: about 0.03
- Experiments: 10 (9 discarded, 1 kept)

Extrapolation error is measured on held-out inputs outside the training range and is never shown to the agent.

| id | status | CV rel. RMSE | extrap. rel. RMSE | hypothesis | reason |
|---|---|---|---|---|---|
| 000 | baseline_fail | 0.2174 | 0.074 | starting model | damping_bound: 0.03 > limit 0.01; force_linearity: 0.0544 > limit 0.05 |
| 001 | kept | 0.0305 | 0.0 | Using the exact forced‑damped vibration formula with a single learned global scale factor will enforce the physical limits and linearity, dramatically reducing error compared to the black‑box baseline. |  |
| 002 | discarded | 0.031 | 0.0 | Adding a simple dependence of the multiplicative correction on the dimensionless frequency ratio ω/ωₙ will capture systematic bias that varies with proximity to resonance, improving prediction accuracy while preserving linearity in F₀ and the damping bound. | no gain over 0.0305 |
| 003 | discarded | 0.0305 | 0.0 | Adding a low‑order polynomial correction in the dimensionless frequency ratio ω/ωₙ will capture systematic bias that varies with resonance while preserving exact linearity in F₀ and the damping bound, thus reducing the cross‑validated RMSE. | no gain over 0.0305 |
| 004 | discarded | 0.0305 | 0.0007 | ** Introducing a quadratic dependence of the multiplicative correction on the dimensionless frequency ratio \(r = \omega/ \omega_n\) and damping ratio \(\zeta = c/(2\sqrt{k m})\) will capture systematic bias that varies with resonance and damping while preserving exact linearity in \(F_0\) and the damping bound, thereby lowering the cross‑validated RMSE. | no gain over 0.0305 |
| 005 | discarded | 0.0325 | 0.0062 | Allow the global multiplicative correction to exceed 1 but enforce the damping‑bound per‑sample by clipping the final prediction, which should reduce error for cases where the ideal model under‑predicts the measured amplitude while still preserving linearity almost everywhere. | no gain over 0.0305 |
| 006 | discarded | 0.0305 | 0.0 | Introducing a smooth, bounded frequency‑dependent scaling factor (using a tanh function of the dimensionless frequency ratio r = ω/ωₙ) will capture systematic bias at high r while preserving exact linearity in F₀ and the damping bound, potentially lowering the cross‑validated RMSE. | no gain over 0.0305 |
| 007 | discarded | 0.0306 | 0.0022 | Introducing a small number of piece‑wise constant scale factors defined over bins of the dimensionless frequency ratio \(r = \omega/\omega_n\) will capture systematic bias that varies with proximity to resonance while preserving exact linearity in \(F_0\) and the damping bound, thereby lowering the cross‑validated RMSE. | no gain over 0.0305 |
| 008 | discarded | 0.1335 | 0.2795 | Adding a low‑order polynomial dependence of a multiplicative correction on the dimensionless frequency ratio \(r = \omega/\omega_n\) and damping ratio \(\zeta = c/(2\sqrt{k m})\) (while keeping the model linear in \(F_0\) and enforcing the damping bound) will capture systematic bias across the extended frequency range and lower the cross‑validated RMSE. | no gain over 0.0305 |
| 009 | discarded | 0.0324 | 0.0112 | Adding a low‑order linear regression for the multiplicative correction as a function of the dimensionless frequency ratio \(r=\omega/\omega_n\) and damping ratio \(\zeta=c/(2\sqrt{k m})\) will capture systematic bias that varies with both frequency and damping while preserving exact linearity in \(F_0\) and the damping bound, thereby reducing the cross‑validated RMSE. | no gain over 0.0305 |
| 010 | discarded | 0.0324 | 0.0148 | Adding a linear regression correction to the multiplicative scale factor as a function of the dimensionless frequency ratio \(r = \omega/\omega_n\) and damping ratio \(\zeta = c/(2\sqrt{k m})\) will capture systematic bias that varies with resonance and damping, reducing cross‑validated RMSE while preserving exact linearity in \(F_0\) and respecting the damping bound. | no gain over 0.0305 |
