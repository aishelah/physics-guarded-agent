# Physics-Guarded Experiment Agent

An LLM agent that runs modelling experiments on mechanical-engineering systems.
Every model it proposes has to pass physics checks (conservation laws, bounds,
scaling laws, monotonicity) before its accuracy is allowed to count.

**Status: work in progress.** The benchmarks, harness, guardrails and loop are
built and tested offline. First live LLM runs are done on `heat_exchanger` and
`vibration`; `pipe_flow` has not been run with the LLM yet.

## The question

Autonomous experiment loops optimise one number. On scientific problems that is
risky: a model can lower its error while breaking the physics, and still look
like progress. This project asks:

1. Can an LLM agent find models that are both accurate and physically
   consistent, when inconsistent ones are rejected outright?
2. Does physical consistency on the training range carry over to conditions the
   model has never seen?

## Benchmarks

Three simulated systems with known ground truth. Each has 300 training points
with 3% multiplicative measurement noise, and a held-out extrapolation set
outside the training range that the agent never sees.

| Task | Area | Ground truth | Physics checks | Extrapolation |
|---|---|---|---|---|
| `heat_exchanger` | Thermal | Counterflow ε-NTU, water both sides | Second law (Q ≤ Q_max); invariance to shifting both inlet temperatures; Q rises with UA | UA beyond training range |
| `pipe_flow` | Fluids | Darcy-Weisbach, laminar / transitional / Colebrook turbulent | Δp ≥ 0; Δp ∝ L; Δp rises with velocity | Longer pipes |
| `vibration` | Dynamics | Forced damped SDOF steady-state amplitude | 0 ≤ X ≤ F0/(cω); X ∝ F0 (linearity) | Forcing at 3-5× natural frequency |

The simulators were checked against textbook values: ε = 0.775 at NTU 2, Cr 0.5;
Colebrook f = 0.0185 at Re 10⁵, ε/D 10⁻⁴; amplitude ratio 5 at resonance with ζ = 0.1.

## How it works

```
propose  ->  static check  ->  run (subprocess, time limit)  ->  physics check  ->  keep / revert  ->  log
```

| File | Role | Who edits it |
|---|---|---|
| `runs/<task>/best.py` | The current model; starts as `baselines/generic.py` | The agent |
| `program.md` | Brief template, filled in per task | Human |
| `tasks/` | Simulators, inputs, physics checks | Human |
| `harness.py` | Fixed 5-fold CV scoring, physics measurements, held-out extrapolation | Nobody |
| `guardrails.py` | Static code check and pass/fail on the physics measurements | Human |
| `proposers.py` | LLM proposer, plus a scripted one for testing the loop | Human |
| `agent.py` | The loop, logging and report | Human |

A model is kept only if it passes every physics check and improves the CV error
by at least 2%. If the current model fails the checks, the first passing model
replaces it. The static check stops a model reading data files or importing the
ground-truth simulators; it is a filter, not a security sandbox.

## Results so far

Black-box baseline (`baselines/generic.py`: log features, averaged small MLPs),
scored by `harness.py` (scikit-learn 1.9.1, Linux):

| Task | CV rel. RMSE | Physics checks | Extrap. rel. RMSE |
|---|---|---|---|
| heat_exchanger | 5.9% | **Fails all three** (second law 5.7% of predictions, shift 4.7%, UA monotonic 6.7%) | 10.7% |
| pipe_flow | 9.0% | Passes | 8.6% |
| vibration | 21.6% | **Fails both** (damping bound 2.0%, linearity 5.8%) | 7.9% |

A model with good accuracy can still break basic physics: the heat-exchanger
baseline predicts more heat transfer than the second law allows on 5.7% of
validation points.

Loop test with hand-written edits (`--proposer scripted`): importing the
simulator was rejected by the static check, negative predictions by the bounds
check, a crash was logged and skipped, and a valid edit was scored and
discarded for no gain. These test the machinery; they are not agent results.

## Run it

```bash
pip install -r requirements.txt
python harness.py --task heat_exchanger                          # score the baseline
python agent.py --task pipe_flow --iters 4 --proposer scripted   # offline loop test

export LLM_API_KEY=...        # any OpenAI-compatible endpoint
export LLM_BASE_URL=...       # optional
export LLM_MODEL=...          # optional
python agent.py --task heat_exchanger --iters 30
```

### LLM runs

Model `openai/gpt-oss-120b` via Groq's free tier (OpenAI-compatible endpoint),
temperature 0.7. Windows, Python 3.14. Full reports are in `results/`.

#### Heat exchanger, 5 iterations

| id | status | CV rel. RMSE | Extrap. rel. RMSE | Proposal |
|---|---|---|---|---|
| 000 | baseline_fail | 5.92% | 10.51% | starting black-box model |
| 001 | kept | 3.05% | 0.0% | replace the MLP with the epsilon-NTU counterflow relation |
| 002 | discarded | 3.05% | 0.0% | add a UA-only correction factor |
| 003 | discarded | 3.07% | 0.27% | add a linear correction term in UA |
| 004-005 | proposal_failed | | | HTTP 429 (free-tier rate limit) |

#### Vibration, 10 iterations

| id | status | CV rel. RMSE | Extrap. rel. RMSE | Proposal |
|---|---|---|---|---|
| 000 | baseline_fail | 21.74% | 7.4% | starting black-box model (fails damping bound and linearity) |
| 001 | kept | 3.05% | 0.0% | exact forced damped amplitude formula with one learned scale factor |
| 002-007 | discarded | 3.05-3.25% | 0.0-0.62% | correction factors in the frequency ratio r = ω/ωn (polynomial, tanh, bins, clipping) |
| 008 | discarded | 13.35% | 27.95% | polynomial correction in r and damping ratio ζ |
| 009-010 | discarded | 3.24% | 1.12-1.48% | linear regression correction in r and ζ |

#### What the runs show

- In both runs the first proposal replaced the black box with the textbook
  relation (epsilon-NTU; the steady-state SDOF amplitude), reaching the 3% noise
  floor, passing all physics checks and extrapolating with ~0% error.
- Because the simulators use those same relations, this shows the agent **recalls
  textbook physics**; it is not evidence of discovering structure from data.
  Making the benchmarks test discovery rather than recall is an open design question.
- After reaching the noise floor the agent kept proposing "bias corrections"
  that chase noise. The 2% acceptance rule discarded every one, so the kept model
  never got worse. The agent also repeated the same correction idea several times
  and has no notion of stopping at the noise floor.
- In the heat exchanger run two iterations hit the provider's rate limit and were
  lost; `proposers.py` now retries HTTP 429 with backoff.
- Baseline numbers differ slightly from the table above (heat exchanger second law
  6.0% vs 5.7%; vibration extrapolation 7.4% vs 7.9%) because library versions are
  not pinned.

On Windows PowerShell, set variables with `$env:LLM_API_KEY = "..."` and also set
`$env:PYTHONUTF8 = "1"`.

## Next

- [ ] First LLM run on `pipe_flow`
- [ ] Ablation: the same agent with the physics check off, compared on extrapolation
- [ ] Track whether kept models extrapolate better or worse than the baseline
- [ ] More systems: fin heat transfer, beam deflection, fatigue life (S-N curve)
- [ ] Agent-written summary of what it learned about each system

## Credits

Loop design adapted from [karpathy/autoresearch](https://github.com/karpathy/autoresearch)
(one editable file, fixed evaluation, keep-or-revert), moved from GPU
language-model training to CPU engineering benchmarks, with the physics
guardrail layer added.
