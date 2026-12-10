# Physics-Guarded Experiment Agent

An LLM agent that runs modelling experiments on mechanical-engineering systems.
Every model it proposes has to pass physics checks (conservation laws, bounds,
scaling laws, monotonicity) before its accuracy is allowed to count.

**Status: work in progress.** The benchmarks, harness, guardrails and loop are
built and tested offline. A first live LLM run is done on each of the three
tasks (`heat_exchanger`, `vibration`, `pipe_flow`).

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

### Sweeps and benchmark variants

Every option below is off by default, so the numbers above reproduce unchanged.

```bash
python experiments/sweep.py                          # baseline over n_train x output noise
python harness.py --task vibration --n-train 100 --noise 0.10
python harness.py --task vibration --input-noise 0.02   # noisy recorded inputs
python harness.py --task pipe_flow --variant misspecified
```

- `--input-noise`: errors-in-variables. y is computed from the true inputs, then
  the recorded inputs get log-normal noise (own random stream, so y is unchanged).
- `--variant misspecified`: a separate benchmark where the truth is the textbook
  law plus a small physical correction the brief does not mention (fouling
  resistance, hysteretic damping, pipe ageing roughness). The textbook law scores
  4.2-4.6% CV instead of the 3.05% floor, so recall alone no longer reaches it.

Sweep results: [`results/2026-12-10_baseline_sweep.md`](results/2026-12-10_baseline_sweep.md).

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

#### Pipe flow, 10 iterations

| id | status | CV rel. RMSE | Extrap. rel. RMSE | Proposal |
|---|---|---|---|---|
| 000 | baseline_pass | 9.1% | 8.33% | starting black-box model (passes all checks) |
| 001-002 | discarded | 13.19-13.2% | 16.16-16.19% | Darcy-Weisbach with Colebrook friction factor, plus a learned correction in Re and relative roughness |
| 003 | proposal_failed | | | reply had no HYPOTHESIS line |
| 004-006 | discarded | 11.8-14.04% | 12.6-17.12% | Darcy-Weisbach with Haaland friction factor, plus a log-linear correction |
| 007 | discarded | 41.99% | 45.32% | Darcy-Weisbach plus a log-linear ridge correction |
| 008 | kept | 3.32% | 1.48% | Darcy-Weisbach plus a positive log-linear correction in Re and relative roughness |
| 009 | discarded | 3.32% | 1.49% | add quadratic and interaction terms to the correction |
| 010 | discarded | 3.37% | 1.69% | replace Haaland with the exact Colebrook equation |

#### What the runs show

- In the heat exchanger and vibration runs the first proposal replaced the black
  box with the textbook relation (epsilon-NTU; the steady-state SDOF amplitude),
  reaching the 3% noise floor, passing all physics checks and extrapolating with
  ~0% error.
- Because the simulators use those same relations, this shows the agent **recalls
  textbook physics**; it is not evidence of discovering structure from data.
  Making the benchmarks test discovery rather than recall is an open design question.
- Pipe flow broke that pattern. Proposals 001-007 all named the right law
  (Darcy-Weisbach with Colebrook or Haaland) yet scored 11.8-42%, worse than the
  9.1% black box. Model 008 reached 3.32% CV and 1.48% extrapolation error: close
  to the truth, but not exact.
- Control models scored with the same harness, seeds and splits explain why. A
  model returning the exact simulator law scores 3.05% CV on all three tasks, so
  3.05% is the real floor. A textbook model with a sharp laminar/turbulent switch
  at Re 2300 scores about 12%. The simulator blends the friction factor linearly
  between Re 2300 and 4000 (10% of the training points), and that blend is not a
  textbook relation. The agent struggled exactly where the truth is not in a
  textbook.
- No agent proposal in any run was rejected by a physics check. So far the
  guardrail has only caught the black-box baselines; the ablation below is what
  will test it on the agent.
- The pipe flow baseline passes the length-scaling check (3.7% deviation against
  a 5% limit) without actually obeying Δp ∝ L, and extrapolates to longer pipes
  with 8.3% error. A loose tolerance can let such a model through.
- After reaching the noise floor the agent kept proposing "bias corrections"
  that chase noise. The 2% acceptance rule discarded every one, so the kept model
  never got worse. The agent also repeated the same correction idea several times
  and has no notion of stopping at the noise floor.
- In the heat exchanger run two iterations hit the provider's rate limit and were
  lost; `proposers.py` now retries HTTP 429 with backoff, and in the vibration and
  pipe flow runs every rate limit recovered on the first or second retry.
- Baseline numbers differ slightly from the table above (heat exchanger second law
  6.0% vs 5.7%; vibration extrapolation 7.4% vs 7.9%; pipe flow CV 9.1% vs 9.0% and
  extrapolation 8.33% vs 8.6%) because library versions are not pinned.

On Windows PowerShell, set variables with `$env:LLM_API_KEY = "..."` and also set
`$env:PYTHONUTF8 = "1"`.

## Next

- [x] First LLM run on `pipe_flow`
- [ ] Redesign the benchmarks so they test discovery, not recall of textbook laws
- [ ] Loop fixes: stop on HTTP 401/403, stop near the noise floor, strip `**` from
      parsed hypotheses, write files as UTF-8, pin library versions
- [ ] Ablation: the same agent with the physics check off, compared on extrapolation
- [ ] Track whether kept models extrapolate better or worse than the baseline
- [ ] More systems: fin heat transfer, beam deflection, fatigue life (S-N curve)
- [ ] Agent-written summary of what it learned about each system

## Credits

Loop design adapted from [karpathy/autoresearch](https://github.com/karpathy/autoresearch)
(one editable file, fixed evaluation, keep-or-revert), moved from GPU
language-model training to CPU engineering benchmarks, with the physics
guardrail layer added.
