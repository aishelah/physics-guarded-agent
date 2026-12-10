"""Sweep the black-box baseline over training-set size and output noise.

For each task and each (n_train, noise) cell, runs the fixed harness on
baselines/generic.py and, as a reference, on the exact law (an in-process
"oracle" that returns task.truth). Prints one Markdown table per task.

What it is for:
  - the oracle's CV error tracks the noise level (the noise floor), and
  - the gap between the black box and the exact law, i.e. what physics buys you,
    grows as n_train shrinks.

All seeds are the harness's fixed seeds (train 1, extrapolation 2, CV 42), so
every run of this script gives the same table on the same machine.

Usage:
    python experiments/sweep.py                                  # all tasks, default grid
    python experiments/sweep.py --tasks vibration --n 100 300 --noise 0.03
    python experiments/sweep.py --input-noise 0.02               # errors-in-variables
    python experiments/sweep.py --variant misspecified           # adds a 'textbook' column
"""
import argparse
import os
import sys
import time
import types
from pathlib import Path

# One BLAS thread per process. The MLPs are small, and with the default thread
# pool an n_train=1000 cell took ~150 s instead of ~12 s (threads fighting over
# tiny matrices). Must be set before numpy is imported. Results are unchanged:
# the n=300, noise=3% cell reproduces the published baseline numbers.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import harness  # noqa: E402
import tasks  # noqa: E402

BASELINE = ROOT / "baselines" / "generic.py"
N_GRID = (100, 300, 1000)
NOISE_GRID = (0.01, 0.03, 0.10)


def law_model(truth):
    """A candidate that ignores the data and returns truth(X)."""
    return types.SimpleNamespace(fit=lambda X, y: None, predict=lambda state, X: truth(X))


def physics_summary(result):
    failed = [name for name, c in result["constraints"].items() if not c["pass"]]
    return "pass" if not failed else "FAIL: " + ", ".join(failed)


def pct(x):
    return f"{100 * x:.2f}"


def sweep_task(task, n_grid, noise_grid, input_noise, oracle, textbook):
    header = ["n_train", "noise %", "baseline CV %"]
    if oracle:
        header += ["exact law CV %", "gap (pp)"]
    if textbook is not None:
        header += ["textbook CV %"]
    header += ["baseline extrap %", "baseline physics"]
    rows = []
    for n in n_grid:
        for noise in noise_grid:
            kw = dict(n_train=n, noise=noise, input_noise=input_noise)
            base = harness.evaluate(task, str(BASELINE), **kw)
            row = [str(n), pct(noise), pct(base["cv_rel_rmse"])]
            if oracle:
                ref = harness.evaluate(task, law_model(task.truth), **kw)
                row += [pct(ref["cv_rel_rmse"]), pct(base["cv_rel_rmse"] - ref["cv_rel_rmse"])]
            if textbook is not None:
                tb = harness.evaluate(task, law_model(textbook), **kw)
                row += [pct(tb["cv_rel_rmse"])]
            row += [pct(base["extrap_rel_rmse"]), physics_summary(base)]
            rows.append(row)
            print(f"  done {task.NAME} n={n} noise={noise} ({base['seconds']} s)", file=sys.stderr)
    return header, rows


def markdown(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", nargs="+", default=sorted(tasks.TASKS), choices=sorted(tasks.TASKS))
    ap.add_argument("--n", nargs="+", type=int, default=list(N_GRID), help="n_train values")
    ap.add_argument("--noise", nargs="+", type=float, default=list(NOISE_GRID),
                    help="output noise levels (relative)")
    ap.add_argument("--input-noise", type=float, default=None,
                    help="log-normal noise on recorded training inputs (default: exact inputs)")
    ap.add_argument("--variant", default=None, choices=sorted(tasks.VARIANTS))
    ap.add_argument("--no-oracle", action="store_true", help="skip the exact-law reference")
    args = ap.parse_args()

    t0 = time.time()
    print("# Baseline sweep over n_train and output noise\n")
    print(f"Seeds: train {harness.TRAIN_SEED}, extrapolation {harness.EXTRAP_SEED}, "
          f"CV {harness.CV_SEED}. Input noise: {args.input_noise or 'none'}. "
          f"Variant: {args.variant or 'standard'}.\n")
    print("CV is 5-fold relative RMSE against the noisy measurements. Extrapolation is "
          "against the exact truth. 'gap' = baseline CV minus exact-law CV, in "
          "percentage points: what knowing the physics is worth at that cell.\n")
    for name in args.tasks:
        task = tasks.get(name, variant=args.variant)
        textbook = tasks.get(name).truth if args.variant else None
        header, rows = sweep_task(task, args.n, args.noise, args.input_noise,
                                  not args.no_oracle, textbook)
        print(f"## {task.NAME}\n")
        print(markdown(header, rows))
        print()
    print(f"Total time {time.time() - t0:.0f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
