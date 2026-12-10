"""Fixed evaluation harness. The agent may NOT edit this file.

For one task and one candidate model it measures:
  - cv_rel_rmse   5-fold cross-validated relative RMSE against noisy measurements
                  (the score the agent is judged on)
  - constraints   each physics check from the task, on the validation inputs
  - extrap_rel_rmse  error against the exact ground truth on inputs outside the
                  training range. Held out from the agent: reported, never used
                  to keep or reject a proposal.

Usage:
    python harness.py --task pipe_flow                       # scores baselines/generic.py
    python harness.py --task pipe_flow runs/pipe_flow/best.py
Prints one JSON object on the last line of stdout.
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

import tasks
from tasks.common import make_dataset

ROOT = Path(__file__).resolve().parent
TRAIN_SEED, EXTRAP_SEED, CV_SEED = 1, 2, 42
N_SPLITS, N_EXTRAP = 5, 200
EPS = 1e-12


def load_candidate(path):
    """Load a candidate model file. An object that already has fit/predict
    (e.g. an in-process reference model in experiments/sweep.py) is used as is."""
    if hasattr(path, "fit") and hasattr(path, "predict"):
        return path
    spec = importlib.util.spec_from_file_location("candidate_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _predict(cand, state, X):
    pred = np.asarray(cand.predict(state, X.copy()), dtype=float).ravel()
    if pred.shape != (len(X),):
        raise ValueError(f"predict() returned shape {pred.shape}, expected ({len(X)},)")
    if not np.all(np.isfinite(pred)):
        raise ValueError("predict() returned NaN or infinite values")
    return pred


def rel_rmse(y, pred):
    return float(np.sqrt(np.mean(((pred - y) / y) ** 2)))


def _value(spec, X):
    return spec(X) if callable(spec) else np.full(len(X), float(spec))


def measure(c, cand, state, X, pred):
    """Return one number per constraint; compared with c['limit'] (pass if <=)."""
    kind = c["type"]
    if kind == "bounds":
        bad = np.zeros(len(pred), dtype=bool)
        if c.get("lower") is not None:
            lo = _value(c["lower"], X)
            bad |= pred < lo - c["tol"] * np.abs(lo)
        if c.get("upper") is not None:
            bad |= pred > _value(c["upper"], X) * (1.0 + c["tol"])
        return float(bad.mean())

    Xp = X.copy()
    if kind == "scaling":
        Xp[c["var"]] = Xp[c["var"]] * c["factor"]
        expected = pred * c["factor"] ** c["exponent"]
        got = _predict(cand, state, Xp)
        return float(np.mean(np.abs(got - expected) / np.maximum(np.abs(expected), EPS)))
    if kind == "shift":
        for v in c["vars"]:
            Xp[v] = Xp[v] + c["delta"]
        got = _predict(cand, state, Xp)
        return float(np.mean(np.abs(got - pred) / np.maximum(np.abs(pred), EPS)))
    if kind == "monotonic":
        Xp[c["var"]] = Xp[c["var"]] * c["factor"]
        got = _predict(cand, state, Xp)
        wrong = (got - pred) * c["direction"] < -c["tol"] * np.abs(pred)
        return float(wrong.mean())
    raise ValueError(f"unknown constraint type {kind}")


def evaluate(task, path, n_train=None, noise=None, input_noise=None, extrap_input_noise=False):
    """Score one candidate. The optional overrides default to the task's own
    settings, so evaluate(task, path) is unchanged; experiments/sweep.py varies them.

    n_train, noise   training-set size and output noise (default task.N_TRAIN, task.NOISE)
    input_noise      noise on the recorded training inputs (default None = exact)
    extrap_input_noise  also corrupt the extrapolation inputs (default False, so the
                     extrapolation set stays the same across a sweep)
    """
    cand = load_candidate(path)
    n_train = task.N_TRAIN if n_train is None else n_train
    noise = task.NOISE if noise is None else noise
    X, y, _ = make_dataset(task, n_train, TRAIN_SEED, noise=noise, input_noise=input_noise)
    t0 = time.time()
    scores = []
    per_constraint = {c["name"]: [] for c in task.CONSTRAINTS}

    for tr, val in KFold(N_SPLITS, shuffle=True, random_state=CV_SEED).split(X):
        state = cand.fit(X.iloc[tr].reset_index(drop=True).copy(), y[tr].copy())
        X_val = X.iloc[val].reset_index(drop=True)
        pred = _predict(cand, state, X_val)
        scores.append(rel_rmse(y[val], pred))
        for c in task.CONSTRAINTS:
            per_constraint[c["name"]].append(measure(c, cand, state, X_val, pred))

    # Held-out extrapolation check: fit on all training data, compare with exact truth
    state = cand.fit(X.copy(), y.copy())
    # Scored against y_true, so `noise` only changes the unused noisy y here.
    X_ex, _, y_ex_true = make_dataset(task, N_EXTRAP, EXTRAP_SEED, extrapolate=True, noise=noise,
                                      input_noise=input_noise if extrap_input_noise else None)
    extrap = rel_rmse(y_ex_true, _predict(cand, state, X_ex))

    constraints = {}
    for c in task.CONSTRAINTS:
        v = float(np.mean(per_constraint[c["name"]]))
        constraints[c["name"]] = {"value": round(v, 4), "limit": c["limit"], "pass": v <= c["limit"]}

    return {
        "task": task.NAME,
        "cv_rel_rmse": round(float(np.mean(scores)), 4),
        "cv_rel_rmse_std": round(float(np.std(scores)), 4),
        "noise_floor": noise,
        "constraints": constraints,
        "extrap_rel_rmse": round(extrap, 4),
        "seconds": round(time.time() - t0, 1),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(tasks.TASKS))
    ap.add_argument("candidate", nargs="?", default=str(ROOT / "baselines" / "generic.py"))
    ap.add_argument("--n-train", type=int, default=None, help="override task.N_TRAIN")
    ap.add_argument("--noise", type=float, default=None, help="override task.NOISE (output noise)")
    ap.add_argument("--input-noise", type=float, default=None,
                    help="log-normal noise on recorded training inputs (default: exact inputs)")
    ap.add_argument("--variant", default=None, choices=sorted(tasks.VARIANTS),
                    help="benchmark variant, e.g. 'misspecified' (default: the standard task)")
    args = ap.parse_args()
    task = tasks.get(args.task, variant=args.variant)
    print(json.dumps(evaluate(task, args.candidate, n_train=args.n_train, noise=args.noise,
                              input_noise=args.input_noise)))
