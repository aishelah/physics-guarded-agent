"""Shared helpers for the simulated benchmark tasks."""
import numpy as np
import pandas as pd

# Input corruption uses its own random stream, seeded off the main seed, so that
# turning it on never changes the inputs or the y-noise drawn by the main stream.
INPUT_NOISE_SEED_OFFSET = 10_000


def loguniform(rng, lo, hi, n):
    return np.exp(rng.uniform(np.log(lo), np.log(hi), n))


def make_dataset(task, n, seed, extrapolate=False, noise=None, input_noise=None):
    """Sample inputs, compute the true response, add measurement noise.

    Noise is multiplicative and log-normal (a constant percentage error, as from
    a calibrated sensor). Returns (X, y_noisy, y_true).

    input_noise (errors-in-variables, default None = exact inputs): relative size
    of log-normal noise on the RECORDED inputs, either one number for every
    column or a dict {column: sigma} (columns left out stay exact). y and y_true
    are still computed from the true inputs, so the returned X no longer exactly
    matches the X that produced y. Drawn from a separate generator after the
    y-noise, so the default path is unchanged.
    """
    rng = np.random.default_rng(seed)
    X = task.sample_inputs(n, rng, extrapolate=extrapolate)
    y_true = np.asarray(task.truth(X), dtype=float)
    sigma = task.NOISE if noise is None else noise
    y = y_true * np.exp(sigma * rng.normal(size=n))
    if input_noise is not None:
        X = _corrupt_inputs(X, input_noise, seed + INPUT_NOISE_SEED_OFFSET)
    return X.reset_index(drop=True), y, y_true


def _corrupt_inputs(X, input_noise, seed):
    """Multiply each input column by exp(sigma * N(0, 1)), one draw per cell."""
    if isinstance(input_noise, dict):
        unknown = set(input_noise) - set(X.columns)
        if unknown:
            raise ValueError(f"input_noise names unknown columns: {sorted(unknown)}")
        sigmas = np.array([float(input_noise.get(c, 0.0)) for c in X.columns])
    else:
        sigmas = np.full(X.shape[1], float(input_noise))
    rng = np.random.default_rng(seed)
    # Draw for every column (even sigma 0) so one column's noise does not depend
    # on which other columns are corrupted.
    z = rng.normal(size=X.shape)
    X = X.copy()
    X[:] = X.to_numpy(dtype=float) * np.exp(sigmas * z)
    return X


def as_frame(columns):
    return pd.DataFrame(columns)
