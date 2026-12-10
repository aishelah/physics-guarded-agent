"""Tests for the optional data knobs: input noise, harness overrides, variants.

The rule they protect: every new option defaults to the old behaviour, so the
published results reproduce exactly when the options are unused.
"""
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import harness  # noqa: E402
import tasks  # noqa: E402
from tasks.common import make_dataset  # noqa: E402

TASK_NAMES = sorted(tasks.TASKS)


def law(truth):
    return types.SimpleNamespace(fit=lambda X, y: None, predict=lambda state, X: truth(X))


@pytest.mark.parametrize("name", TASK_NAMES)
def test_input_noise_leaves_y_stream_untouched(name):
    task = tasks.get(name)
    X0, y0, yt0 = make_dataset(task, 300, 1)
    X1, y1, yt1 = make_dataset(task, 300, 1, input_noise=0.05)
    assert np.array_equal(y0, y1) and np.array_equal(yt0, yt1)
    assert not np.array_equal(X0.to_numpy(), X1.to_numpy())
    # Recorded inputs are the true ones times exp(0.05 * N(0, 1))
    log_ratio = np.log(X1.to_numpy() / X0.to_numpy())
    assert 0.04 < log_ratio.std() < 0.06


def test_input_noise_none_and_zero_match_default():
    task = tasks.get("heat_exchanger")
    X0, _, _ = make_dataset(task, 100, 1)
    Xz, _, _ = make_dataset(task, 100, 1, input_noise=0.0)
    assert np.array_equal(X0.to_numpy(), Xz.to_numpy())


def test_input_noise_per_column():
    task = tasks.get("heat_exchanger")
    X0, _, _ = make_dataset(task, 200, 1)
    X1, _, _ = make_dataset(task, 200, 1, input_noise={"UA_W_K": 0.05})
    changed = [c for c in X0.columns if not np.array_equal(X0[c], X1[c])]
    assert changed == ["UA_W_K"]
    with pytest.raises(ValueError):
        make_dataset(task, 10, 1, input_noise={"not_a_column": 0.1})


@pytest.mark.parametrize("name", TASK_NAMES)
def test_evaluate_overrides_default_to_task_values(name):
    task = tasks.get(name)
    plain = harness.evaluate(task, law(task.truth))
    explicit = harness.evaluate(task, law(task.truth), n_train=task.N_TRAIN,
                                noise=task.NOISE, input_noise=None)
    plain.pop("seconds"), explicit.pop("seconds")
    assert plain == explicit
    assert plain["cv_rel_rmse"] == pytest.approx(0.0305, abs=1e-4)  # published floor


def test_noise_floor_tracks_noise():
    task = tasks.get("vibration")
    for noise in (0.01, 0.10):
        r = harness.evaluate(task, law(task.truth), noise=noise)
        assert r["noise_floor"] == noise
        assert r["cv_rel_rmse"] == pytest.approx(noise, rel=0.1)


@pytest.mark.parametrize("name", TASK_NAMES)
def test_default_task_is_unchanged_by_variants(name):
    assert tasks.get(name) is tasks.TASKS[name]
    tasks.get(name, variant="misspecified")
    assert tasks.get(name).truth is tasks.TASKS[name].truth


@pytest.mark.parametrize("name", TASK_NAMES)
def test_misspecified_textbook_is_near_but_not_at_floor(name):
    variant = tasks.get(name, variant="misspecified")
    textbook = harness.evaluate(variant, law(tasks.get(name).truth))
    corrected = harness.evaluate(variant, law(variant.truth))
    assert corrected["cv_rel_rmse"] == pytest.approx(0.0305, abs=1e-4)
    assert 0.035 < textbook["cv_rel_rmse"] < 0.06
    # The correction is physical: the true law still passes every check
    assert all(c["pass"] for c in corrected["constraints"].values())
