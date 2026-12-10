"""Simulated benchmark problems with known ground truth.

Each task module defines:
    NAME, TITLE, TARGET, NOISE, N_TRAIN, INPUTS (column -> description), BRIEF
    sample_inputs(n, rng, extrapolate=False) -> DataFrame
    truth(X) -> array of the exact response
    CONSTRAINTS -> list of physics checks, measured by harness.py
and optionally
    truth_misspecified(X) -> textbook law plus a small, physically plausible
                             systematic correction (the "misspecified" variant)
"""
import types

from . import heat_exchanger, pipe_flow, vibration

TASKS = {m.NAME: m for m in (heat_exchanger, pipe_flow, vibration)}

# Separate benchmark variants. The default (variant=None) is the standard task.
# "misspecified": the data come from truth_misspecified, so a model that only
# recalls the textbook formula lands near, but not at, the noise floor. BRIEF and
# CONSTRAINTS are unchanged: the agent is not told about the correction.
VARIANTS = {"misspecified": "truth_misspecified"}


def get(name, variant=None):
    if name not in TASKS:
        raise SystemExit(f"unknown task '{name}'. Choose from: {', '.join(TASKS)}")
    task = TASKS[name]
    if variant is None:
        return task
    if variant not in VARIANTS:
        raise SystemExit(f"unknown variant '{variant}'. Choose from: {', '.join(VARIANTS)}")
    return _variant(task, variant)


def _variant(task, variant):
    """A copy of the task namespace whose truth() is replaced. The module itself
    is not modified, so the standard task is untouched."""
    attrs = {k: v for k, v in vars(task).items() if not k.startswith("__")}
    attrs.update(NAME=f"{task.NAME}_{variant}", VARIANT=variant,
                 truth=getattr(task, VARIANTS[variant]))
    return types.SimpleNamespace(**attrs)
