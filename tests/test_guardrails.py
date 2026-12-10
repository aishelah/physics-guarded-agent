"""Tests for guardrails.static_check: what proposed model code may and may not do."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guardrails import static_check  # noqa: E402

MODEL = "\ndef fit(X, y):\n    pass\n\ndef predict(X):\n    pass\n"

BLOCKED = {
    "plain import": "import tasks",
    "submodule import": "import tasks.pipe_flow",
    "from-import of simulator": "from tasks.pipe_flow import simulate",
    "star import": "from tasks import *",
    "hidden in a list": "import numpy, tasks",
    "relative import": "from . import tasks",
    "__import__ call": "m = __import__('tasks')",
    "importlib": "import importlib\nm = importlib.import_module('tasks')",
    "builtins dict lookup": "m = __builtins__['__im' + 'port__']('tasks')",
    "builtins via numpy": "import numpy as np\nb = np.__builtins__",
    "subclasses walk": "c = ().__class__.__bases__[0].__subclasses__()",
    "reading data": "import pandas as pd\ndf = pd.read_csv('data.csv')",
}


@pytest.mark.parametrize("code", BLOCKED.values(), ids=BLOCKED.keys())
def test_blocked(code):
    assert static_check(code + MODEL), "expected at least one problem"


def test_normal_model_passes():
    code = (
        "import numpy as np\n"
        "from sklearn.linear_model import Ridge\n"
        "class Wrapper:\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "_m = Ridge()\n"
        "def fit(X, y):\n"
        "    _m.fit(np.log(X), y)\n"
        "def predict(X):\n"
        "    return _m.predict(np.log(X))\n"
        "if __name__ == '__main__':\n"
        "    pass\n"
    )
    assert static_check(code) == []


def test_missing_functions_reported():
    assert static_check("import numpy") == [
        "missing required function 'fit'",
        "missing required function 'predict'",
    ]
