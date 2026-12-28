"""Every example must run. EVOREC_SMALL keeps this short and does not touch results/."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SCRIPTS = sorted(
    p.name for p in EXAMPLES.glob("*.py") if p.name not in ("_common.py", "make_figures.py")
)


@pytest.mark.slow
@pytest.mark.parametrize("script", SCRIPTS)
def test_example_runs(script):
    r = subprocess.run(
        [sys.executable, script],
        cwd=EXAMPLES,
        env={**os.environ, "EVOREC_SMALL": "1"},
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert r.returncode == 0, r.stderr[-3000:]
    assert "nan" not in r.stdout.lower().replace("nanosecond", ""), r.stdout[-3000:]
