"""Safety check against MOSEK: certified bounds never undercut the true optimum.

Skipped unless MOSEK and a license are available.  With the license in the repo
root, run e.g.  MOSEKLM_LICENSE_FILE=$PWD/mosek.lic pytest tests/test_reference.py
"""
import os
from pathlib import Path

import pytest

mosek = pytest.importorskip("mosek")
pytest.importorskip("cvxpy")

_lic = Path(__file__).resolve().parents[1] / "mosek.lic"
if "MOSEKLM_LICENSE_FILE" not in os.environ and _lic.exists():
    os.environ["MOSEKLM_LICENSE_FILE"] = str(_lic)

try:
    with mosek.Env() as _env:
        _env.checkoutlicense(mosek.feature.pts)
except mosek.Error:
    pytest.skip("no MOSEK license", allow_module_level=True)

from batchnpa.bench.compare import compare_case  # noqa: E402
from batchnpa.builder import CGLMP3_SCENARIO, CHSH_SCENARIO, I3322_SCENARIO  # noqa: E402
from batchnpa.solvers import ADMMSettings  # noqa: E402


@pytest.mark.parametrize("name,sc,level", [
    ("chsh", CHSH_SCENARIO, "1+AB"),
    ("i3322", I3322_SCENARIO, "1"),
    ("cglmp3", CGLMP3_SCENARIO, "1"),
])
def test_certified_bounds_never_below_mosek(name, sc, level):
    row = compare_case(name, sc, level, batch=10, seed=123, solver="MOSEK", threads=1,
                       ref_tol=1e-8, settings=ADMMSettings(tol=1e-6, check_every=10),
                       backend="numpy", dtype="float64")
    assert row["violations"] == 0
    assert row["median_excess"] < 1e-3
