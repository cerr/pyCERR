"""The parts of cerr.mri_metrics.dce_mri that other packages build on.

urOMT (https://github.com/cerr/urOMT) calls getScanOrder, buildConcDict and normalizeToBaseline. Since urOMT lives in
its own repository, a change to one of their signatures would break it without failing any pyCERR test, so the
signatures are pinned here. A change that only adds an optional keyword at the end is backward compatible: extend the
expected signature below. Anything else needs a coordinated urOMT release.

Importing the module must not load matplotlib.pyplot (which picks a GUI backend); only the plotting functions do.
"""
import inspect
import os
import subprocess
import sys

import numpy as np

from cerr.mri_metrics import dce_mri

EXPECTED = {
    "getScanOrder": [("planC", inspect.Parameter.empty), ("scanNumV", None), ("returnBasis", False)],
    "buildConcDict": [("planC", inspect.Parameter.empty), ("scanNum", inspect.Parameter.empty),
                      ("T10", inspect.Parameter.empty), ("r1", inspect.Parameter.empty),
                      ("TR", None), ("FA", None), ("clip", None)],
    "normalizeToBaseline": [("scanArr4M", inspect.Parameter.empty), ("mask3M", inspect.Parameter.empty),
                            ("timePtsV", inspect.Parameter.empty), ("basePts", None), ("imgSmoothDict", None),
                            ("enhThresh", None), ("method", "RSE"), ("concDict", None), ("plotDict", None)],
}


def test_public_api_is_listed():
    assert set(dce_mri.PUBLIC_API) == set(EXPECTED)
    for name in dce_mri.PUBLIC_API:
        assert callable(getattr(dce_mri, name))


def test_public_api_signatures_are_unchanged():
    for name, expected in EXPECTED.items():
        params = list(inspect.signature(getattr(dce_mri, name)).parameters.values())
        # Existing parameters keep their names, order and defaults.
        assert [(p.name, p.default) for p in params[:len(expected)]] == expected, name
        # Anything added after them must be optional.
        for p in params[len(expected):]:
            assert p.default is not inspect.Parameter.empty, f"{name}: new parameter {p.name} needs a default"


def test_normalize_to_baseline_returns_four_values():
    rng = np.random.default_rng(0)
    nT = 8
    curve = np.r_[np.ones(3), 1 + np.linspace(0.5, 1.5, nT - 3)] * 100
    scan4M = np.broadcast_to(curve, (4, 5, 2, nT)).copy() + rng.normal(0, 0.1, (4, 5, 2, nT))
    mask3M = np.ones((4, 5, 2), dtype=bool)
    out = dce_mri.normalizeToBaseline(scan4M, mask3M, np.arange(nT) * 0.5, basePts=3)
    assert len(out) == 4
    normScan4M, uptakeTimeV, baseline3M, basePts = out
    assert normScan4M.shape[:3] == (4, 5, 2) and baseline3M.shape == (4, 5, 2) and basePts == 3


def _run(code):
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, MPLBACKEND="Agg",
               PYTHONPATH=os.pathsep.join(p for p in (repo, os.environ.get("PYTHONPATH")) if p))
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=repo)


def test_importing_the_module_does_not_load_pyplot():
    res = _run("import sys\n"
               "import cerr.mri_metrics.dce_mri\n"
               "assert 'matplotlib.pyplot' not in sys.modules, 'pyplot was imported'\n")
    assert res.returncode == 0, res.stderr


def test_plotting_still_works(tmp_path):
    out = tmp_path / "uptake.png"
    res = _run("import sys, numpy as np\n"
               "from cerr.mri_metrics import dce_mri\n"
               f"assert dce_mri.plotUptake(np.arange(6), np.arange(6) ** 2, False, savePath={str(out)!r}) == 0\n"
               "assert 'matplotlib.pyplot' in sys.modules\n")
    assert res.returncode == 0, res.stderr
    assert out.exists() and out.stat().st_size > 0
