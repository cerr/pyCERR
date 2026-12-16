"""The desktop viewer runs on Qt's offscreen platform without OpenGL errors.

Offscreen Qt (QT_QPA_PLATFORM=offscreen, used for headless screenshots) cannot create OpenGL contexts. Creating the
pyvista/VTK 3D widget there printed "QOpenGLWidget is not supported on this platform" / "Failed to create context",
and every window shown printed "This plugin does not support propagateSizeHints()". 3D views now use the matplotlib
fallback on such platforms, and the harmless size-hint message is filtered.

The viewer runs in a subprocess so that the offscreen platform does not clash with the QApplication of other tests
(CI runs those under xvfb).
"""
import importlib.util
import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("qtpy")
pytest.importorskip("cerr.viewer.pycerr_gui.main_window")

SCRIPT = textwrap.dedent("""
    import os, sys
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from cerr import plan_container as pc
    from cerr.viewer.pycerr_gui import capture
    from cerr.viewer.pycerr_gui.app import _get_app
    from cerr.viewer.pycerr_gui import common

    planC = pc.loadDcmDir(sys.argv[2])
    views = {}

    def grid(v):
        v.set_layout("grid")              # includes a 3D view
        _get_app().processEvents()
        views.update(v.views)

    capture(planC, sys.argv[1], target="window", setup=grid)
    threeD = [w for w in views.values() if w.is3d]
    print("RESULT platform=%s gpu=%s n3d=%d vtk=%s" % (
        common._qt_platform_name(), common.gpu_3d_available(), len(threeD),
        any(w.vtk_widget is not None for w in threeD)), flush=True)
""")


def test_offscreen_viewer_has_no_opengl_or_size_hint_messages(tmp_path):
    # A small synthetic CT with an RTSTRUCT, from the edge-point test next to this file.
    spec = importlib.util.spec_from_file_location(
        "edge_points_case", os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_rasterseg_edge_points.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    write_case = module.write_case
    case = tmp_path / "case"
    case.mkdir()
    write_case(case)
    script = tmp_path / "run_viewer.py"
    script.write_text(SCRIPT)
    shot = tmp_path / "shot.png"
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen",
               PYTHONPATH=os.pathsep.join(p for p in (repo, os.environ.get("PYTHONPATH")) if p))
    proc = subprocess.run([sys.executable, str(script), str(shot), str(case)], capture_output=True, text=True,
                          timeout=300, env=env, cwd=repo)
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output[-3000:]
    assert "RESULT platform=offscreen gpu=False n3d=1 vtk=False" in proc.stdout, output[-3000:]
    for message in ("QOpenGLWidget", "OpenGL", "propagateSizeHints"):
        assert message not in output, output[-3000:]
    assert shot.exists() and shot.stat().st_size > 0
