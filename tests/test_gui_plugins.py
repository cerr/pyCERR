"""Add-on tools of the desktop viewer (cerr.viewer_tools entry points)."""
import types

import pytest

pytest.importorskip("cerr.viewer.pycerr_gui.main_window")
from cerr.viewer.pycerr_gui import plugins, PyCerrViewer, _get_app  # noqa: E402


def _entryPoint(name, func):
    return types.SimpleNamespace(name=name, load=lambda: func)


def test_a_tool_that_fails_does_not_stop_the_others(monkeypatch):
    def broken(viewer):
        raise ImportError("no such module")
    seen = []
    monkeypatch.setattr(plugins, "_toolEntryPoints", lambda: [
        _entryPoint("broken", broken), _entryPoint("good", seen.append)])
    viewer = object()
    with pytest.warns(RuntimeWarning, match="broken"):
        assert plugins.load_viewer_tools(viewer) == ["good"]
    assert seen == [viewer]


def test_viewer_registers_tools_and_tells_them_when_the_scene_clears(monkeypatch):
    calls = []

    def register(viewer):
        viewer.add_tool_action("My tool", lambda: calls.append("menu"))
        viewer.sceneCleared.connect(lambda: calls.append("cleared"))
    monkeypatch.setattr(plugins, "_toolEntryPoints",
                        lambda: [_entryPoint("mytool", register)])
    _get_app()
    win = PyCerrViewer()
    try:
        action = [a for a in win.toolsMenu.actions() if a.text() == "My tool"]
        assert len(action) == 1
        action[0].trigger()
        assert calls == ["menu"]
        win.planC = types.SimpleNamespace(scan=[], structure=[], dose=[])
        win.resultOverlay = {"view": "x"}
        win.clear_scene(confirm=False)
        assert calls == ["menu", "cleared"]
        assert win.resultOverlay is None
    finally:
        win.close()
