"""Tools that other installed packages add to the desktop viewer.

A package adds a tool by declaring an entry point in the group
``cerr.viewer_tools`` that names a function taking the viewer, for example in
its ``pyproject.toml``::

    [project.entry-points."cerr.viewer_tools"]
    mytool = "mypackage.gui:register"

:func:`load_viewer_tools` calls that function once for every new viewer window.
It can add a menu entry (``viewer.add_tool_action``), track its windows
(``viewer.add_tool_window``), draw results (``viewer.set_result_overlay``) and
follow ``viewer.sceneCleared``. urOMT (https://github.com/cerr/urOMT) is one
such package.
"""
import warnings
from importlib.metadata import entry_points

ENTRY_POINT_GROUP = "cerr.viewer_tools"


def _toolEntryPoints():
    """Entry points in :data:`ENTRY_POINT_GROUP`, one per name."""
    eps = entry_points()
    eps = (eps.select(group=ENTRY_POINT_GROUP) if hasattr(eps, "select")
           else eps.get(ENTRY_POINT_GROUP, ()))         # Python 3.9
    # an editable install next to a regular one lists the same tool twice
    return list({ep.name: ep for ep in eps}.values())


def load_viewer_tools(viewer):
    """Let every installed add-on tool register itself on a viewer window.

    A tool that fails to load is skipped with a warning, so it cannot stop the
    viewer from opening.

    Args:
        viewer (PyCerrViewer): The new viewer window.

    Returns:
        list[str]: Names of the tools that registered.
    """
    loaded = []
    for ep in _toolEntryPoints():
        try:
            ep.load()(viewer)
            loaded.append(ep.name)
        except Exception as e:  # noqa: BLE001 (third-party code)
            warnings.warn("pyCERR viewer tool '%s' could not be loaded: %s"
                          % (ep.name, e), RuntimeWarning, stacklevel=2)
    return loaded
