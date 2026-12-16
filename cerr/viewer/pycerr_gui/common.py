"""Shared imports, constants and small helpers for the pyCERR viewer GUI."""

import os
import sys
import time

# ---------------------------------------------------------------------------
# If pyCERR is not pip-installed, point this at your local checkout, e.g.
# r"C:\software\pyCERR_master\pyCERR"  (the folder that CONTAINS the "cerr" pkg)
# ---------------------------------------------------------------------------
PYCERR_PATH = r"C:\software\pyCERR_master\pyCERR"
if os.path.isdir(PYCERR_PATH) and PYCERR_PATH not in sys.path:
    sys.path.insert(0, PYCERR_PATH)

import numpy as np

# qtpy picks whichever Qt binding is installed (PyQt5, PyQt6, PySide2 or
# PySide6; set QT_API to choose one), so the viewer runs on Qt5 or Qt6.
try:
    from qtpy import QtCore, QtGui, QtWidgets
    from qtpy.QtCore import Qt
except Exception as exc:  # no qtpy, or qtpy found no Qt binding
    # The Qt binding is an optional dependency (see pyproject's `viewer`
    # extra), so say how to get it rather than surfacing a bare
    # "No module named 'qtpy'" or qtpy's QtBindingsNotFoundError.
    raise ImportError(
        "The pyCERR desktop viewer needs qtpy and a Qt binding (PyQt5, PyQt6, "
        "PySide2 or PySide6), which are not part of the base install. "
        "Install them with:\n"
        '    pip install "pycerr[viewer]"\n'
        "For notebooks use the Qt-free viewer instead: "
        "from cerr.viewer.pycerr_nbviewer import showNB"
    ) from exc

import logging

import matplotlib

try:
    # Put pyplot on Qt too when that is possible. The windows build their Qt
    # canvases directly, so they work either way; the switch is refused when
    # pyplot is already running headless (e.g. imported on a server without a
    # display before this module), and failing the import there would be wrong.
    matplotlib.use("QtAgg")
except ImportError:
    pass


# The slice views are deliberately aspect='equal'/adjustable='datalim' (square
# pixels, filling the panel). Restoring an exact zoom box pins both x- and
# y-limits, so matplotlib honors x, recomputes y from the aspect, and logs
# "Ignoring fixed x/y limits to fulfill fixed data aspect...". That is the
# intended behavior here; drop just that record (it is logged, not warned).
class _AspectLimitLogFilter(logging.Filter):
    def filter(self, record):  # noqa: A003
        return "Ignoring fixed" not in record.getMessage()


logging.getLogger("matplotlib.axes._base").addFilter(_AspectLimitLogFilter())

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from mpl_toolkits.mplot3d import Axes3D  # noqa: E402,F401  (3d projection)
from scipy.interpolate import RegularGridInterpolator  # noqa: E402
from scipy.ndimage import binary_dilation  # noqa: E402

# Optional GPU-accelerated 3D view (falls back to matplotlib if missing):
#   pip install pyvista pyvistaqt
try:
    import pyvista as pv  # noqa: E402
    from pyvistaqt import QtInteractor  # noqa: E402
    HAS_PYVISTA = True
except Exception:  # noqa: BLE001  (VTK can fail on import, not just missing)
    HAS_PYVISTA = False

# Qt platform plugins that cannot create OpenGL contexts. On these (e.g. headless
# runs with QT_QPA_PLATFORM=offscreen) the pyvista/VTK widget fails with
# "QOpenGLWidget is not supported on this platform", so 3D views use the
# matplotlib fallback instead.
_NO_OPENGL_PLATFORMS = {"offscreen", "minimal", "vnc"}


def _qt_platform_name():
    """Return the name of Qt's platform plugin (e.g. 'windows', 'xcb', 'offscreen')."""
    app = QtGui.QGuiApplication.instance()
    if app is not None:
        name = app.platformName()
    else:
        name = os.environ.get("QT_QPA_PLATFORM", "")
    return name.split(":")[0].strip().lower()


def gpu_3d_available():
    """Return True when the GPU (pyvista/VTK) 3D view can be used.

    It needs pyvista and pyvistaqt, and a Qt platform that can create OpenGL contexts.
    The offscreen and minimal platforms cannot, so 3D views fall back to matplotlib there.

    Returns:
        bool: True if the pyvista/VTK widget can be created.
    """
    return HAS_PYVISTA and _qt_platform_name() not in _NO_OPENGL_PLATFORMS


# Messages Qt's offscreen and minimal platforms print for every window shown;
# they mean nothing for pyCERR and are dropped.
_IGNORED_QT_MESSAGES = ("This plugin does not support propagateSizeHints()",)
_previousQtMessageHandler = None
_qtMessageFilterInstalled = False


def _qtMessageFilter(mode, context, message):
    if any(text in message for text in _IGNORED_QT_MESSAGES):
        return
    if _previousQtMessageHandler is not None:
        _previousQtMessageHandler(mode, context, message)
    else:
        sys.stderr.write(message + "\n")


def install_headless_qt_message_filter():
    """On Qt platforms without a display (offscreen, minimal), drop Qt's harmless
    "This plugin does not support propagateSizeHints()" messages. Other messages
    pass through unchanged. Does nothing on normal desktop platforms.
    """
    global _previousQtMessageHandler, _qtMessageFilterInstalled
    if _qtMessageFilterInstalled or _qt_platform_name() not in _NO_OPENGL_PLATFORMS:
        return
    _previousQtMessageHandler = QtCore.qInstallMessageHandler(_qtMessageFilter)
    _qtMessageFilterInstalled = True

import cerr.plan_container as pc  # noqa: E402
import cerr.contour.rasterseg as rs  # noqa: E402
import cerr.dataclasses.scan as scn  # noqa: E402
from cerr import dvh as cerrDvh  # noqa: E402

# Manual Agg blitting paints the Agg buffer straight onto the canvas widget.
# On macOS's Qt backend that constructs a QPainter on the widget outside its
# paintEvent (illegal), producing "QWidget::paintEngine: Should no longer be
# called" / "QPainter::begin: ... engine == 0" and recursive-repaint warnings.
# Where blitting is unsafe, the crosshair is drawn as a normal (non-animated)
# artist and repositioned with a full draw_idle() instead.
CROSSHAIR_BLIT_OK = sys.platform != "darwin"

# CERR dose colormaps (ported from MATLAB CERR's CERRColorMap.m).
# Keep cerr_colormaps.py next to this file; falls back to jet if missing.
try:
    from cerr.viewer.cerr_colormaps import CERR_COLORMAP_NAMES, \
        get_cmap as _cerr_get_cmap, get_lut as _cerr_get_lut
except ImportError:  # pragma: no cover
    CERR_COLORMAP_NAMES = []
    _cerr_get_cmap = _cerr_get_lut = None

# Familiar matplotlib colormaps offered for dose alongside CERR's own maps.
_MPL_DOSE_CMAPS = ["jet", "turbo", "rainbow", "viridis", "hot", "cool"]
DOSE_CMAP_NAMES = _MPL_DOSE_CMAPS + [c for c in CERR_COLORMAP_NAMES
                                     if c not in _MPL_DOSE_CMAPS]
# CERR's default dose colormap, falling back to jet if it is unavailable.
DEFAULT_DOSE_CMAP = "starinterp" if "starinterp" in CERR_COLORMAP_NAMES \
    else "jet"


def cerr_get_cmap(name):
    """Colormap by name: a CERR colormap when available, else matplotlib.

    Args:
        name (str): Colormap name.

    Returns:
        matplotlib.colors.Colormap: The colormap.
    """
    if _cerr_get_cmap is not None and name in CERR_COLORMAP_NAMES:
        return _cerr_get_cmap(name)
    return plt.get_cmap(name)


def cerr_get_lut(name, n=256):
    """Lookup table for a colormap: a CERR colormap when available, else matplotlib.

    Args:
        name (str): Colormap name.
        n (int): Number of entries (default 256).

    Returns:
        np.ndarray(dtype=uint8): (n x 3) RGB values in 0-255.
    """
    if _cerr_get_lut is not None and name in CERR_COLORMAP_NAMES:
        return _cerr_get_lut(name, n)
    return (plt.get_cmap(name)(np.linspace(0, 1, n))[:, :3] * 255
            ).astype(np.uint8)


# ---------------------------------------------------------------------------#
#  CT window presets (center, width) - same spirit as CERR's CTWindow menu
# ---------------------------------------------------------------------------#
CT_WINDOW_PRESETS = {
    "--- Manual ---": None,
    "Abd/Med": (-10, 330),
    "Head": (45, 125),
    "Liver": (80, 305),
    "Lung": (-500, 1500),
    "Spine": (30, 300),
    "Vrt/Bone": (400, 1500),
    "Soft Tissue": (40, 400),
    "Brain": (40, 80),
    "PET SUV": (2.5, 5),
}

VIEW_AXIAL, VIEW_SAGITTAL, VIEW_CORONAL = "Axial", "Sagittal", "Coronal"
VIEW_3D = "3D"
# user-facing display name for an orientation (the constants double as keys)
VIEW_DISPLAY = {VIEW_3D: "3D Cut Planes"}

# colors of the plane outlines in the 3D view, per orientation
PLANE_COLORS = {VIEW_AXIAL: "#e8c542", VIEW_SAGITTAL: "#3ad6e0",
                VIEW_CORONAL: "#ff66ff"}

# patient-orientation labels along pyCERR virtual axes:
# +x = patient Left, +y = Anterior, +z = Inferior (see scan.py: y and z are
# negated relative to DICOM LPS when building virtual coordinates)
ORIENT_POS = {"x": "L", "y": "A", "z": "I"}
ORIENT_NEG = {"x": "R", "y": "P", "z": "S"}
AXES_2D = {VIEW_AXIAL: ("x", "y"), VIEW_SAGITTAL: ("y", "z"),
           VIEW_CORONAL: ("x", "z")}   # (horizontal, vertical) per view
# which orientation a view's horizontal/vertical crosshair line navigates
CROSS_TARGET = {
    (VIEW_AXIAL, "h"): VIEW_SAGITTAL, (VIEW_AXIAL, "v"): VIEW_CORONAL,
    (VIEW_SAGITTAL, "h"): VIEW_CORONAL, (VIEW_SAGITTAL, "v"): VIEW_AXIAL,
    (VIEW_CORONAL, "h"): VIEW_SAGITTAL, (VIEW_CORONAL, "v"): VIEW_AXIAL,
}
N3D = 72   # max samples per dimension for the textured planes in the 3D view
# scan-array axes (0=row/y, 1=col/x, 2=slice/z) mapping to a view's
# (horizontal, vertical, through-plane) directions - for urOMT overlays
UROMT_AXES = {VIEW_AXIAL: (1, 0, 2), VIEW_SAGITTAL: (0, 2, 1),
              VIEW_CORONAL: (1, 2, 0)}

# 3-D urOMT pathline direction arrow: ONE narrow cone at the end of each path
# (no seed marker - two markers per path obscured the paths themselves). Sized
# as a fraction of the MEDIAN PATH LENGTH, since a glyph scaled off the scan FOV
# blankets the geometry it is meant to annotate. The small radius/height ratio
# is what makes it read as a narrow arrowhead rather than a blob.
_PATH_CONE_FRAC = 0.5

# The `spfs` that runGLAD (and therefore Part 4) uses by default. The viewer
# only re-integrates pathlines when the user asks for something other than this,
# so the stored Lagrangian result is reused in the common case.
_LAG_RUN_SPFS = 1

# Target number of drawn segments per pathline. runGLAD records one vertex
# per integration sub-step (33 for a 13-interval run) for curves only a
# couple of voxels long, and matplotlib builds one Path per segment - so
# the recorded sampling is far finer than the display needs.
_PATH_MAX_SEGS = 10
_PATH_CONE_RADIUS = 0.16

# Every actor name the urOMT 3-D overlay adds to a pyvista scene. Listed once
# so an overlay-only update can remove exactly these and leave the scan
# volume, structures and dose alone.
UROMT_3D_ACTORS = ("uromt_scalar", "uromt_vec", "uromt_paths",
                   "uromt_path_end")

# The deformation-vector-field overlay shares the urOMT 3-D builder, so its
# actors carry the same suffixes under a "dvf" prefix - distinct names let the
# two overlays coexist in one scene (pyvista actor names are unique, so a shared
# name would make whichever is added last replace the other).
DVF_3D_ACTORS = tuple(nm.replace("uromt_", "dvf_") for nm in UROMT_3D_ACTORS)

# Above this many drawn pathlines the 3-D direction cones are dropped. One
# solid cone per path is readable at a few hundred paths and is pure clutter at
# ten thousand - it hides the paths it is meant to annotate, which is the whole
# reason the markers were made small in the first place. Raise "every N" (or
# this number) if the arrowheads are wanted at higher density.
_PATH_CONE_MAX = 1500

# Colormaps offered for fused scan overlays
OVERLAY_CMAPS = ["hot", "jet", "cool", "spring", "winter", "copper",
                 "viridis", "gray"]
# Colormaps offered for the base scan / registration-QA images (gray default)
SCAN_CMAPS = ["gray", "bone", "hot", "jet", "viridis", "magma", "plasma",
              "copper", "cool", "Greens", "Reds", "Blues"]


def ascending(coords, arr, axis):
    """Return coords sorted ascending and array flipped along axis to match.

    Args:
        coords (array-like): 1D coordinates along ``axis``.
        arr (np.ndarray): Array whose ``axis`` matches ``coords``.
        axis (int): Axis of ``arr`` that ``coords`` index.

    Returns:
        tuple: ``(coords, arr)`` with coords ascending and arr flipped to match (unchanged if
            already ascending).
    """
    coords = np.asarray(coords, dtype=float)
    if coords.size > 1 and coords[0] > coords[-1]:
        return coords[::-1], np.flip(arr, axis=axis)
    return coords, arr


if HAS_PYVISTA:
    class _VtkView(QtInteractor):
        """pyvista interactor that adds a right-CLICK signal (right-drag
        still zooms via VTK's trackball style) and lets the owner take
        over left-drags for plane dragging via the pick/drag hooks."""
        rightClicked = QtCore.Signal()
        doubleClicked = QtCore.Signal()

        def __init__(self, parent=None):
            super().__init__(parent)
            self._rpos = None
            self._plane_dragging = False
            # hooks installed by the viewer: pick(pos)->bool starts a plane
            # drag and consumes the event; drag(pos)/end() continue/finish
            self.pick_plane = None
            self.drag_plane = None
            self.end_plane_drag = None

        def mousePressEvent(self, ev):
            if ev.button() == Qt.MouseButton.LeftButton and self.pick_plane is not None \
                    and self.pick_plane(ev.position()):
                self._plane_dragging = True
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                return            # consumed: no camera rotation
            if ev.button() == Qt.MouseButton.RightButton:
                self._rpos = ev.position()
            super().mousePressEvent(ev)

        def mouseDoubleClickEvent(self, ev):
            # double-click resets the 3D camera to the default framing
            if ev.button() == Qt.MouseButton.LeftButton and not self._plane_dragging:
                self.doubleClicked.emit()
                return
            super().mouseDoubleClickEvent(ev)

        def mouseMoveEvent(self, ev):
            if self._plane_dragging:
                if self.drag_plane is not None:
                    self.drag_plane(ev.position())
                return
            super().mouseMoveEvent(ev)

        def mouseReleaseEvent(self, ev):
            if self._plane_dragging and ev.button() == Qt.MouseButton.LeftButton:
                self._plane_dragging = False
                self.setCursor(Qt.CursorShape.ArrowCursor)
                if self.end_plane_drag is not None:
                    self.end_plane_drag()
                return
            if ev.button() == Qt.MouseButton.RightButton and self._rpos is not None \
                    and (ev.position() - self._rpos).manhattanLength() < 8:
                self.rightClicked.emit()
            self._rpos = None
            super().mouseReleaseEvent(ev)


# ---------------------------------------------------------------------------#
#  One orthogonal slice view (matplotlib canvas inside a Qt widget)
# ---------------------------------------------------------------------------#

def _pycerr_version():
    """Best-effort pyCERR version string for the About dialog."""
    try:
        from importlib.metadata import version, PackageNotFoundError
        try:
            return version("pycerr")
        except PackageNotFoundError:
            pass
    except Exception:  # noqa: BLE001
        pass
    try:
        from cerr._version import __version__
        return __version__
    except Exception:  # noqa: BLE001
        return "unknown"


_CONTOUR_CURSORS = {}


def _contour_cursor(kind):
    """Cached custom contouring cursor: 'pen' (freehand / polygon) or 'brush'
    (disk/ball mode). Drawn with a white halo for visibility; the hotspot is at
    the drawing tip (lower-left)."""
    cur = _CONTOUR_CURSORS.get(kind)
    if cur is not None:
        return cur
    pm = QtGui.QPixmap(24, 24)
    pm.fill(Qt.GlobalColor.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    halo = QtGui.QPen(QtGui.QColor("white"), 3.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    ink = QtGui.QPen(QtGui.QColor("black"), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    for pen in (halo, ink):                       # the shaft (handle / body)
        p.setPen(pen)
        p.drawLine(7, 17, 20, 4)
    p.setPen(QtGui.QPen(QtGui.QColor("white"), 0.8))
    if kind == "brush":                           # blunt, flared bristle head
        p.setBrush(QtGui.QColor("#3a3a3a"))
        p.drawPolygon(QtGui.QPolygon([
            QtCore.QPoint(2, 22), QtCore.QPoint(8, 14),
            QtCore.QPoint(11, 17), QtCore.QPoint(5, 23)]))
    else:                                         # pointed pen nib
        p.setBrush(QtGui.QColor("black"))
        p.drawPolygon(QtGui.QPolygon([
            QtCore.QPoint(3, 21), QtCore.QPoint(9, 15),
            QtCore.QPoint(6, 13)]))
    p.end()
    cur = QtGui.QCursor(pm, 4, 20)                 # hotspot at the tip
    _CONTOUR_CURSORS[kind] = cur
    return cur


class _CheckFrameDelegate(QtWidgets.QStyledItemDelegate):
    """Item delegate that draws a thin white frame around each item's
    check-box, so the boxes stay visible on a dark list background. The
    style's own check mark is kept."""

    MARGIN = 1.5      # px between the check-box and the frame
    ROW_PAD = 4       # extra row height, so the frame fits inside its row

    def sizeHint(self, option, index):
        size = super().sizeHint(option, index)
        return size + QtCore.QSize(0, self.ROW_PAD)

    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        if index.data(Qt.ItemDataRole.CheckStateRole) is None:
            return
        opt = QtWidgets.QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        widget = option.widget
        style = widget.style() if widget is not None else QtWidgets.QApplication.style()
        box = style.subElementRect(
            QtWidgets.QStyle.SubElement.SE_ItemViewItemCheckIndicator, opt, widget)
        if not box.isValid():
            return
        m = self.MARGIN
        frame = QtCore.QRectF(box).adjusted(-m, -m, m, m)
        frame = frame.intersected(QtCore.QRectF(option.rect).adjusted(0.5, 0.5, -0.5, -0.5))
        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setPen(QtGui.QPen(QtGui.QColor("white"), 1.2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(frame, 2.5, 2.5)
        painter.restore()


def _nonmodal_box(parent, title, text, icon, rich=False):
    """Build and show() a non-modal QMessageBox. Modal message boxes can hang
    or fail to appear when the viewer runs inside an integrated event loop
    (show() / IPython %gui qt). The Qt parent keeps the box alive; it deletes
    itself on close."""
    box = QtWidgets.QMessageBox(parent)
    box.setIcon(icon)
    box.setWindowTitle(title)
    if rich:
        box.setTextFormat(Qt.TextFormat.RichText)
    box.setText(text)
    box.setModal(False)
    box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
    box.show()
    box.raise_()
    box.activateWindow()
    return box


def _show_info(parent, title, text, rich=False):
    return _nonmodal_box(parent, title, text,
                         QtWidgets.QMessageBox.Icon.Information, rich)


def _show_warning(parent, title, text):
    return _nonmodal_box(parent, title, text, QtWidgets.QMessageBox.Icon.Warning)


def _show_error(parent, title, text):
    return _nonmodal_box(parent, title, text, QtWidgets.QMessageBox.Icon.Critical)


_LOGO_DIR = os.path.dirname(__file__)


def pycerr_icon():
    """The pyCERR logo as a QIcon, using the platform-native icon format:
    multi-resolution .ico on Windows (16-256 px, so the taskbar, title bar
    and Explorer each pick the right size), .icns on macOS, and .png
    elsewhere (Linux desktops use PNGs directly). Falls back to the PNG if
    the native file is missing.

    Returns:
        QtGui.QIcon: The pyCERR icon.
    """
    if sys.platform == "win32":
        name = "CERR_logo.ico"
    elif sys.platform == "darwin":
        name = "CERR_logo.icns"
    else:
        name = "CERR_logo.png"
    path = os.path.join(_LOGO_DIR, name)
    if not os.path.isfile(path):
        path = os.path.join(_LOGO_DIR, "CERR_logo.png")
    return QtGui.QIcon(path)


_THEME_STYLESHEET = (
    "QMainWindow, QMenuBar, QStatusBar, QDialog { background: #d4d4d4; }"
    "QMenuBar::item:selected, QMenu::item:selected { background: #b0c4de; }")


def _theme_palette():
    """Light-gray panel palette (dark text, blue highlight). The image views
    themselves stay black (set on each matplotlib canvas)."""
    pal = QtGui.QPalette()
    gray = QtGui.QColor(212, 212, 212)
    pal.setColor(QtGui.QPalette.ColorRole.Window, gray)
    pal.setColor(QtGui.QPalette.ColorRole.WindowText, Qt.GlobalColor.black)
    pal.setColor(QtGui.QPalette.ColorRole.Base, QtGui.QColor(245, 245, 245))
    pal.setColor(QtGui.QPalette.ColorRole.AlternateBase, QtGui.QColor(228, 228, 228))
    pal.setColor(QtGui.QPalette.ColorRole.Text, Qt.GlobalColor.black)
    pal.setColor(QtGui.QPalette.ColorRole.Button, QtGui.QColor(224, 224, 224))
    pal.setColor(QtGui.QPalette.ColorRole.ButtonText, Qt.GlobalColor.black)
    pal.setColor(QtGui.QPalette.ColorRole.ToolTipBase, QtGui.QColor(245, 245, 245))
    pal.setColor(QtGui.QPalette.ColorRole.ToolTipText, Qt.GlobalColor.black)
    pal.setColor(QtGui.QPalette.ColorRole.Highlight, QtGui.QColor(120, 170, 230))
    pal.setColor(QtGui.QPalette.ColorRole.HighlightedText, Qt.GlobalColor.white)
    return pal


def _apply_theme_palette(app):
    """Apply the light-gray theme application-wide (used when we own the app)."""
    app.setStyle("Fusion")
    app.setPalette(_theme_palette())
    app.setStyleSheet(_THEME_STYLESHEET)


# Names re-exported to the sibling modules via `from .common import *`
__all__ = [_n for _n in dir() if not _n.startswith('__')]
