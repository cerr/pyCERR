"""Figures for docs/user_guide/viewers.rst (the desktop figure needs the ``viewer`` extra)."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from scipy.ndimage import gaussian_filter    # noqa: E402

from common import IMG_DIR, loadPhantom      # noqa: E402
from cerr import plan_container as pc        # noqa: E402
from cerr.contour import rasterseg as rs     # noqa: E402
from cerr.viewer import pycerr_nbviewer      # noqa: E402

planC = loadPhantom()
xV, yV, zV = planC.scan[0].getScanXYZVals()
dose3M = 60 * gaussian_filter(rs.getStrMask(0, planC).astype(float), 4)
planC = pc.importDoseArray(dose3M, xV, yV, zV, planC, 0)
planC.dose[0].fractionGroupID = "GTV boost"

# Desktop viewer: default layout, dose colorwash, centred on the GTV.
from cerr.viewer.pycerr_gui import capture   # noqa: E402


def prep(v):
    v.set_window_level(40, 400)
    v.set_dose(0)
    v.set_dose_alpha(0.4)
    v.goto_structure(0)


capture(planC, os.path.join(IMG_DIR, "viewer_desktop.png"), target="window",
        setup=prep, size=(1400, 860))

# Notebook viewer: the same plan.
viewer = pycerr_nbviewer.NbViewer(planC, scanNum=0, autoDisplay=False)
viewer.set_window_level(40, 400)
viewer.set_dose(0)
viewer.set_dose_alpha(0.4)
viewer.goto_structure(0)
viewer.save_screenshot(os.path.join(IMG_DIR, "viewer_notebook.png"), dpi=80)
