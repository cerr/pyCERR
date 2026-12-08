"""urOMT result container stored on the plan container.

Mirrors :class:`cerr.dataclasses.imrt.IM` (stored on ``planC.im``): a urOMT run
- both its inputs and its outputs - is kept as a :class:`UROMT` object in the
dynamically-created ``planC.urOMT`` list, so results travel with the planC (and
persist through pickle) instead of living on the viewer.

Fields:

* ``UROMTSetup``    - inputs: model ``settings`` (and ``settingsFile``, the
  JSON they were read from), ``scanNumV`` (time-point scans),
  ``structNum`` (ROI), the resolved ``frameScanNums``, the preprocessed
  concentration frames ``vol``, the ROI ``mask``/``bbox``/``spacing``/``trueSize``.
* ``UROMTResult``   - solver output of :func:`cerr.uromt.solver.solveUROMT`
  (per-interval ``u``, ``r``, ``rho``, ``gamma`` plus grid metadata).
* ``UROMTEulerian`` - :func:`cerr.uromt.analyze.runEULA` output (speed/rate/Peclet/flux maps).
* ``UROMTLagrangian`` - :func:`cerr.uromt.analyze.runGLAD` output (pathlines, speed/Peclet lines).
* ``UROMTUID``      - unique id.
"""

from dataclasses import dataclass, field

from cerr.utils import uid


def get_empty_dict():
    """Default factory for dict fields: a new empty dict.

    Returns:
        dict: A new empty dict.
    """
    return {}


@dataclass
class UROMT:
    """One urOMT run: an element of ``planC.urOMT`` (see :func:`getUROMTList`).

    Built by :func:`buildFromConfig` from the solver's settings and results.

    Attributes:
        UROMTSetup (dict): Inputs: model settings and the preprocessed data the solver used.
        UROMTResult (dict): Output of :func:`cerr.uromt.solver.solveUROMT`.
        UROMTEulerian (dict): Output of :func:`cerr.uromt.analyze.runEULA`: speed, rate,
            Peclet and flux maps.
        UROMTLagrangian (dict): Output of :func:`cerr.uromt.analyze.runGLAD`: pathlines and
            speed / Peclet along them.
        UROMTUID (str): Unique identifier of the run.
    """
    UROMTSetup: dict = field(default_factory=get_empty_dict)
    UROMTResult: dict = field(default_factory=get_empty_dict)
    UROMTEulerian: dict = field(default_factory=get_empty_dict)
    UROMTLagrangian: dict = field(default_factory=get_empty_dict)
    UROMTUID: str = ""


def getUROMTList(planC):
    """Return ``planC.urOMT`` (the list of :class:`UROMT` runs), creating it if
    the plan container does not have one yet (PlanC has no native ``urOMT``
    attribute, exactly like ``planC.im``).

    Args:
        planC (cerr.plan_container.PlanC): pyCERR's plan container object.

    Returns:
        list[UROMT]: ``planC.urOMT`` (an empty list if it did not exist).
    """
    if not hasattr(planC, "urOMT") or planC.urOMT is None:
        planC.urOMT = []
    return planC.urOMT


def buildFromConfig(cfg, result, Eul=None, Lag=None):
    """Assemble a :class:`UROMT` object from a solved config + result dicts.

    Stores the inputs to the solver (settings + the preprocessed concentration
    frames and ROI geometry from ``cfg``) alongside the outputs.

    Args:
        cfg: Solver configuration object (attributes such as settings, scanNumV, structNum,
            vol, mask, bbox, spacing are read when present).
        result (dict): Solver output.
        Eul (dict): [optional] Eulerian post-processing results.
        Lag (dict): [optional] Lagrangian post-processing results.

    Returns:
        UROMT: A new object with a fresh UROMTUID.
    """
    setup = dict(
        settings=getattr(cfg, "settings", {}),
        settingsFile=getattr(cfg, "settingsFile", None),
        scanNumV=list(getattr(cfg, "scanNumV", []) or []),
        structNum=getattr(cfg, "structNum", None),
        frameScanNums=list(getattr(cfg, "frameScanNums", []) or []),
        vol=getattr(cfg, "vol", []),
        mask=getattr(cfg, "mask", None),
        bbox=getattr(cfg, "bbox", None),
        spacing=getattr(cfg, "spacing", None),
        trueSize=getattr(cfg, "trueSize", None),
        chi=getattr(cfg, "chi", None),
    )
    return UROMT(UROMTSetup=setup, UROMTResult=result,
                 UROMTEulerian=Eul or {}, UROMTLagrangian=Lag or {},
                 UROMTUID=uid.createUID("UROMT"))


def saveUROMTToPlan(planC, uromtObj, index=None):
    """Store ``uromtObj`` on ``planC.urOMT``; append when ``index`` is None,
    else overwrite.

    Args:
        planC (cerr.plan_container.PlanC): pyCERR's plan container object.
        uromtObj (UROMT): Object to store.
        index (int): [optional] Position to overwrite; None (or past the end) appends.

    Returns:
        int: The 0-based index where it was stored.
    """
    lst = getUROMTList(planC)
    if index is None or index >= len(lst):
        lst.append(uromtObj)
        return len(lst) - 1
    lst[index] = uromtObj
    return index
