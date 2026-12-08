"""CERR's ``planC.IM`` container for IMRT plans, kept for compatibility (see :class:`IM`).
"""
from dataclasses import dataclass, field
import numpy as np
import os
from pydicom import dcmread
from cerr.dataclasses import scan as scn
from cerr.utils import uid
import json

def get_empty_list():
    """Default factory for list fields: a new empty list.

    Returns:
        list: A new empty list.
    """
    return []
def get_empty_np_array():
    """Default factory for array fields: a new empty (0, 0, 0) array.

    Returns:
        np.ndarray: A new empty (0, 0, 0) array.
    """
    return np.empty((0,0,0))

@dataclass
class IM:
    """Container for an IMRT plan in CERR's ``planC.IM`` layout.

    Kept for compatibility with CERR. pyCERR's IMRT planning module stores its plans in
    ``planC.im`` as :class:`cerr.imrtp.imrtp_problem.IMRTProblem` objects instead.

    Attributes:
        IMSetup (dict): Plan setup.
        IMDosimetry (dict): Dose-calculation results.
        IMUID (str): Unique identifier.
    """
    IMSetup: dict = field(default_factory=list)
    IMDosimetry: dict = field(default_factory=list)
    IMUID: str = ""
