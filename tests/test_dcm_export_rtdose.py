"""Round-trip test for RTDOSE DICOM export (``cerr.dcm_export.rtdose_iod``).

A dose built in Python with ``importDoseArray`` is exported with its CT and
reloaded; the dose must come back associated with the CT and with the same
values. Also covers a dose whose ``frameOfReferenceUID`` is empty (as doses
made before ``importDoseArray`` recorded it are): the exporter takes the
associated scan's frame of reference. Fully offline using the bundled phantom.
"""
import os

import numpy as np
import pytest

from cerr import datasets
from cerr import plan_container as pc
from cerr.dcm_export import rtdose_iod, scan_iod

phantom_dir = os.path.join(os.path.dirname(datasets.__file__),
                           'radiomics_phantom_dicom', 'pat_1')


@pytest.mark.parametrize('clearFOR', [False, True])
def test_rtdose_export_import_roundtrip(tmp_path, clearFOR):
    planC = pc.loadDcmDir(phantom_dir)
    xV, yV, zV = planC.scan[0].getScanXYZVals()
    nR, nC, nS = planC.scan[0].getScanArray().shape
    dose3M = np.add.outer(np.add.outer(np.linspace(0, 10, nR),
                                       np.linspace(0, 20, nC)),
                          np.linspace(0, 30, nS))
    planC = pc.importDoseArray(dose3M, xV, yV, zV, planC, 0)
    doseObj = planC.dose[-1]
    doseObj.doseUnits = 'GRAYS'
    assert doseObj.frameOfReferenceUID == \
        planC.scan[0].scanInfo[0].frameOfReferenceUID
    if clearFOR:
        doseObj.frameOfReferenceUID = ''

    scan_iod.create(0, str(tmp_path), planC)
    rtdose_iod.create(len(planC.dose) - 1, os.path.join(str(tmp_path), 'RD.dcm'),
                      planC)

    planC2 = pc.loadDcmDir(str(tmp_path))
    assert len(planC2.dose) == 1
    assert planC2.dose[0].assocScanUID == planC2.scan[0].scanUID
    np.testing.assert_allclose(planC2.dose[0].doseArray, dose3M, atol=1e-6)
