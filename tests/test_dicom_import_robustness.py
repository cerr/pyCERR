"""Regression tests for DICOM import robustness (cerr.plan_container.loadDcmDir).

Covers these fixes:

* **single-slice scans** load without the "index 1 is out of bounds" crash and
  get finite coordinate transforms (spacing derived from the slice thickness);
* **duplicate objects are skipped** on re-import (by stable DICOM UID), with a
  warning, instead of corrupting associations;
* importing a **list of files** brings in only those files (e.g. a single
  RTSTRUCT) rather than their whole folder;
* the header table's **PatientID column holds PatientID** (0010,0020), not a
  second copy of PatientName;
* a **path that does not exist raises** FileNotFoundError instead of returning
  an empty PlanC;
* a **single-slice scan** has its real slice thickness and converts to
  SimpleITK (`getSitkImage`, also for a mask), and `getScanSpacing` gives a dz;
* a **series with several orientations** (a localizer) becomes one scan per
  orientation instead of raising a singular matrix, while tiny differences
  between the orientation values of one volume do not split it.

Uses the bundled radiomics phantom (CT + RTSTRUCT); no network.
"""
import glob
import os
import shutil
import tempfile
import warnings

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk
from pydicom.data import DATA_ROOT

from cerr import datasets
from cerr import plan_container as pc
from cerr.dataclasses import structure

phantom_dir = os.path.join(os.path.dirname(datasets.__file__),
                           'radiomics_phantom_dicom', 'pat_1')


def _classify():
    """Split the phantom files into (scan files, RTSTRUCT files) by Modality."""
    scanFiles, rtFiles = [], []
    for f in glob.glob(os.path.join(phantom_dir, '*')):
        if not os.path.isfile(f):
            continue
        try:
            mod = pydicom.dcmread(f, stop_before_pixels=True,
                                  force=True).Modality
        except Exception:        # noqa: BLE001 - not a readable DICOM
            continue
        if mod in ('CT', 'MR', 'PT', 'NM'):
            scanFiles.append(f)
        elif mod in ('RTSTRUCT', 'SEG'):
            rtFiles.append(f)
    return scanFiles, rtFiles


def test_single_slice_scan_loads():
    scanFiles, _ = _classify()
    assert scanFiles, 'phantom should contain scan slices'
    tmp = tempfile.mkdtemp()
    try:
        shutil.copy(scanFiles[0], tmp)          # one slice in its own folder
        planC = pc.loadDcmDir(tmp)
        assert len(planC.scan) == 1
        assert int(planC.scan[0].getScanSize()[2]) == 1
        # transforms are finite (single-slice spacing from slice thickness)
        assert np.all(np.isfinite(planC.scan[0].Image2VirtualPhysicalTransM))
        assert np.all(np.isfinite(planC.scan[0].Image2PhysicalTransM))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_duplicate_reimport_is_skipped():
    planC = pc.loadDcmDir(phantom_dir)
    n0 = (len(planC.scan), len(planC.structure))
    assert n0[0] >= 1 and n0[1] >= 1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        planC = pc.loadDcmDir(phantom_dir, initplanC=planC)
    # nothing duplicated
    assert (len(planC.scan), len(planC.structure)) == n0
    msgs = [str(w.message) for w in caught
            if 'already exists in planC' in str(w.message)]
    assert any(m.startswith('Scan') for m in msgs)
    assert any(m.startswith('Structure') for m in msgs)


def test_import_only_listed_files_no_extra_scans():
    scanFiles, rtFiles = _classify()
    assert rtFiles, 'phantom should contain an RTSTRUCT'
    tmp = tempfile.mkdtemp()
    try:
        for f in scanFiles:
            shutil.copy(f, tmp)
        planC = pc.loadDcmDir(tmp)              # scan only
        nScan, nStruct = len(planC.scan), len(planC.structure)
        assert nScan >= 1
        # import ONLY the RTSTRUCT file(s): must add the structure but pull in
        # no extra scan series (the file-list path, not the whole folder).
        planC = pc.loadDcmDir(rtFiles, initplanC=planC)
        assert len(planC.scan) == nScan
        assert len(planC.structure) > nStruct
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_parse_header_reads_patient_id():
    scanFiles, _ = _classify()
    tmp = tempfile.mkdtemp()
    try:
        # the phantom's PatientName and PatientID are the same string, so
        # rewrite one slice with values that differ
        ds = pydicom.dcmread(scanFiles[0])
        ds.PatientName = 'Doe^Jane'
        ds.PatientID = 'MRN-0042'
        ds.save_as(os.path.join(tmp, 'slice.dcm'))
        df = pc.parseDcmHeader([os.path.join(tmp, 'slice.dcm')])
        assert df.loc[0, 'PatientName'] == 'Doe^Jane'
        assert df.loc[0, 'PatientID'] == 'MRN-0042'
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_missing_path_raises():
    import pytest
    missing = os.path.join(tempfile.gettempdir(), 'pycerr_no_such_dicom_dir')
    assert not os.path.exists(missing)
    with pytest.raises(FileNotFoundError, match='pycerr_no_such_dicom_dir'):
        pc.loadDcmDir(missing)
    # one bad entry in a list is reported too
    with pytest.raises(FileNotFoundError, match='pycerr_no_such_dicom_dir'):
        pc.loadDcmDir([phantom_dir, missing])
    # an existing but empty directory is not an error
    tmp = tempfile.mkdtemp()
    try:
        assert len(pc.loadDcmDir(tmp).scan) == 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# A real localizer: two slices of one series in different orientations, slice thickness 650.18 mm (pydicom's test data)
LOCALIZER_DIR = os.path.join(DATA_ROOT, 'test_files', 'dicomdirtests', '98892001', 'CT2N')


def test_single_slice_scan_converts_to_sitk_with_its_slice_thickness(tmp_path):
    source = os.path.join(LOCALIZER_DIR, '6293')
    shutil.copy(source, tmp_path)
    scan = pc.loadDcmDir(str(tmp_path)).scan[0]
    thickness = float(pydicom.dcmread(source, stop_before_pixels=True).SliceThickness)
    image = scan.getSitkImage()
    assert image.GetSize()[2] == 1
    assert image.GetSpacing()[2] == pytest.approx(thickness)
    assert scan.getScanSpacing()[2] == pytest.approx(thickness / 10)
    assert np.array_equal(sitk.GetArrayFromImage(image)[0], scan.getScanArray()[:, :, 0])


def test_single_slice_mask_converts_to_sitk(tmp_path):
    source = os.path.join(LOCALIZER_DIR, '6293')
    shutil.copy(source, tmp_path)
    planC = pc.loadDcmDir(str(tmp_path))
    scanImage = planC.scan[0].getSitkImage()
    mask3M = np.zeros(planC.scan[0].getScanSize().astype(int), dtype=bool)
    mask3M[2:5, 3:7, 0] = True
    maskImage = structure.createSitkImage(mask3M, 0, planC)
    assert maskImage.GetSize() == scanImage.GetSize()
    assert maskImage.GetSpacing() == pytest.approx(scanImage.GetSpacing())
    assert sitk.GetArrayFromImage(maskImage).sum() == mask3M.sum()


def test_series_with_two_orientations_becomes_two_scans():
    planC = pc.loadDcmDir(LOCALIZER_DIR)
    assert len(planC.scan) == 2
    assert len({s.scanUID for s in planC.scan}) == 2
    for scan in planC.scan:
        assert int(scan.getScanSize()[2]) == 1
        assert np.isfinite(scan.cerrToDcmTransM).all()
    orientations = {tuple(s.scanInfo[0].imageOrientationPatient) for s in planC.scan}
    assert len(orientations) == 2


def test_tiny_orientation_differences_keep_one_scan(tmp_path):
    """Rounded text values can differ by a hair within one volume, also across a rounding boundary."""
    scanFiles, _ = _classify()
    for n, f in enumerate(scanFiles):
        ds = pydicom.dcmread(f)
        ds.ImageOrientationPatient = [float(v) + (n % 2) * 1e-5 for v in ds.ImageOrientationPatient]
        ds.save_as(tmp_path / f'{n}.dcm')
    planC = pc.loadDcmDir(str(tmp_path))
    assert len(planC.scan) == 1
    assert int(planC.scan[0].getScanSize()[2]) == len(scanFiles)
