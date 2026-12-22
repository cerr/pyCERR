"""
 Orientation of NIfTI imports: loadNiiScan reorients to LPS by default, and
 doses / structures from NIfTI stay aligned with the reoriented scan.
"""
import os

import numpy as np
import SimpleITK as sitk

from cerr import plan_container as pc
from cerr.contour import rasterseg as rs
from cerr.dataclasses import scan as scn
from cerr.dvh import getDVH

currPath = os.path.abspath(__file__)
cerrPath = os.path.join(os.path.dirname(os.path.dirname(currPath)), 'cerr')
dataDir = os.path.join(cerrPath, 'datasets', 'sample_ct', 'dosimetric_model_test_data')
scanFile = os.path.join(dataDir, 'scan.nii')
doseFile = os.path.join(dataDir, 'dose.nii')
maskFile = os.path.join(dataDir, 'mask_(testStr1 U testStr3).nii')

LPS_ORI = [1, 0, 0, 0, 1, 0]


def load_sample(direction=None):
    if direction is None:
        planC = pc.loadNiiScan(scanFile, 'CT SCAN')
    else:
        planC = pc.loadNiiScan(scanFile, 'CT SCAN', direction)
    planC = pc.loadNiiDose(doseFile, 0, planC)
    planC = pc.loadNiiStructure(maskFile, 0, planC)
    return planC


def test_sample_file_is_not_lps():
    # Guards the premise of the tests below: the sample is stored RAS
    img = sitk.ReadImage(scanFile)
    assert sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(img.GetDirection()) == 'RAS'


def test_default_orientation_is_lps():
    planC = load_sample()
    for sInfo in planC.scan[0].scanInfo:
        np.testing.assert_array_equal(sInfo.imageOrientationPatient, LPS_ORI)
    np.testing.assert_array_equal(planC.dose[0].imageOrientationPatient.ravel(), LPS_ORI)


def test_native_orientation_opt_out():
    for optOut in ['', None]:
        planC = pc.loadNiiScan(scanFile, 'CT SCAN', optOut)
        np.testing.assert_array_equal(planC.scan[0].scanInfo[0].imageOrientationPatient,
                                      [-1, 0, 0, 0, -1, 0])


def test_lps_is_native_flipped_in_plane():
    nativeC = load_sample('')
    lpsC = load_sample()
    nativeScan3M = nativeC.scan[0].getScanArray()
    lpsScan3M = lpsC.scan[0].getScanArray()
    np.testing.assert_array_equal(lpsScan3M, nativeScan3M[::-1, ::-1, :])
    np.testing.assert_allclose(lpsC.dose[0].doseArray, nativeC.dose[0].doseArray[::-1, ::-1, :])
    nativeMask3M = rs.getStrMask(0, nativeC)
    lpsMask3M = rs.getStrMask(0, lpsC)
    assert lpsMask3M.sum() > 0
    np.testing.assert_array_equal(lpsMask3M, nativeMask3M[::-1, ::-1, :])


def test_dose_and_structure_aligned_with_lps_scan():
    nativeC = load_sample('')
    lpsC = load_sample()

    # Same voxels: identical HU under the mask, identical DVH
    nativeMask3M = rs.getStrMask(0, nativeC)
    lpsMask3M = rs.getStrMask(0, lpsC)
    np.testing.assert_array_equal(np.sort(lpsC.scan[0].getScanArray()[lpsMask3M]),
                                  np.sort(nativeC.scan[0].getScanArray()[nativeMask3M]))
    nativeDoseV, nativeVolV = getDVH(0, 0, nativeC)[:2]
    lpsDoseV, lpsVolV = getDVH(0, 0, lpsC)[:2]
    np.testing.assert_allclose(np.sort(lpsDoseV), np.sort(nativeDoseV))
    np.testing.assert_allclose(np.sum(lpsVolV), np.sum(nativeVolV))

    # Dose grid coincides with the scan grid in virtual coordinates
    sx, sy, sz = lpsC.scan[0].getScanXYZVals()
    dx, dy, dz = lpsC.dose[0].getDoseXYZVals()
    np.testing.assert_allclose(dx, sx, atol=1e-6)
    np.testing.assert_allclose(dy, sy, atol=1e-6)
    np.testing.assert_allclose(dz, sz, atol=1e-6)


def test_dose_uses_associated_scan(tmp_path):
    # A single-slice scan 0 has no slice order (flipSliceOrderFlag is False), unlike
    # the multi-slice scan the dose belongs to. The dose must follow its own scan.
    img = sitk.ReadImage(scanFile)
    oneSliceFile = str(tmp_path / 'one_slice.nii.gz')
    sitk.WriteImage(img[:, :, 0:1], oneSliceFile)
    planC = pc.loadNiiScan(oneSliceFile, 'CT SCAN')
    planC = pc.loadNiiScan(scanFile, 'CT SCAN', initplanC=planC)
    assert scn.flipSliceOrderFlag(planC.scan[0]) != scn.flipSliceOrderFlag(planC.scan[1])
    planC = pc.loadNiiDose(doseFile, 1, planC)

    refC = load_sample()
    np.testing.assert_allclose(planC.dose[0].doseArray, refC.dose[0].doseArray)
    np.testing.assert_allclose(planC.dose[0].getDoseXYZVals()[2], refC.dose[0].getDoseXYZVals()[2])


def test_4d_nifti_reoriented_per_volume(tmp_path):
    img = sitk.ReadImage(scanFile, sitk.sitkFloat32)
    vol4 = sitk.JoinSeries([img, img * 2])
    vol4File = str(tmp_path / 'scan_4d.nii.gz')
    sitk.WriteImage(vol4, vol4File)

    planC = pc.loadNiiScan(vol4File, 'CT SCAN')
    refC = pc.loadNiiScan(scanFile, 'CT SCAN')
    assert len(planC.scan) == 2
    for s in planC.scan:
        np.testing.assert_array_equal(s.scanInfo[0].imageOrientationPatient, LPS_ORI)
    ref3M = refC.scan[0].getScanArray().astype(float)
    np.testing.assert_allclose(planC.scan[0].getScanArray(), ref3M)
    np.testing.assert_allclose(planC.scan[1].getScanArray(), 2 * ref3M)


def test_4d_label_map_aligned_with_lps_scan(tmp_path):
    # 4-D label maps are resampled onto the scan like 3-D ones
    mask = sitk.ReadImage(maskFile)
    mask4 = sitk.JoinSeries([mask, mask * 2])
    mask4File = str(tmp_path / 'mask_4d.nii.gz')
    sitk.WriteImage(mask4, mask4File)

    planC = pc.loadNiiScan(scanFile, 'CT SCAN')
    planC = pc.loadNiiStructure(maskFile, 0, planC)
    planC = pc.loadNiiStructure(mask4File, 0, planC, {'A': 1, 'B': 2})
    ref3M = rs.getStrMask(0, planC)
    assert ref3M.sum() > 0
    np.testing.assert_array_equal(rs.getStrMask(1, planC), ref3M)
    np.testing.assert_array_equal(rs.getStrMask(2, planC), ref3M)


def _write_ffs_dicom(folder, nSlc=3):
    """A small feet-first CT: rows run toward the patient's right (orientation [-1,0,0,0,1,0])."""
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
    rows, cols = 6, 5
    study, series, frame = generate_uid(), generate_uid(), generate_uid()
    for k in range(nSlc):
        ds = Dataset()
        ds.file_meta = FileMetaDataset()
        ds.file_meta.MediaStorageSOPClassUID = CTImageStorage
        ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, ds.file_meta.MediaStorageSOPInstanceUID
        ds.PatientID = ds.PatientName = "P001"
        ds.StudyDate = ds.SeriesDate = "20200101"
        ds.StudyTime = ds.SeriesTime = "120000"
        ds.Modality, ds.Manufacturer = "CT", "synthetic"
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study, series, frame
        ds.InstanceNumber, ds.PatientPosition = k + 1, "FFS"
        ds.ImageOrientationPatient = [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.ImagePositionPatient = [5.0, -6.0, -2.0 * k]
        ds.PixelSpacing, ds.SliceThickness = [1.0, 1.0], 2.0
        ds.Rows, ds.Columns = rows, cols
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
        ds.RescaleIntercept, ds.RescaleSlope = -1024, 1
        ds.PixelData = (np.arange(rows * cols, dtype="<u2").reshape(rows, cols) + 1000 + 100 * k).tobytes()
        try:
            ds.save_as(os.path.join(folder, f"slice{k}.dcm"), enforce_file_format=True)  # pydicom >= 3
        except TypeError:
            ds.is_little_endian, ds.is_implicit_VR = True, False
            ds.save_as(os.path.join(folder, f"slice{k}.dcm"), write_like_original=False)


def test_ffs_round_trip_keeps_dicom_voxel_order_with_empty_direction(tmp_path):
    """As documented in loadNiiScan and the planC user guide: a feet-first scan written by
    Scan.saveNii comes back voxel-for-voxel with direction='', and with its columns and its
    slice order reversed (same physical positions) with the default 'LPS'. The slice order
    follows the slice normal, row x column, which flips with the row direction."""
    dcmDir = tmp_path / "dcm"
    dcmDir.mkdir()
    _write_ffs_dicom(str(dcmDir))
    dcmC = pc.loadDcmDir(str(dcmDir))
    dcmScan = dcmC.scan[0]
    assert np.allclose(dcmScan.scanInfo[0].imageOrientationPatient, [-1, 0, 0, 0, 1, 0])
    niiFile = str(tmp_path / "ffs.nii.gz")
    dcmScan.saveNii(niiFile)

    kept = pc.loadNiiScan(niiFile, 'CT SCAN', direction='').scan[0]
    assert np.array_equal(kept.scanArray, dcmScan.scanArray)
    assert np.allclose(kept.scanInfo[0].imageOrientationPatient, [-1, 0, 0, 0, 1, 0])

    lps = pc.loadNiiScan(niiFile, 'CT SCAN').scan[0]
    assert np.allclose(lps.scanInfo[0].imageOrientationPatient, LPS_ORI)
    assert np.array_equal(lps.scanArray, dcmScan.scanArray[:, ::-1, ::-1])  # columns and slices reversed
    # Same physical positions: LPS voxel (row 0, last column, last slice) is DICOM's (row 0, column 0, slice 0).
    nRow, nCol, nSlc = lps.scanArray.shape
    pLps = lps.getSitkImage().TransformIndexToPhysicalPoint((nCol - 1, 0, nSlc - 1))
    pDcm = dcmScan.getSitkImage().TransformIndexToPhysicalPoint((0, 0, 0))
    assert np.allclose(pLps, pDcm)


def test_nifti_follows_a_dicom_scan_given_its_orientation(tmp_path):
    """As documented in the planC user guide: passing a DICOM scan's getScanOrientation() as
    direction loads a NIfTI file in that scan's voxel order, whatever order the file was written
    in (here RAS and LPS, as other tools write them)."""
    dcmDir = tmp_path / "dcm"
    dcmDir.mkdir()
    _write_ffs_dicom(str(dcmDir))
    planC = pc.loadDcmDir(str(dcmDir))
    dcmScan = planC.scan[0]
    direction = dcmScan.getScanOrientation()
    assert direction[:2] == "RP"                    # feet-first: rows toward patient right
    for written in ("RAS", "LPS"):
        niiFile = str(tmp_path / f"ffs_{written}.nii.gz")
        sitk.WriteImage(sitk.DICOMOrient(dcmScan.getSitkImage(), written), niiFile)
        planC = pc.loadNiiScan(niiFile, 'CT SCAN', direction=direction, initplanC=planC)
        niiScan = planC.scan[-1]
        assert np.array_equal(niiScan.scanArray, dcmScan.scanArray), written
        assert np.allclose(niiScan.scanInfo[0].imageOrientationPatient,
                           dcmScan.scanInfo[0].imageOrientationPatient), written
        assert np.allclose([si.zValue for si in niiScan.scanInfo],
                           [si.zValue for si in dcmScan.scanInfo]), written


def test_get_scan_orientation_of_a_single_slice(tmp_path):
    """A single slice has no slice order; getScanOrientation still returns a code, and loading a
    NIfTI file with it gives the DICOM rows and columns."""
    dcmDir = tmp_path / "dcm"
    dcmDir.mkdir()
    _write_ffs_dicom(str(dcmDir), nSlc=1)
    planC = pc.loadDcmDir(str(dcmDir))
    dcmScan = planC.scan[0]
    assert len(dcmScan.scanInfo) == 1
    direction = dcmScan.getScanOrientation()
    assert len(direction) == 3 and direction[:2] == "RP"
    niiFile = str(tmp_path / "single_RAS.nii.gz")
    sitk.WriteImage(sitk.DICOMOrient(dcmScan.getSitkImage(), "RAS"), niiFile)
    niiScan = pc.loadNiiScan(niiFile, 'CT SCAN', direction=direction).scan[0]
    assert np.array_equal(niiScan.scanArray, dcmScan.scanArray)
    assert np.allclose(niiScan.scanInfo[0].imageOrientationPatient, dcmScan.scanInfo[0].imageOrientationPatient)
