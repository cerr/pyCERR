"""DICOM PixelSpacing is [between rows (y), between columns (x)].

With square pixels a swap of the two values cannot be seen, so these tests use a synthetic course with non-square pixels
and a non-square image (24 rows, 40 columns), in-plane rotated and not: a CT, an RTSTRUCT with a rectangle whose voxels
are known exactly, and an RTDOSE on its own grid. SimpleITK reads the same files as the reference. The last test uses
a real file with non-square pixels: a GE CT localizer from pydicom's own test data (no download).
"""
import os
import shutil

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk
from pydicom.data import DATA_ROOT
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, RTDoseStorage, RTStructureSetStorage, generate_uid

from cerr import plan_container as pc
from cerr.dataclasses import dose as dose_module
from cerr.dcm_export import rtdose_iod, scan_iod

ROWS, COLUMNS, SLICES = 24, 40, 8
SPACING = [1.5, 0.8]  # mm between rows, between columns
DZ = 2.5
ORIGIN = np.array([-20.0, -30.0, 10.0])
# The rectangle's voxels: columns 11-25, rows 6-15, slices 2-5
RECT_COLS, RECT_ROWS, RECT_SLICES = (10.5, 25.5), (5.5, 15.5), range(2, 6)
DOSE_ROWS, DOSE_COLUMNS, DOSE_FRAMES = 10, 16, 4
DOSE_SPACING = [3.0, 2.0]
DOSE_SCALE = 0.001


def axes(rotation):
    t = np.radians(rotation)
    return np.array([np.cos(t), np.sin(t), 0.0]), np.array([-np.sin(t), np.cos(t), 0.0])


def new_file(sop_class):
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.MediaStorageSOPClassUID = sop_class
    ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.SOPClassUID, ds.SOPInstanceUID = sop_class, ds.file_meta.MediaStorageSOPInstanceUID
    ds.PatientID, ds.PatientName, ds.PatientBirthDate, ds.PatientSex = "P001", "P001", "", "O"
    ds.StudyDate = ds.SeriesDate = ds.ContentDate = "20200101"
    ds.StudyTime = ds.SeriesTime = ds.ContentTime = "120000"
    ds.Manufacturer, ds.StudyID = "synthetic", "1"
    return ds


def save(ds, path):
    """Write a standard DICOM file (preamble and file meta) with pydicom 2.x or 3.x."""
    try:
        ds.save_as(path, enforce_file_format=True)  # pydicom >= 3.0
    except TypeError:  # pydicom 2.x has no enforce_file_format
        ds.is_little_endian, ds.is_implicit_VR = True, False
        ds.save_as(path, write_like_original=False)


def hu_volume():
    k, r, c = np.indices((SLICES, ROWS, COLUMNS))
    return 10 * k + r + 2 * c - 100


def dose_cube():
    f, r, c = np.indices((DOSE_FRAMES, DOSE_ROWS, DOSE_COLUMNS))
    return 1.0 + 0.5 * f + 0.01 * r + 0.02 * c


def write_course(folder, rotation):
    row, col = axes(rotation)
    study, series, frame = generate_uid(), generate_uid(), generate_uid()
    sops = []
    for k, plane in enumerate(hu_volume()):
        ds = new_file(CTImageStorage)
        ds.Modality, ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = "CT", study, series, frame
        ds.InstanceNumber, ds.ImageType, ds.PatientPosition = k + 1, ["ORIGINAL", "PRIMARY", "AXIAL"], "HFS"
        ds.ImagePositionPatient = [float(v) for v in ORIGIN + [0, 0, k * DZ]]
        ds.ImageOrientationPatient = [float(v) for v in (*row, *col)]
        ds.PixelSpacing, ds.SliceThickness = SPACING, DZ
        ds.Rows, ds.Columns = ROWS, COLUMNS
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
        ds.RescaleIntercept, ds.RescaleSlope = -1024, 1
        ds.PixelData = (plane + 1024).astype("<u2").tobytes()
        (folder / "ct").mkdir(exist_ok=True)
        save(ds, folder / "ct" / f"slice{k:02d}.dcm")
        sops.append(ds.SOPInstanceUID)

    def image_ref(sop):
        item = Dataset()
        item.ReferencedSOPClassUID, item.ReferencedSOPInstanceUID = CTImageStorage, sop
        return item

    ds = new_file(RTStructureSetStorage)
    ds.Modality, ds.StudyInstanceUID, ds.SeriesInstanceUID = "RTSTRUCT", study, generate_uid()
    ds.StructureSetLabel, ds.StructureSetName = "synthetic", "synthetic"
    ds.StructureSetDate, ds.StructureSetTime = "20200101", "120000"
    series_item = Dataset()
    series_item.SeriesInstanceUID, series_item.ContourImageSequence = series, [image_ref(s) for s in sops]
    study_item = Dataset()
    study_item.ReferencedSOPClassUID, study_item.ReferencedSOPInstanceUID = "1.2.840.10008.3.1.2.3.1", study
    study_item.RTReferencedSeriesSequence = [series_item]
    frame_item = Dataset()
    frame_item.FrameOfReferenceUID, frame_item.RTReferencedStudySequence = frame, [study_item]
    ds.ReferencedFrameOfReferenceSequence = [frame_item]
    roi = Dataset()
    roi.ROINumber, roi.ROIName, roi.ReferencedFrameOfReferenceUID, roi.ROIGenerationAlgorithm = 1, "RECT", frame, "MANUAL"
    item = Dataset()
    item.ReferencedROINumber, item.ROIDisplayColor, item.ContourSequence = 1, [200, 50, 30], []
    corners = [(RECT_COLS[a], RECT_ROWS[b]) for a, b in [(0, 0), (1, 0), (1, 1), (0, 1)]]
    for k in RECT_SLICES:
        points = [ORIGIN + [0, 0, k * DZ] + c * SPACING[1] * row + r * SPACING[0] * col for c, r in corners]
        contour = Dataset()
        contour.ContourImageSequence = [image_ref(sops[k])]
        contour.ContourGeometricType, contour.NumberOfContourPoints = "CLOSED_PLANAR", len(points)
        contour.ContourData = [float(v) for p in points for v in p]
        item.ContourSequence.append(contour)
    observation = Dataset()
    observation.ObservationNumber, observation.ReferencedROINumber, observation.RTROIInterpretedType = 1, 1, "ORGAN"
    ds.StructureSetROISequence, ds.ROIContourSequence, ds.RTROIObservationsSequence = [roi], [item], [observation]
    save(ds, folder / "rtstruct.dcm")

    ds = new_file(RTDoseStorage)
    ds.Modality, ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = "RTDOSE", study, generate_uid(), frame
    ds.DoseUnits, ds.DoseType, ds.DoseSummationType = "GY", "PHYSICAL", "PLAN"
    ds.ImageOrientationPatient = [float(v) for v in (*row, *col)]
    ds.ImagePositionPatient = [float(v) for v in ORIGIN + [0, 0, 2 * DZ] + 3.0 * row + 2.0 * col]
    ds.PixelSpacing = DOSE_SPACING
    ds.NumberOfFrames, ds.Rows, ds.Columns = DOSE_FRAMES, DOSE_ROWS, DOSE_COLUMNS
    ds.FrameIncrementPointer = 0x3004000C
    ds.GridFrameOffsetVector = [float(v) for v in np.arange(DOSE_FRAMES) * 4.0]
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit, ds.PixelRepresentation = 15, 0
    ds.DoseGridScaling = DOSE_SCALE
    ds.PixelData = np.round(dose_cube() / DOSE_SCALE).astype("<u2").tobytes()
    save(ds, folder / "rtdose.dcm")


def read_series(folder):
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(reader.GetGDCMSeriesFileNames(str(folder)))
    return reader.Execute()


def assert_same_grid(got, want):
    assert got.GetSize() == want.GetSize()
    for name in ("Spacing", "Origin", "Direction"):
        assert np.allclose(getattr(got, f"Get{name}")(), getattr(want, f"Get{name}")(), atol=1e-4), name


@pytest.fixture(scope="module", params=[0.0, 30.0], ids=["axis_aligned", "rotated"])
def course(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp("spacing")
    write_course(folder, request.param)
    return folder, pc.loadDcmDir(str(folder))


def test_scan_grid_and_voxels_match_the_dicom_headers(course):
    folder, planC = course
    want = read_series(folder / "ct")
    assert want.GetSpacing()[:2] == (SPACING[1], SPACING[0])  # the reference itself: (x, y)
    got = planC.scan[0].getSitkImage()
    assert_same_grid(got, want)
    assert np.array_equal(sitk.GetArrayFromImage(got), sitk.GetArrayFromImage(want))


def test_grid_units_are_row_then_column_spacing(course):
    info = course[1].scan[0].scanInfo[0]
    assert (info.grid1Units, info.grid2Units) == pytest.approx((SPACING[0] / 10, SPACING[1] / 10))


def test_scan_transform_places_each_voxel_where_the_headers_say(course):
    folder, planC = course
    want = read_series(folder / "ct")
    index = (7, 11, 0)  # column, row, slice
    got = planC.scan[0].Image2PhysicalTransM @ np.array([*index, 1.0])
    assert np.allclose(got[:3] * 10, want.TransformIndexToPhysicalPoint(index), atol=1e-4)


def test_structure_mask_is_on_the_scan_with_the_expected_voxels(course):
    folder, planC = course
    want = read_series(folder / "ct")
    mask = planC.structure[0].getSitkImage(planC)
    assert_same_grid(mask, want)
    expected = np.zeros((SLICES, ROWS, COLUMNS), dtype=bool)
    expected[RECT_SLICES.start : RECT_SLICES.stop, 6:16, 11:26] = True
    assert np.array_equal(sitk.GetArrayFromImage(mask).astype(bool), expected)


def test_dose_grid_and_values_match_the_dicom_headers(course):
    folder, planC = course
    ds = pydicom.dcmread(folder / "rtdose.dcm")
    got = planC.dose[0].getSitkImage()
    assert got.GetSize() == (DOSE_COLUMNS, DOSE_ROWS, DOSE_FRAMES)
    assert np.allclose(got.GetSpacing(), (DOSE_SPACING[1], DOSE_SPACING[0], 4.0), atol=1e-4)
    assert np.allclose(got.GetOrigin(), [float(v) for v in ds.ImagePositionPatient], atol=1e-4)
    assert np.allclose(sitk.GetArrayFromImage(got), dose_cube(), atol=1e-3)


def test_dose_transform_places_each_voxel_where_the_headers_say(course):
    folder, planC = course
    ds = pydicom.dcmread(folder / "rtdose.dcm")
    row, col = np.array(ds.ImageOrientationPatient[:3], float), np.array(ds.ImageOrientationPatient[3:], float)
    c, r = 5, 3
    want = np.array(ds.ImagePositionPatient, float) + c * DOSE_SPACING[1] * row + r * DOSE_SPACING[0] * col
    got = planC.dose[0].Image2PhysicalTransM @ np.array([c, r, 0, 1.0])
    assert np.allclose(got[:3] * 10, want, atol=1e-4)


def test_exported_scan_has_row_then_column_spacing(course, tmp_path):
    _, planC = course
    scan_iod.create(0, str(tmp_path), planC)
    exported = pydicom.dcmread(next(tmp_path.rglob("*.dcm")), stop_before_pixels=True)
    assert [float(v) for v in exported.PixelSpacing] == pytest.approx(SPACING)


def test_exported_dose_has_row_then_column_spacing(course, tmp_path):
    _, planC = course
    path = tmp_path / "dose.dcm"
    rtdose_iod.create(0, str(path), planC)
    exported = pydicom.dcmread(path, stop_before_pixels=True)
    assert [float(v) for v in exported.PixelSpacing] == pytest.approx(DOSE_SPACING)


def test_scan_info_dictionary_round_trip_keeps_the_order(course):
    info = course[1].scan[0].getDcmScanInfo()[0]
    assert np.allclose(info["PixelSpacing"], [SPACING[0] / 10, SPACING[1] / 10])


def test_dose_from_nifti_keeps_x_and_y_spacing(course, tmp_path):
    _, planC = course
    image = sitk.GetImageFromArray(dose_cube().astype(np.float32))
    image.SetSpacing((DOSE_SPACING[1], DOSE_SPACING[0], 4.0))
    image.SetDirection(planC.scan[0].getSitkImage().GetDirection())  # lined up with the scan
    path = tmp_path / "dose.nii.gz"
    sitk.WriteImage(image, str(path))
    imported = dose_module.importNii([str(path)], 0, planC).dose[-1]
    assert imported.horizontalGridInterval == pytest.approx(DOSE_SPACING[1] / 10)
    assert imported.verticalGridInterval == pytest.approx(-DOSE_SPACING[0] / 10)


@pytest.mark.parametrize("name", ["6293", "6924"])
def test_public_ct_with_non_square_pixels(name, tmp_path):
    source = os.path.join(DATA_ROOT, "test_files", "dicomdirtests", "98892001", "CT2N", name)
    ds = pydicom.dcmread(source)
    assert float(ds.PixelSpacing[0]) != float(ds.PixelSpacing[1])
    shutil.copy(source, tmp_path)
    scan = pc.loadDcmDir(str(tmp_path)).scan[0]

    row, col = np.array(ds.ImageOrientationPatient[:3], float), np.array(ds.ImageOrientationPatient[3:], float)
    c, r = ds.Columns - 1, ds.Rows - 1
    # the DICOM standard's position formula (PS3.3 C.7.6.2.1.1), and SimpleITK on the same file
    want = np.array(ds.ImagePositionPatient, float) + c * float(ds.PixelSpacing[1]) * row + r * float(ds.PixelSpacing[0]) * col
    assert np.allclose(sitk.ReadImage(source).TransformIndexToPhysicalPoint((c, r, 0)), want, atol=1e-3)
    assert np.allclose((scan.Image2PhysicalTransM @ np.array([c, r, 0, 1.0]))[:3] * 10, want, atol=1e-3)
