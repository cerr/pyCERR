"""Single-point contours at the edge of the image load without an IndexError.

Treatment planning systems often add localisation points (e.g. a "Loc ROI") as one-point contours. A point within the
outer half pixel of the last row or column rounds to an index one past the end of the mask, and generateRastersegs
used to fail on it, so the whole RTSTRUCT could not be loaded.
"""
import numpy as np
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, RTStructureSetStorage, generate_uid

from cerr import plan_container as pc
from cerr.contour import rasterseg as rs

ROWS, COLUMNS, SLICES = 12, 10, 3
SPACING, DZ = [1.0, 1.0], 2.0  # mm
ORIGIN = np.array([-5.0, -6.0, 0.0])  # centre of the first pixel, mm

# One-point contours, as (row, column) in pixel units from the first pixel centre. Rows run along y, columns along x.
EDGE_POINTS = {
    "LAST_ROW": (ROWS - 1 + 0.7, 4.0),
    "LAST_COLUMN": (5.0, COLUMNS - 1 + 0.7),
    "LAST_CORNER": (ROWS - 1 + 0.6, COLUMNS - 1 + 0.6),
    "FIRST_CORNER": (-0.6, -0.6),
}
EXPECTED_VOXEL = {"LAST_ROW": (ROWS - 1, 4), "LAST_COLUMN": (5, COLUMNS - 1),
                  "LAST_CORNER": (ROWS - 1, COLUMNS - 1), "FIRST_CORNER": (0, 0)}


def new_file(sop_class):
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.MediaStorageSOPClassUID = sop_class
    ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.SOPClassUID, ds.SOPInstanceUID = sop_class, ds.file_meta.MediaStorageSOPInstanceUID
    ds.PatientID, ds.PatientName, ds.PatientBirthDate, ds.PatientSex = "P001", "P001", "", "O"
    ds.StudyDate = ds.SeriesDate = "20200101"
    ds.StudyTime = ds.SeriesTime = "120000"
    ds.Manufacturer, ds.StudyID = "synthetic", "1"
    return ds


def save(ds, path):
    """Write a standard DICOM file (preamble and file meta) with pydicom 2.x or 3.x."""
    try:
        ds.save_as(path, enforce_file_format=True)  # pydicom >= 3.0
    except TypeError:  # pydicom 2.x has no enforce_file_format
        ds.is_little_endian, ds.is_implicit_VR = True, False
        ds.save_as(path, write_like_original=False)


def write_case(folder):
    study, series, frame = generate_uid(), generate_uid(), generate_uid()
    sops = []
    for k in range(SLICES):
        ds = new_file(CTImageStorage)
        ds.Modality, ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = "CT", study, series, frame
        ds.InstanceNumber, ds.ImageType, ds.PatientPosition = k + 1, ["ORIGINAL", "PRIMARY", "AXIAL"], "HFS"
        ds.ImagePositionPatient = [float(v) for v in ORIGIN + [0, 0, k * DZ]]
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.PixelSpacing, ds.SliceThickness = SPACING, DZ
        ds.Rows, ds.Columns = ROWS, COLUMNS
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
        ds.RescaleIntercept, ds.RescaleSlope = -1024, 1
        ds.PixelData = np.full((ROWS, COLUMNS), 1024, dtype="<u2").tobytes()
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
    rois, contours, observations = [], [], []
    for number, (name, (r, c)) in enumerate(EDGE_POINTS.items(), start=1):
        roi = Dataset()
        roi.ROINumber, roi.ROIName, roi.ReferencedFrameOfReferenceUID = number, name, frame
        roi.ROIGenerationAlgorithm = "MANUAL"
        contour = Dataset()
        contour.ContourImageSequence = [image_ref(sops[1])]
        contour.ContourGeometricType, contour.NumberOfContourPoints = "POINT", 1
        point = ORIGIN + [c * SPACING[1], r * SPACING[0], DZ]  # x along columns, y along rows, middle slice
        contour.ContourData = [float(v) for v in point]
        item = Dataset()
        item.ReferencedROINumber, item.ROIDisplayColor, item.ContourSequence = number, [200, 50, 30], [contour]
        observation = Dataset()
        observation.ObservationNumber, observation.ReferencedROINumber = number, number
        observation.RTROIInterpretedType = "MARKER"
        rois.append(roi)
        contours.append(item)
        observations.append(observation)
    ds.StructureSetROISequence, ds.ROIContourSequence, ds.RTROIObservationsSequence = rois, contours, observations
    save(ds, folder / "rtstruct.dcm")


@pytest.fixture(scope="module")
def planC(tmp_path_factory):
    folder = tmp_path_factory.mktemp("edge_points")
    write_case(folder)
    return pc.loadDcmDir(str(folder))


def test_rtstruct_with_edge_points_loads(planC):
    names = [s.structureName for s in planC.structure]
    assert sorted(names) == sorted(EDGE_POINTS)


@pytest.mark.parametrize("name", list(EDGE_POINTS))
def test_edge_point_marks_the_nearest_edge_voxel(planC, name):
    num = [s.structureName for s in planC.structure].index(name)
    segM = rs.generateRastersegs(planC.structure[num], planC)
    assert segM.shape[0] == 1
    # columns: z, y, x_start, x_stop, dx, slice, row, col_start, col_stop, thickness (0-based indices)
    row, col_start, col_stop = (int(v) for v in segM[0, 6:9])
    assert (row, col_start) == EXPECTED_VOXEL[name]
    assert col_stop == col_start
