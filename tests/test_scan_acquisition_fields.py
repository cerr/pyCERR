"""CT acquisition settings and patient position are kept in scanInfo.

Radiomics reporting (IBSI, CLEAR) asks for the reconstruction kernel, kVp, tube current, exposure, CTDIvol and
pitch, and they are the usual covariates for harmonisation. These tests import synthetic CT series (classic
single-frame and enhanced multi-frame), check the values per slice, that they survive an H5 save and reload,
that patientPosition reaches exported DICOM, and that missing tags leave the defaults.
"""
import math

import numpy as np
import pydicom
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import CTImageStorage, EnhancedCTImageStorage, ExplicitVRLittleEndian, generate_uid

from cerr import plan_container as pc
from cerr.dcm_export import scan_iod

ROWS, COLUMNS, SLICES = 16, 20, 4
SPACING, DZ = [0.9, 0.9], 2.0
TUBE_CURRENTS = [180.0, 210.0, 240.0, 200.0]  # mA per slice, as with dose modulation
CTDI = [9.5, 10.5, 11.5, 10.0]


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
    ds.Manufacturer, ds.StudyID, ds.Modality = "synthetic", "1", "CT"
    ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = generate_uid(), generate_uid(), generate_uid()
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.Rows, ds.Columns = ROWS, COLUMNS
    return ds


def save(ds, path):
    """Write a standard DICOM file (preamble and file meta) with pydicom 2.x or 3.x."""
    try:
        ds.save_as(path, enforce_file_format=True)  # pydicom >= 3.0
    except TypeError:  # pydicom 2.x has no enforce_file_format
        ds.is_little_endian, ds.is_implicit_VR = True, False
        ds.save_as(path, write_like_original=False)


def plane(k):
    return (np.full((ROWS, COLUMNS), 1000 + 10 * k)).astype("<u2")


def write_classic(folder, with_acquisition=True):
    first = new_file(CTImageStorage)
    for k in range(SLICES):
        ds = new_file(CTImageStorage)
        ds.StudyInstanceUID, ds.SeriesInstanceUID = first.StudyInstanceUID, first.SeriesInstanceUID
        ds.FrameOfReferenceUID = first.FrameOfReferenceUID
        ds.InstanceNumber, ds.ImageType = k + 1, ["ORIGINAL", "PRIMARY", "AXIAL"]
        ds.ImagePositionPatient = [-9.0, -8.0, float(k * DZ)]
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.PixelSpacing, ds.SliceThickness = SPACING, DZ
        ds.RescaleIntercept, ds.RescaleSlope = -1024, 1
        if with_acquisition:
            ds.PatientPosition = "FFS"
            ds.BodyPartExamined, ds.ProtocolName = "CHEST", "Thorax routine"
            ds.SoftwareVersions = ["VA40", "syngo CT"]
            ds.ConvolutionKernel = ["I40f", "2"]  # a Siemens kernel with two values
            ds.FilterType, ds.FocalSpots = "BODY FILTER", [1.2]
            ds.KVP, ds.XRayTubeCurrent = 120, int(TUBE_CURRENTS[k])
            ds.ExposureTime, ds.Exposure = 500, 120
            ds.CTDIvol, ds.SpiralPitchFactor = CTDI[k], 0.8
            ds.SingleCollimationWidth, ds.TotalCollimationWidth = 0.6, 38.4
            ds.ReconstructionDiameter, ds.DataCollectionDiameter = 350, 500
            ds.ContrastBolusAgent, ds.ContrastBolusRoute = "IODINE", "IV"
        ds.PixelData = plane(k).tobytes()
        save(ds, folder / f"slice{k:02d}.dcm")


def write_enhanced(folder):
    ds = new_file(EnhancedCTImageStorage)
    ds.InstanceNumber, ds.ImageType = 1, ["ORIGINAL", "PRIMARY", "AXIAL", "NONE"]
    ds.PatientPosition, ds.NumberOfFrames = "HFS", SLICES

    def item(**kw):
        it = Dataset()
        for k, v in kw.items():
            setattr(it, k, v)
        return it

    shared = Dataset()
    shared.PixelMeasuresSequence = Sequence([item(PixelSpacing=SPACING, SliceThickness=DZ)])
    shared.PlaneOrientationSequence = Sequence([item(ImageOrientationPatient=[1.0, 0, 0, 0, 1.0, 0])])
    shared.PixelValueTransformationSequence = Sequence(
        [item(RescaleIntercept=-1024, RescaleSlope=1, RescaleType="HU")])
    shared.CTAcquisitionDetailsSequence = Sequence([item(
        DataCollectionDiameter=500, SingleCollimationWidth=0.6, TotalCollimationWidth=38.4, SpiralPitchFactor=0.8)])
    shared.CTReconstructionSequence = Sequence([item(ConvolutionKernel=["Br40d", "3"], ReconstructionDiameter=350)])
    shared.CTXRayDetailsSequence = Sequence([item(KVP=100, FilterType="FLAT", FocalSpots=[0.7])])
    ds.SharedFunctionalGroupsSequence = Sequence([shared])
    frames = []
    for k in range(SLICES):
        frame = Dataset()
        frame.PlanePositionSequence = Sequence([item(ImagePositionPatient=[-9.0, -8.0, float(k * DZ)])])
        frame.FrameContentSequence = Sequence([item(StackID="1", InStackPositionNumber=k + 1)])
        frame.CTExposureSequence = Sequence([item(
            XRayTubeCurrentInmA=TUBE_CURRENTS[k], ExposureTimeInms=500.0, ExposureInmAs=120.0, CTDIvol=CTDI[k])])
        frames.append(frame)
    ds.PerFrameFunctionalGroupsSequence = Sequence(frames)
    ds.PixelData = np.stack([plane(k) for k in range(SLICES)]).tobytes()
    save(ds, folder / "enhanced.dcm")


def by_z(scan):
    """scanInfo entries ordered by the z of the DICOM slice they came from (input order k)."""
    return sorted(scan.scanInfo, key=lambda s: float(s.imagePositionPatient[2]))


@pytest.fixture(scope="module")
def classic(tmp_path_factory):
    folder = tmp_path_factory.mktemp("classic")
    write_classic(folder)
    return pc.loadDcmDir(str(folder))


def test_classic_ct_fields_are_read_per_slice(classic):
    infos = by_z(classic.scan[0])
    assert len(infos) == SLICES
    for k, s in enumerate(infos):
        assert s.patientPosition == "FFS"
        assert s.convolutionKernel == "I40f\\2"
        assert s.dicomImageType == "ORIGINAL\\PRIMARY\\AXIAL"
        assert s.imageType == "CT SCAN"  # the modality field is unchanged
        assert s.softwareVersions == "VA40\\syngo CT"
        assert (s.bodyPartExamined, s.protocolName, s.filterType) == ("CHEST", "Thorax routine", "BODY FILTER")
        assert (s.contrastBolusAgent, s.contrastBolusRoute) == ("IODINE", "IV")
        assert s.focalSpots == "1.2"
        assert s.kVp == 120.0
        assert s.xRayTubeCurrent == TUBE_CURRENTS[k]
        assert s.CTDIvol == pytest.approx(CTDI[k])
        assert (s.exposureTime, s.exposure, s.spiralPitchFactor) == (500.0, 120.0, pytest.approx(0.8))
        assert (s.singleCollimationWidth, s.totalCollimationWidth) == (pytest.approx(0.6), pytest.approx(38.4))
        assert (s.reconstructionDiameter, s.dataCollectionDiameter) == (350.0, 500.0)
        assert all(isinstance(getattr(s, f), float) for f in ("kVp", "xRayTubeCurrent", "CTDIvol"))


def test_fields_survive_h5_save_and_reload(classic, tmp_path):
    h5 = str(tmp_path / "plan.h5")
    pc.saveToH5(classic, h5)
    reloaded = pc.loadFromH5(h5)
    for before, after in zip(by_z(classic.scan[0]), by_z(reloaded.scan[0])):
        for f in ("patientPosition", "convolutionKernel", "dicomImageType", "bodyPartExamined",
                  "kVp", "xRayTubeCurrent", "CTDIvol", "spiralPitchFactor", "exposure"):
            assert getattr(after, f) == getattr(before, f), f


def test_exported_scan_carries_patient_position(classic, tmp_path):
    files = scan_iod.create(0, str(tmp_path), classic)
    assert files
    positions = {pydicom.dcmread(f).PatientPosition for f in files}
    assert positions == {"FFS"}


def test_scan_info_dictionaries_use_dicom_names(classic):
    info = classic.scan[0].getDcmScanInfo()[0]
    assert info["PatientPosition"] == "FFS"
    assert info["ConvolutionKernel"] == "I40f\\2"
    assert info["KVP"] == 120.0


def test_missing_tags_keep_the_defaults(tmp_path):
    write_classic(tmp_path, with_acquisition=False)
    planC = pc.loadDcmDir(str(tmp_path))
    s = planC.scan[0].scanInfo[0]
    assert (s.patientPosition, s.convolutionKernel, s.bodyPartExamined) == ("", "", "")
    assert math.isnan(s.kVp) and math.isnan(s.CTDIvol) and math.isnan(s.xRayTubeCurrent)
    # Unset numbers are left out of the DICOM-named dictionaries rather than written as NaN.
    info = planC.scan[0].getDcmScanInfo()[0]
    assert "KVP" not in info and "CTDIvol" not in info


def test_enhanced_ct_fields_come_from_the_functional_groups(tmp_path):
    write_enhanced(tmp_path)
    planC = pc.loadDcmDir(str(tmp_path))
    infos = by_z(planC.scan[0])
    assert len(infos) == SLICES
    for k, s in enumerate(infos):
        assert s.patientPosition == "HFS"
        assert s.convolutionKernel == "Br40d\\3"
        assert (s.kVp, s.filterType, s.focalSpots) == (100.0, "FLAT", "0.7")
        assert s.xRayTubeCurrent == TUBE_CURRENTS[k]
        assert s.CTDIvol == pytest.approx(CTDI[k])
        assert (s.exposureTime, s.exposure) == (500.0, 120.0)
        assert s.spiralPitchFactor == pytest.approx(0.8)
        assert (s.reconstructionDiameter, s.dataCollectionDiameter) == (350.0, 500.0)
