"""MR acquisition settings are kept in scanInfo.

Radiomics reporting (CLEAR item 16) asks for the imaging protocol and acquisition parameters; for MR that means
field strength, sequence type, TR, TE, TI, flip angle, 2D/3D, echo train length, averages, bandwidth, matrix, coil,
slice gap and contrast injection. These tests import synthetic classic and enhanced MR series and check the values,
the H5 round trip, the DICOM-named dictionaries, and that missing or empty tags are handled.
"""
import math

import numpy as np
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import EnhancedMRImageStorage, ExplicitVRLittleEndian, MRImageStorage, generate_uid

from cerr import plan_container as pc
from cerr.mri_metrics.dce_mri import resolveTRFA

ROWS, COLUMNS, SLICES = 16, 20, 4
SPACING, THICKNESS, STEP = [0.8, 0.8], 3.0, 3.3  # mm; 0.3 mm gap between slices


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
    ds.Manufacturer, ds.ManufacturerModelName, ds.StudyID, ds.Modality = "synthetic", "MR3T", "1", "MR"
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
    return np.full((ROWS, COLUMNS), 500 + 10 * k).astype("<u2")


def write_classic(folder, with_acquisition=True, empty_tr=False):
    first = new_file(MRImageStorage)
    for k in range(SLICES):
        ds = new_file(MRImageStorage)
        ds.StudyInstanceUID, ds.SeriesInstanceUID = first.StudyInstanceUID, first.SeriesInstanceUID
        ds.FrameOfReferenceUID = first.FrameOfReferenceUID
        ds.InstanceNumber, ds.ImageType = k + 1, ["ORIGINAL", "PRIMARY", "M", "ND"]
        ds.ImagePositionPatient = [-8.0, -6.0, float(k * STEP)]
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.PixelSpacing, ds.SliceThickness = SPACING, THICKNESS
        ds.MagneticFieldStrength = 3
        if with_acquisition:
            ds.SpacingBetweenSlices = STEP
            ds.ScanningSequence, ds.SequenceVariant = ["SE", "IR"], ["SK", "SP"]
            ds.SequenceName, ds.MRAcquisitionType = "*tir2d1_13", "2D"
            ds.ScanOptions = ["FS", "PFP"]
            ds.RepetitionTime, ds.EchoTime, ds.InversionTime = 9000, 85, 2500
            ds.FlipAngle, ds.EchoTrainLength, ds.NumberOfAverages = 150, 13, 1
            ds.PixelBandwidth, ds.ImagingFrequency = 287, 123.2
            ds.AcquisitionMatrix = [0, 256, 192, 0]
            ds.ReceiveCoilName = "HeadNeck_20"
            ds.ContrastBolusAgent, ds.ContrastBolusVolume = "Gadobutrol", 7.5
            ds.ContrastBolusStartTime, ds.ContrastFlowRate = "120530", [3.0]
        elif empty_tr:
            ds.RepetitionTime = None  # type 2: present but empty
            ds.FlipAngle = None
        ds.PixelData = plane(k).tobytes()
        save(ds, folder / f"slice{k:02d}.dcm")


def item(**kw):
    it = Dataset()
    for k, v in kw.items():
        setattr(it, k, v)
    return it


def write_enhanced(folder):
    ds = new_file(EnhancedMRImageStorage)
    ds.InstanceNumber, ds.ImageType = 1, ["ORIGINAL", "PRIMARY", "M", "NONE"]
    ds.NumberOfFrames, ds.MagneticFieldStrength = SLICES, 1.5
    ds.PulseSequenceName, ds.MRAcquisitionType = "DWI_EPI", "2D"
    shared = Dataset()
    shared.PixelMeasuresSequence = Sequence([item(PixelSpacing=SPACING, SliceThickness=THICKNESS)])
    shared.PlaneOrientationSequence = Sequence([item(ImageOrientationPatient=[1.0, 0, 0, 0, 1.0, 0])])
    shared.PixelValueTransformationSequence = Sequence(
        [item(RescaleIntercept=0, RescaleSlope=1, RescaleType="US")])
    shared.MRTimingAndRelatedParametersSequence = Sequence(
        [item(RepetitionTime=4200, FlipAngle=90, EchoTrainLength=1)])
    shared.MREchoSequence = Sequence([item(EffectiveEchoTime=72)])
    shared.MRModifierSequence = Sequence([item(InversionTimes=[0], ParallelReductionFactorInPlane=2)])
    shared.MRImagingModifierSequence = Sequence([item(PixelBandwidth=1500, TransmitterFrequency=63.9)])
    shared.MRReceiveCoilSequence = Sequence([item(ReceiveCoilName="Body18")])
    shared.MRAveragesSequence = Sequence([item(NumberOfAverages=4)])
    ds.SharedFunctionalGroupsSequence = Sequence([shared])
    frames = []
    for k in range(SLICES):
        frame = Dataset()
        frame.PlanePositionSequence = Sequence([item(ImagePositionPatient=[-8.0, -6.0, float(k * STEP)])])
        frame.FrameContentSequence = Sequence([item(StackID="1", InStackPositionNumber=k + 1)])
        frame.MRDiffusionSequence = Sequence([item(DiffusionBValue=800)])
        frames.append(frame)
    ds.PerFrameFunctionalGroupsSequence = Sequence(frames)
    ds.PixelData = np.stack([plane(k) for k in range(SLICES)]).tobytes()
    save(ds, folder / "enhanced.dcm")


def by_z(scan):
    return sorted(scan.scanInfo, key=lambda s: float(s.imagePositionPatient[2]))


@pytest.fixture(scope="module")
def classic(tmp_path_factory):
    folder = tmp_path_factory.mktemp("mr")
    write_classic(folder)
    return pc.loadDcmDir(str(folder))


def test_classic_mr_fields(classic):
    infos = by_z(classic.scan[0])
    assert len(infos) == SLICES
    for s in infos:
        assert s.imageType == "MR SCAN"
        assert s.magneticFieldStrength == 3.0
        assert (s.repetitionTime, s.echoTime, s.inversionTime, s.flipAngle) == (9000.0, 85.0, 2500.0, 150.0)
        assert (s.echoTrainLength, s.numberOfAverages) == (13.0, 1.0)
        assert (s.pixelBandwidth, s.imagingFrequency) == (287.0, pytest.approx(123.2))
        assert (s.scanningSequence, s.sequenceVariant) == ("SE\\IR", "SK\\SP")
        assert (s.sequenceName, s.mrAcquisitionType, s.scanOptions) == ("*tir2d1_13", "2D", "FS\\PFP")
        assert s.acquisitionMatrix == "0\\256\\192\\0"
        assert s.receiveCoilName == "HeadNeck_20"
        assert s.spacingBetweenSlices == pytest.approx(STEP)
        assert s.spacingBetweenSlices - 10 * s.sliceThickness == pytest.approx(STEP - THICKNESS)  # the gap
        assert (s.contrastBolusAgent, s.contrastBolusVolume) == ("Gadobutrol", 7.5)
        assert (s.contrastBolusStartTime, s.contrastFlowRate) == ("120530", 3.0)


def test_mr_fields_survive_h5_save_and_reload(classic, tmp_path):
    h5 = str(tmp_path / "mr.h5")
    pc.saveToH5(classic, h5)
    reloaded = pc.loadFromH5(h5)
    for before, after in zip(by_z(classic.scan[0]), by_z(reloaded.scan[0])):
        for f in ("repetitionTime", "echoTime", "inversionTime", "flipAngle", "scanningSequence",
                  "mrAcquisitionType", "acquisitionMatrix", "receiveCoilName", "spacingBetweenSlices",
                  "magneticFieldStrength"):
            assert getattr(after, f) == getattr(before, f), f


def test_mr_scan_info_dictionaries_use_dicom_names(classic):
    info = classic.scan[0].getDcmScanInfo()[0]
    assert (info["EchoTime"], info["RepetitionTime"], info["MagneticFieldStrength"]) == (85.0, 9000.0, 3.0)
    assert info["ScanningSequence"] == "SE\\IR"


def test_dce_tr_and_flip_angle_come_from_scan_info(classic):
    assert resolveTRFA(classic, 0) == (9.0, 150.0)  # TR in seconds


def test_missing_and_empty_mr_tags(tmp_path):
    write_classic(tmp_path, with_acquisition=False, empty_tr=True)  # empty TR and flip angle must not crash
    planC = pc.loadDcmDir(str(tmp_path))
    s = planC.scan[0].scanInfo[0]
    assert math.isnan(s.repetitionTime) and math.isnan(s.flipAngle) and math.isnan(s.echoTime)
    assert (s.scanningSequence, s.receiveCoilName) == ("", "")
    info = planC.scan[0].getDcmScanInfo()[0]
    assert "RepetitionTime" not in info and "EchoTime" not in info
    with pytest.raises(ValueError, match="repetition time and flip angle"):
        resolveTRFA(planC, 0)


def test_enhanced_mr_fields_come_from_the_functional_groups(tmp_path):
    write_enhanced(tmp_path)
    planC = pc.loadDcmDir(str(tmp_path))
    infos = by_z(planC.scan[0])
    assert len(infos) == SLICES
    for s in infos:
        assert s.magneticFieldStrength == 1.5
        assert (s.repetitionTime, s.flipAngle, s.echoTrainLength, s.echoTime) == (4200.0, 90.0, 1.0, 72.0)
        assert (s.inversionTime, s.parallelReductionFactorInPlane) == (0.0, 2.0)
        assert (s.pixelBandwidth, s.imagingFrequency) == (1500.0, pytest.approx(63.9))
        assert (s.receiveCoilName, s.numberOfAverages) == ("Body18", 4.0)
        assert (s.sequenceName, s.mrAcquisitionType) == ("DWI_EPI", "2D")
        assert s.bValue == 800.0
