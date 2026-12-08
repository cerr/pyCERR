# Module to populate iod elements common between different modalities
#
# APA, 4/3/2023
"""Tags shared by the DICOM objects pyCERR exports: file meta information and the patient,
study, series, equipment, content and SOP common modules.
"""

import SimpleITK as sitk
import os
from datetime import datetime
import numpy as np
from pydicom import dcmread
from pydicom.uid import generate_uid, PYDICOM_IMPLEMENTATION_UID
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ImplicitVRLittleEndian
import scipy.io as sio
import argparse
from random import randint


def getFileMeta(dataType) -> FileMetaDataset:
    """File meta information for a new DICOM object of the given type.

    Args:
        dataType (str): 'CT', 'MR', 'PT', 'NM', 'US', 'SC', 'RTSTRUCT', 'RTDOSE', 'RTPLAN' or
            'REG'.

    Returns:
        pydicom.dataset.FileMetaDataset: The file meta with the matching SOP class and a new
            instance UID.
    """
    file_meta = FileMetaDataset()
    file_meta.FileMetaInformationGroupLength = 202
    file_meta.FileMetaInformationVersion = b"\x00\x01"
    file_meta.TransferSyntaxUID = ImplicitVRLittleEndian
    if dataType == "CT":
        dataClassUID = "1.2.840.10008.5.1.4.1.1.2"
    elif dataType == "MR":
        dataClassUID = "1.2.840.10008.5.1.4.1.1.4"
    elif dataType == "SC":
        dataClassUID = "1.2.840.10008.5.1.4.1.1.7"
    elif dataType == "RTSTRUCT":
        dataClassUID = "1.2.840.10008.5.1.4.1.1.481.3"
    elif dataType == "REG":
        dataClassUID = "1.2.840.10008.5.1.4.1.1.66.3"
    elif dataType == "RTDOSE":
        dataClassUID = "1.2.840.10008.5.1.4.1.1.481.2"
    elif dataType == "RTPLAN":
        dataClassUID = "1.2.840.10008.5.1.4.1.1.481.5"
    elif dataType == "PT":
        dataClassUID = "1.2.840.10008.5.1.4.1.1.128"
    elif dataType == "NM":
        dataClassUID = "1.2.840.10008.5.1.4.1.1.20"
    elif dataType == "US":
        dataClassUID = "1.2.840.10008.5.1.4.1.1.6.1"
    else:
        raise Exception("Unsupported data type")

    file_meta.MediaStorageSOPClassUID = dataClassUID
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.ImplementationClassUID = PYDICOM_IMPLEMENTATION_UID
    #file_meta.ImplementationClassUID = "1.2.246.352.70.2.1.160.3"
    return file_meta


def addEquipmentTags(ds: FileDataset, equipDict):
    """Set the General Equipment tags (manufacturer 'pyCERR').

    Args:
        ds (pydicom.dataset.FileDataset): Dataset to update.
        equipDict (dict): Currently unused.

    Returns:
        pydicom.dataset.FileDataset: ``ds``.
    """
    dt = datetime.now()
    ds.Manufacturer = "pyCERR"
    ds.ManufacturerModelName = "pyCERR"
    ds.InstitutionName = "MSKCC"
    # Set the transfer syntax
    ds.is_little_endian = True
    ds.is_implicit_VR = True

    return ds

def addStudyTags(ds: FileDataset, studyDict):
    """Set the General Study tags.

    Args:
        ds (pydicom.dataset.FileDataset): Dataset to update.
        studyDict (dict): StudyDate, StudyTime, StudyDescription, StudyInstanceUID and StudyID.

    Returns:
        pydicom.dataset.FileDataset: ``ds``.
    """
    dt = datetime.now()
    ds.StudyDate = studyDict["StudyDate"]
    ds.StudyTime = studyDict["StudyTime"]
    ds.StudyDescription = studyDict["StudyDescription"]
    ds.StudyInstanceUID = studyDict["StudyInstanceUID"]
    ds.StudyID = studyDict["StudyID"]

    return ds

def addSeriesTags(ds: FileDataset, seriesDict):
    """Set the General Series tags (with a new SeriesInstanceUID).

    Args:
        ds (pydicom.dataset.FileDataset): Dataset to update.
        seriesDict (dict): Modality, SeriesDate, SeriesTime, SeriesDescription and SeriesNumber.

    Returns:
        pydicom.dataset.FileDataset: ``ds``.
    """
    dt = datetime.now()
    ds.Modality = seriesDict['Modality']
    ds.SeriesDate = seriesDict['SeriesDate'] # dt.strftime("%Y%m%d")
    ds.SeriesTime = seriesDict['SeriesTime'] # dt.strftime("%H%M%S.%f")
    ds.SeriesDescription = seriesDict["SeriesDescription"]
    ds.SeriesInstanceUID = generate_uid()
    ds.SeriesNumber = seriesDict["SeriesNumber"] #str(randint(9010, 9900))

    return ds

def addPatientTags(ds: FileDataset, patDict):
    """Set the Patient tags.

    Args:
        ds (pydicom.dataset.FileDataset): Dataset to update.
        patDict (dict): PatientName, PatientID, PatientBirthDate, PatientSex, PatientAge,
            PatientSize and PatientWeight.

    Returns:
        pydicom.dataset.FileDataset: ``ds``.
    """
    ds.PatientName = patDict["PatientName"]
    ds.PatientID = patDict["PatientID"]
    ds.PatientBirthDate = patDict["PatientBirthDate"]
    ds.PatientSex = patDict["PatientSex"]
    ds.PatientAge = patDict["PatientAge"]
    ds.PatientSize = patDict["PatientSize"]
    ds.PatientWeight = patDict["PatientWeight"]
    return ds

def addContentTags(ds: FileDataset, contentDict):
    """Set the content tags (date and time now).

    Args:
        ds (pydicom.dataset.FileDataset): Dataset to update.
        contentDict (dict): ContentDescription and ContentLabel.

    Returns:
        pydicom.dataset.FileDataset: ``ds``.
    """
    dt = datetime.now()
    ds.ContentCreatorName = ''
    ds.ContentDate = dt.strftime("%Y%m%d")
    ds.ContentTime = dt.strftime("%H%M%S.%f")
    ds.ContentDescription = contentDict['ContentDescription'] #AI REGISTRATION'
    ds.ContentLabel = contentDict['ContentLabel'] #"REGISTRATION"

    return ds


def addSOPCommonTags(ds: FileDataset):
    """Set the SOP Common tags (character set, creation date/time, SOP class and instance UIDs from the file meta).

    Args:
        ds (pydicom.dataset.FileDataset): Dataset to update.

    Returns:
        pydicom.dataset.FileDataset: ``ds``.
    """
    dt = datetime.now()
    ds.SpecificCharacterSet = "ISO_IR 192"  # "ISO_IR 100"
    ds.InstanceCreationDate = dt.strftime("%Y%m%d")
    ds.InstanceCreationTime = dt.strftime("%H%M%S.%f")
    # Set the transfer syntax
    ds.is_little_endian = True
    ds.is_implicit_VR = True
    # Set values already defined in the file meta
    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID

    return ds


def addGeneralImageTags(ds: FileDataset):
    # ds.InstanceNumber # 0020,0013
    """Placeholder for the General Image tags; does nothing yet.

    Args:
        ds (pydicom.dataset.FileDataset): Dataset.
    """
    pass

def addImagePlaneTags(ds: FileDataset):
    # ds.PixelSpacing # 0028,0030 (mm)
    # ds.ImageOrientation
    # ds.ImagePosition
    # ds.WindowCenter # optional, for scan
    # ds.WindowWidth # optional, for scan
    # ds.SliceThickness # optional, for scan
    """Placeholder for the Image Plane tags; does nothing yet.

    Args:
        ds (pydicom.dataset.FileDataset): Dataset.
    """
    pass

def addImagePixelTags(ds: FileDataset):
    """Placeholder for the Image Pixel tags; does nothing yet.

    Args:
        ds (pydicom.dataset.FileDataset): Dataset.
    """
    pass


def addRefFORTags(ds_refFOR: Sequence):
    #ds_refFOR.FrameOfReference
    #s_refFOR.RTReferencedStudySequence = Sequence()
    """Placeholder for Referenced Frame of Reference tags; does nothing yet.

    Args:
        ds_refFOR (pydicom.sequence.Sequence): Sequence.
    """
    pass


def addStructureSetTags(ds: FileDataset, structureDict):
    # https://dicom.nema.org/dicom/2013/output/chtml/part03/sect_A.19.html
    """Set the Structure Set tags (label, description, instance number; date and time now).

    Args:
        ds (pydicom.dataset.FileDataset): RTSTRUCT dataset to update.
        structureDict (dict): StructureSetLabel, StructureSetDescription and InstanceNumber.

    Returns:
        pydicom.dataset.FileDataset: ``ds``.
    """
    dt = datetime.now()
    ds.StructureSetLabel = structureDict['StructureSetLabel'] # 3006,0002 Structure Set Label
    ds.StructureSetTime = dt.strftime("%H%M%S.%f") # 3006,0008 Structure Set Date
    ds.StructureSetDate = dt.strftime("%Y%m%d") # 3006,0009 Structure Set Time
    ds.StructureSetDescription = structureDict['StructureSetDescription'] # 3006,0006 Structure Set Description
    ds.InstanceNumber = structureDict['InstanceNumber'] # 3006,0013 Instance Number
    ds.ReferencedFrameOfReferenceSequence = Sequence()
    ds.StructureSetROISequence = Sequence()
    ds.ROIContourSequence = Sequence()
    ds.RTROIObservationsSequence = Sequence()

    return ds

