"""scan_info module.

The scan_info module defines metadata for images (CT, PT, MR, US).
The metadata are attributes of the ScanInfo class. This metadata is used to generate
physical grid coordinates and for conversion of raw image to real world units.

"""

from dataclasses import dataclass, field
import numpy as np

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
class ScanInfo:
    """This class defines data object for a scan slice.

    Attributes:
        imageType (str): Type of scan. MR SCAN, CT SCAN, PT SCAN.
        patientName (str): Patient's name
        patientID (str): Patieint's ID
        patientBirthDate (str): Patient's date of birth
        CTOffset (float): Offset to add to scanArray to get image in scanUnits (e.g. HU). This is required so as to store
            only (+)ve values in scanArray.
        rescaleSlope (float): m in the equation Output units = m*SV + b. Slope to transform image from storage to
            real world units as per (0028,1053) tag.
        rescaleIntercept (float): b in the equation Output units = m*SV + b. Read from (0028,1052) tag
        rescaleType (str): Specifies the output units of Rescale Slope (0028,1053) and Rescale Intercept (0028,1052)
        scaleSlope (float): Private tag (2005,100E) used for conversion to MR precise values
        scaleIntercept (float): Private tag (2005,100D)
        realWorldValueSlope (float): The Slope value in relationship between stored values (SV) and the
            Real World Values as per (0040,9225) tag.
        realWorldValueIntercept (float): The Intercept value in relationship between stored values (SV) and
            the Real World values as per (0040,9224) tag.
        realWorldMeasurCodeMeaning (str): Real World code value as per (0008,0100) tag
        philipsImageUnits (str): Private tag containing image units as per (2005,140B)
        philipsRescaleSlope (float): Private tag containing rescale slope as per (2005,140A)
        philipsRescaleIntercept (float): Private tag containing rescale intercept as per (2005,1409)
        grid1Units (float): delta y of the scan grid in CERR virtual coordinates
        grid2Units (float): delta x of the scan grid in CERR virtual coordinates
        bitsAllocated (int): Number of bits allocated for each pixel sample as per (0028,0100)
        bitsStored (int): Number of bits stored for each pixel sample as per (0028,0101)
        pixelRepresentation (int): Data representation of the pixel samples as per (0028,0103)
            0000H - unsigned integer, 0001H - 2's complement
        numberOfDimensions (int): Number of scan dimensions
        sizeOfDimension1 (int): Number of rows of scanArray
        sizeOfDimension2 (int): Number of columns of scanArray
        zValue (float): z-coordinate of the slice in CERR virtual coordinate system
        xOffset (float): x-offset of the center of scanArray in CERR virtual coordinates
        yOffset (float): y-offset of the center of scanArray in CERR virtual coordinates
        sliceThickness (float): Nominal slice thickness as per (0018,0050).
        voxelThickness (float): Physical spacing between the next and the previous slice in CERR virtual coordinates.
        seriesDescription (str): Series description as per (0008,103E)
        studyDescription (str): Study description as per (0008,1030)
        scannerType (str): Manufacturer model name
        manufacturer (str): Scanner Mmanufacturer
        scanFileName (str): Location of DICOM file from which metadata was read
        bValue (float): b-value of MR scan
        acquisitionDate (str): Acquisition date
        acquisitionTime (str): Acquisition time
        patientWeight (float): Patient's weight
        patientSize (float): Patient's size
        patientBmi (float): Patient's BMI
        patientSex (str): Patient's gender
        injectionTime (str): The actual time of radiopharmaceutical administration to the patient for imaging purposes.
        injectionDate (str): The actual date of radiopharmaceutical administration to the patient for imaging purposes.
        injectedDose (float):  The radiopharmaceutical dose administered to the patient measured in MegaBecquerels (MBq)
            at the Radiopharmaceutical Start DateTime (0018,1078).
        halfLife (float): The radionuclide half life, in seconds, that was used in the correction of this image.
        imageUnits (str): realWorldMeasurCodeMeaning when available or rescaleType.
        suvType (str): The type of SUV stored in scanArray as per (0054,1006) tag.
        petCountSource (str): The primary source of counts as per (0054,1002).  EMISSION or TRANSMISSION
        petSeriesType (str): A multi-valued indicator of the type of Series as per (0054,1000).
        philipsActivityConcentrationScaleFactor (float): Used to convert the pixel data from counts to Activity Concentration (in Bq/ml) as per (7053, 1009 tag
        petNumSlices (int): The number of slices in each separate volume as per (0054,0081)
        petDecayCorrectionDateTime (str): The date and time to which all frames in this Image were decay corrected as per (0018,9701)
        frameReferenceTime (float): Time, in msec, at which the values occurred, measured relative to the
            decay-correction reference datetime, as per (0054,1300).
        actualFrameDuration (float): Elapsed time of data acquisition for this frame, in msec, as per (0018,1242).
        decayFactor (float): Decay factor applied to the frame as per (0054,1321).
        injectionDateTime (str): Radiopharmaceutical Start DateTime (0018,1078). Preferred over the
            separate injectionDate/injectionTime since it carries an unambiguous date component.
        petDecayCorrected (str): Whether the Enhanced PET frames are decay corrected, as per
            (0018,9758). YES or NO.
        frameAcquisitionDateTime (str): Frame Acquisition DateTime (0018,9074) from the
            FrameContentSequence of an Enhanced PET frame.
        decayCorrection (float): Whether Decay (DECY) correction has been applied to image. YES or NO.
        correctedImage (float): One or more values that indicate which, if any, corrections have been applied to the image as per (0028,0051)
        seriesDate (str): Series date
        seriesTime (str): Series yime
        studyDate (str): Study date
        studyTime (str): Study time
        studyInstanceUID (str): Study Instance UID
        seriesInstanceUID (str): Series Instance UID of image volume
        sopInstanceUID (str): SOP Instance UID of image frame
        sopClassUID (str): SOP Class UID of image frame
        frameOfReferenceUID (str): Frame of Reference UID
        imageOrientationPatient (np.array): Direction cosine of dose row and column with patient coordinate system.
        imagePositionPatient (np.array): x,y,z coordinate of the top left voxel of the scan volume.
        windowCenter (float): Window center used for visualization
        windowWidth (float): Window width used for visualization
        temporalPositionIdentifier (float): Temporal position in the dynamic sequence from the FrameContentSequence.
        triggerTime (float): Time, in msec, between peak of the R wave and the peak of the echo produced.
        frameAcquisitionDuration (float): Duration of Frame acquisition from the FrameContentSequence.
        frameReferenceDateTime (str): FrameReferenceDateTime from the FrameContentSequence
        patientIdentityRemoved (str): A text string describing the de-identification method.
        deIdentificationMethod (str): Indicates whether patient identity has been removed.
        deidentificationMethodDescription (np.array): codes that specifies the methods used to de-identify patient data
        patientPosition (str): Patient position relative to the equipment as per (0018,5100), e.g. HFS or FFS.
        contrastBolusAgent (str): Contrast or bolus agent as per (0018,0010).
        contrastBolusRoute (str): Administration route of the contrast agent as per (0018,1040).
        bodyPartExamined (str): Body part examined as per (0018,0015).
        protocolName (str): Acquisition protocol name as per (0018,1030).
        softwareVersions (str): Scanner software versions as per (0018,1020); several values joined by a backslash.
        dicomImageType (str): DICOM Image Type as per (0008,0008), e.g. ORIGINAL\\PRIMARY\\AXIAL; several values
            joined by a backslash. Not to be confused with imageType, which holds the modality (e.g. CT SCAN).
        convolutionKernel (str): CT reconstruction kernel as per (0018,1210); several values joined by a backslash.
        filterType (str): CT X-ray filter type as per (0018,1160).
        kVp (float): Peak X-ray tube voltage in kV as per (0018,0060).
        xRayTubeCurrent (float): X-ray tube current in mA as per (0018,1151), or (0018,9330) for enhanced CT.
        exposureTime (float): Exposure time in ms as per (0018,1150), or (0018,9328) for enhanced CT.
        exposure (float): Exposure in mAs as per (0018,1152), or (0018,9332) for enhanced CT.
        CTDIvol (float): Volume CT dose index in mGy as per (0018,9345).
        spiralPitchFactor (float): Table feed per rotation divided by the total collimation width, as per (0018,9311).
        singleCollimationWidth (float): Width of a single detector row in mm as per (0018,9306).
        totalCollimationWidth (float): Total collimation width in mm as per (0018,9307).
        reconstructionDiameter (float): Diameter of the reconstructed region in mm as per (0018,1100).
        dataCollectionDiameter (float): Diameter of the region over which data were collected in mm as per (0018,0090).
        focalSpots (str): Nominal focal spot size(s) in mm as per (0018,1190); several values joined by a backslash.
        philipsSUVScaleFactor (float): Philips scanner private tag to convert PET pixel data from counts to Standardized Uptake Value (SUV)
        philipsActivityConcentrationScaleFactor (float): Philips scanner private tag to convert stored pixel values (after applying the Rescale Slope (0028,1053)) into Activity Concentration units (MBq/mL).
        gePETDecayCorrectionDateTime (float): GE scanner private tag for the date and time to which all frames in this Image were decay corrected.
        siemensPETDecayCorrectionDateTime (float): Siemens scanner private tag for the date and time to which all frames in this Image were decay corrected.
        magneticFieldStrength (float): Magnetic field strength (in Tesla) conditionally required for MRI.
        repetitionTime (float): MR repetition time in ms as per (0018,0080).
        flipAngle (float): MR flip angle in degrees as per (0018,1314).
        echoTime (float): MR echo time in ms as per (0018,0081), or the effective echo time (0018,9082) for enhanced MR.
        inversionTime (float): MR inversion time in ms as per (0018,0082), or the first of (0018,9079) for enhanced MR.
        echoTrainLength (float): Number of echoes per excitation as per (0018,0091).
        numberOfAverages (float): Number of averages (excitations) as per (0018,0083).
        pixelBandwidth (float): Receiver bandwidth per pixel in Hz as per (0018,0095).
        imagingFrequency (float): Larmor frequency in MHz as per (0018,0084), or (0018,9098) for enhanced MR.
        parallelReductionFactorInPlane (float): In-plane parallel imaging acceleration as per (0018,9069). Classic
            MR files usually keep it in vendor-specific tags, which are not read.
        scanningSequence (str): MR sequence type (e.g. SE, GR, IR, EP) as per (0018,0020); several values joined by
            a backslash.
        sequenceVariant (str): MR sequence variant (e.g. SK, SP, MP) as per (0018,0021); several values joined.
        sequenceName (str): Vendor sequence name as per (0018,0024), or the pulse sequence name (0018,9005) for
            enhanced MR.
        mrAcquisitionType (str): 2D or 3D, as per (0018,0023).
        scanOptions (str): MR scan options (e.g. FS for fat saturation) as per (0018,0022); several values joined.
        acquisitionMatrix (str): Acquisition matrix as per (0018,1310): frequency rows, frequency columns, phase rows,
            phase columns, joined by a backslash.
        receiveCoilName (str): Receive coil name as per (0018,1250).
        spacingBetweenSlices (float): Spacing between slice centres in mm as per (0018,0088). The gap between slices
            is spacingBetweenSlices minus the slice thickness.
        contrastBolusVolume (float): Contrast volume injected in ml as per (0018,1041).
        contrastBolusStartTime (str): Time of the start of the contrast injection as per (0018,1042).
        contrastFlowRate (float): Contrast injection rate in ml/s as per (0018,1046); the first value if several.
    """

    imageNumber: float = 0.0
    imageType: str = ''
    caseNumber: int = 0
    patientName: str = ''
    patientID: str = ''
    patientBirthDate: str = ''
    scanType: str = ''
    CTOffset: float = 0.0
    rescaleSlope: float = 1.0
    rescaleIntercept: float = 0.0
    rescaleType: str = ''
    scaleSlope: float = np.nan
    scaleIntercept: float = np.nan
    realWorldValueSlope: float = np.nan
    realWorldValueIntercept: float = np.nan
    realWorldMeasurCodeMeaning: str = ''
    philipsImageUnits: str = ''
    philipsRescaleSlope: float = np.nan
    philipsRescaleIntercept: float = np.nan
    grid1Units: float = 0.0
    grid2Units: float = 0.0
    numberRepresentation: int = 0
    bitsAllocated: int = np.nan
    bitsStored: int = np.nan
    pixelRepresentation: int = np.nan
    numberOfDimensions: int = 3
    sizeOfDimension1: int = 512
    sizeOfDimension2: int = 512
    zValue: float = 0.0
    xOffset: float = 0.0
    yOffset: float = 0.0
    CTAir: float = 0.0
    CTWater: float = 0.0
    sliceThickness: float = 0.0
    voxelThickness: float = 1.0
    siteOfInterest: str = ''
    unitNumber: int = 0
    seriesDescription: str = ''
    studyDescription: str = ''
    scannerType: str = ''
    manufacturer: str = ''
    scanFileName: str = ''
    headInOut: str = ''
    positionInScan: float = ''
    patientAttitude: str = ''
    bValue: float = 0.0
    acquisitionDate: str = ''
    acquisitionTime: str = ''
    patientWeight: float = '' #np.NAN
    patientSize: float = '' #np.NAN
    patientBmi: float = '' #np.NAN
    patientSex: str = ''
    injectionTime: str = ''
    injectionDate: str = ''
    injectedDose: float = '' #np.NAN
    halfLife: float = '' #np.NAN
    imageUnits: str = ''
    suvType: str = ''
    petCountSource: str = ''
    petSeriesType: str = ''
    petNumSlices: int = '' #np.NAN
    petPrimarySourceOfCounts: str = ''
    petDecayCorrectionDateTime: str = ''
    petDecayCorrection: str = ''
    petCorrectedImage: str = ''
    frameReferenceTime: float = '' #np.NAN
    actualFrameDuration: float = '' #np.NAN
    decayFactor: float = '' #np.NAN
    injectionDateTime: str = ''
    petDecayCorrected: str = ''
    frameAcquisitionDateTime: str = ''
    seriesDate: str = ''
    seriesTime: str = ''
    studyDate: str = ''
    studyTime: str = ''
    tapeOfOrigin: str = ''
    studyNumberOfOrigin: int = 0
    scanID: str = ''
    scanNumber: int = 0
    scanDate: str = ''
    CTScale: float = 0.0
    distrustAbove: float = '' #np.NAN
    imageSource: str = ''
    transferProtocol: str = ''
    studyInstanceUID: str = ''
    seriesInstanceUID: str = ''
    sopInstanceUID: str = ''
    sopClassUID: str = ''
    frameOfReferenceUID: str = ''
    patientPosition: str = ''
    imageOrientationPatient: np.array = field(default_factory=get_empty_np_array)
    imagePositionPatient: np.array = field(default_factory=get_empty_np_array)
    windowCenter: float = '' #np.NAN
    windowWidth: float = '' #np.NAN
    temporalPositionIdentifier: float = '' #np.NAN
    triggerTime: float = ''
    frameAcquisitionDuration: float = '' #np.NAN
    frameReferenceDateTime: str = ''
    patientIdentityRemoved: str = ''
    deIdentificationMethod: str = ''
    deidentificationMethodDescription: np.array = field(default_factory=get_empty_np_array)
    contrastBolusAgent: str = ''
    contrastBolusRoute: str = ''
    bodyPartExamined: str = ''
    protocolName: str = ''
    softwareVersions: str = ''
    dicomImageType: str = ''
    convolutionKernel: str = ''
    filterType: str = ''
    kVp: float = np.nan
    xRayTubeCurrent: float = np.nan
    exposureTime: float = np.nan
    exposure: float = np.nan
    CTDIvol: float = np.nan
    spiralPitchFactor: float = np.nan
    singleCollimationWidth: float = np.nan
    totalCollimationWidth: float = np.nan
    reconstructionDiameter: float = np.nan
    dataCollectionDiameter: float = np.nan
    focalSpots: str = ''
    philipsSUVScaleFactor: float = ''
    philipsActivityConcentrationScaleFactor: float = ''
    gePETDecayCorrectionDateTime: float = ''
    siemensPETDecayCorrectionDateTime: float = ''
    magneticFieldStrength: float = np.nan
    repetitionTime: float = np.nan
    flipAngle: float = np.nan
    echoTime: float = np.nan
    inversionTime: float = np.nan
    echoTrainLength: float = np.nan
    numberOfAverages: float = np.nan
    pixelBandwidth: float = np.nan
    imagingFrequency: float = np.nan
    parallelReductionFactorInPlane: float = np.nan
    scanningSequence: str = ''
    sequenceVariant: str = ''
    sequenceName: str = ''
    mrAcquisitionType: str = ''
    scanOptions: str = ''
    acquisitionMatrix: str = ''
    receiveCoilName: str = ''
    spacingBetweenSlices: float = np.nan
    contrastBolusVolume: float = np.nan
    contrastBolusStartTime: str = ''
    contrastFlowRate: float = np.nan


@dataclass
class UniformScanInfo:
    """Layout of a scan's uniformized (evenly spaced) slices: ``Scan.uniformScanInfo``.

    The uniformized scan is ``Scan.scanArraySuperior``, then the original slices
    ``sliceNumSup`` to ``sliceNumInf``, then ``Scan.scanArrayInferior``.

    Attributes:
        sliceNumSup (int): Original slice number at the superior end of the original part.
        sliceNumInf (int): Original slice number at the inferior end of the original part.
        supInfScansCreated (int): Whether the superior and inferior arrays have been created.
        minCTValue (float): Minimum intensity of the uniformized scan.
        maxCTValue (float): Maximum intensity of the uniformized scan.
        firstZValue (float): z coordinate of the first uniformized slice (cm).
    """
    sliceNumSup: int = 0
    sliceNumInf: int = 0
    supInfScansCreated: int = 0
    minCTValue: float = 0.0
    maxCTValue: float = 0.0
    firstZValue: float = 0.0

def deduce_voxel_thickness(scan_info) -> ScanInfo:
    """Set each slice's voxelThickness from the spacing of the slice z values.

    Interior slices get the mean of the gaps to their two neighbours, the first and last
    slices the gap to their one neighbour, and a single slice gets 1.

    Args:
        scan_info (list[ScanInfo]): Per-slice metadata of one scan, ordered by zValue.

    Returns:
        list[ScanInfo]: The same list, with voxelThickness set on every element.
    """
    zValsV = np.array([s.zValue for s in scan_info])
    if len(zValsV) == 1:
        voxel_thickness = [1]
    else:
        thick_fwd = np.diff(zValsV)
        thick_bkw = - np.diff(zValsV[::-1])
        thick_bkw = thick_bkw[::-1]
        voxel_thickness = np.zeros(len(zValsV), dtype = float)
        voxel_thickness[1:-1] = (thick_fwd[1:] + thick_bkw[:-1]) / 2
        voxel_thickness[0] = thick_fwd[0]
        voxel_thickness[-1] = thick_fwd[-1]
    for slc in range(len(scan_info)):
        scan_info[slc].voxelThickness = voxel_thickness[slc]
    return scan_info
