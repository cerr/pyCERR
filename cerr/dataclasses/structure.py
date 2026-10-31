"""structure module.

Ths structure module defines metadata for segmentation (RTSTRUCT, SEG).
The metadata are attributes of the Structre class.
This module also defines routines for transforming and
accessing the Structure metadata in CERR coordinate system and
to convert images to real world units.

"""

from dataclasses import dataclass, field
from typing import List
import numpy as np
import os
from pydicom import dcmread
import cerr.dataclasses.scan as scn
from cerr.utils import uid
import cerr.contour.rasterseg as rs
import nibabel as nib
import SimpleITK as sitk
from skimage import measure
from datetime import datetime
from pydicom.uid import generate_uid
import json
from cerr.radiomics.preprocess import imgResample3D
import cerr.utils.mask as maskUtils
import warnings
from cerr.contour.polyline_smoothing import bspline_smooth
import copy


def get_empty_list():
    """Return an empty list used as a default factory for dataclass fields.

    Returns:
        list: An empty list.
    """
    return []

def get_empty_np_array():
    """Return an empty 3-D NumPy array used as a default factory for dataclass fields.

    Returns:
        np.ndarray: An empty array with shape (0, 0, 0).
    """
    return np.empty((0,0,0))

@dataclass
class Structure:
    """This class defines data object for volumetric segmentation. The metadata can be populated from DICOM, NifTi and
    numpy arrays.

    Attributes:
        patientName (str): Patient's name.
        structureName (str): Structure's name.
        ROIInterpretedType (str): maps to DICOM tag (3006,00A4).
        numberOfScans (int): Number of scan slices containing segmentation.
        dateWritten (str): Date structure was created. Corresponds to DICOM tag (3006,0008) StructureSetDate.
        structureColor (List): rgb triplet representing the color for this structure
        structureDescription (str): Description of the structure. DICOM SeriesDescription.
        roiGenerationAlgorithm (str) = Type of algorithm used to generate ROI. DICOM tag (3006,0036).
                                        Permitted values are AUTOMATIC, SEMIAUTOMATIC and MANUAL
        roiGenerationDescription (str): User-defined description of technique used to generate ROI. DICOM tag (3006,0038).
        contour (List): List of contours including segmentation x,y,z CERR virtual coordinates per scan slice.
                        The ith entry in the list corresponds to the ith slice of the associated scanArray.
        rasterSegments (np.ndarray):  Numpy array of size numSegments x 10. The columns of this array are
                                      z-value, y-value, x segment start, x segment stop, x increment, slice, row,
                                      column start, column stop, voxel thickness for that slice.
                                      Each row represents a scan segment.
        strUID (str): unique identifier for structure object
        assocScanUID (str): unique identifier for the scan associated with the structure object.
        structSetSopInstanceUID: str = ""
        referencedFrameOfReferenceUID (str): UID for frame of reference
        referencedSeriesUID (str): UID of structure series i.e. DICOM SeriesInstanceUID
        structureFileName (str): Structure file name
        manufacturerModelName (str): Manufacturer model name
        writer (str): Manufacturer in DICOM terms
        structureFileFormat (str): File format from which structure's metadata was populated.
                                   Permitted values are "RTSTRUCT", "NPARRAY", "NIFTI".
        deIdentificationMethod (str): Indicates whether patient identity has been removed.
        deidentificationMethodDescription (np.array): codes that specifies the methods used to de-identify patient data
    """

    roiNumber: int = 0
    patientName: str = ""
    structureName: str = ""
    ROIInterpretedType: str = ""
    structureFormat: str = ""
    numberOfScans: int = 0
    maximumNumberScans: int = 0
    maximumPointsPerSegment: int = 0
    maximumSegmentsPerScan: int = 0
    structureEdition: str = ""
    writer: str = ""
    manufacturerModelName: str = ""
    dateWritten: str = ""
    structureColor: List = field(default_factory=get_empty_np_array)
    structureDescription: str = ""
    roiGenerationAlgorithm: str = ""
    roiGenerationDescription: str = ""
    studyNumberOfOrigin: str = ""
    contour: List = field(default_factory=get_empty_np_array)
    rasterSegments: np.ndarray = field(default_factory=get_empty_np_array)
    DSHPoints: np.ndarray = field(default_factory=get_empty_np_array)
    orientationOfStructure: str = ""
    transferProtocol: str = ""
    visible: bool = True
    strUID: str = ""
    assocScanUID: str = ""
    structSetSopInstanceUID: str = ""
    rasterized: bool = False
    referencedFrameOfReferenceUID: str = ""
    referencedSeriesUID: str = ""
    structureFileName: str = ""
    structureFileFormat: str = ""
    deIdentificationMethod: str = ''
    deidentificationMethodDescription: np.array = field(default_factory=get_empty_np_array)


    def __getitem__(self, key):
        """Return the value of the attribute identified by *key*.

        Args:
            key (str): Name of the attribute to retrieve.

        Returns:
            object: Value of the requested attribute.
        """
        return getattr(self, key)

    def __setitem__(self, key, value):
        """Set the attribute identified by *key* to *value*.

        Args:
            key (str): Name of the attribute to set.
            value (object): Value to assign to the attribute.
        """
        return setattr(self, key, value)

    def saveNii(self, niiFileName, planC):
        """ Routine to save pyCERR Structure object to NifTi file

        Args:
            niiFileName (str): File name including the full path to save the pyCERR scan object to NifTi file.
            planC (cerr.plan_container.PlanC): pyCERR plan container object.

        Returns:
            int: 0 when NifTi file is written successfully.
        """

        img = self.getSitkImage(planC)
        sitk.WriteImage(img, niiFileName)

        return 0

        # str_num = getStructNumFromUID(self.strUID, planC)
        # scan_num = scn.getScanNumFromUID(self.assocScanUID,planC)
        # affine3M = planC.scan[scan_num].getNiiAffine()
        # mask3M = rs.getStrMask(str_num,planC)
        # mask3M = np.moveaxis(mask3M,[0,1],[1,0])
        # # https://neurostars.org/t/direction-orientation-matrix-dicom-vs-nifti/14382/2
        # # dcmImgOri = planC.scan[scan_num].scanInfo[0].imageOrientationPatient
        # # slice_normal = dcmImgOri[[1,2,0]] * dcmImgOri[[5,3,4]] \
        # #        - dcmImgOri[[2,0,1]] * dcmImgOri[[4,5,3]]
        # # zDiff = np.matmul(slice_normal, planC.scan[scan_num].scanInfo[1].imagePositionPatient) \
        # #         - np.matmul(slice_normal, planC.scan[scan_num].scanInfo[0].imagePositionPatient)
        # # ippDiffV = planC.scan[scan_num].scanInfo[1].imagePositionPatient - planC.scan[scan_num].scanInfo[0].imagePositionPatient
        # if scn.flipSliceOrderFlag(planC.scan[scan_num]): # np.all(np.sign(zDiff) < 0):
        #     #if not planC.scan[scan_num].isCerrSliceOrderMatchDcm():
        #     mask3M = np.flip(mask3M,axis=2)
        # str_img = nib.Nifti1Image(mask3M.astype('uint16'), affine3M)
        # nib.save(str_img, niiFileName)

    def convertDcmToCerrVirtualCoords(self,planC):
        """Routine to convert x,y,z coordinates of segmentation from DICOM to pyCERR virtual coordinates. More information
            about virtual coordinates is on the Wiki https://github.com/cerr/pyCERR/wiki/Coordinate-system

        Args:
            planC (cerr.plan_container.PlanC): pyCERR's plan container object (for the associated scan).

        Returns:
            Structure: self, with contour points converted (unchanged if the associated scan is not found).
        """

        assocScanUID = self.assocScanUID
        scan_num = scn.getScanNumFromUID(assocScanUID,planC)
        if scan_num == None:
            return self
        im_to_virtual_phys_transM = planC.scan[scan_num].Image2VirtualPhysicalTransM
        im_to_phys_transM = planC.scan[scan_num].Image2PhysicalTransM
        position_matrix_inv = np.linalg.inv(im_to_phys_transM)
        _,_,zValsV = planC.scan[scan_num].getScanXYZVals()
        isPhysicalCoords = self.structureFileFormat in ["RTSTRUCT", "NPARRAY", "NIFTI"]
        scan_sop_inst_list = np.array([scan_info.sopInstanceUID for scan_info in planC.scan[scan_num].scanInfo])
        numSlcs = len(planC.scan[scan_num].scanInfo)
        for ctr_num,contour in enumerate(self.contour):
            if np.any(contour.segments):
                if isPhysicalCoords:
                    tempa = np.hstack((contour.segments, np.ones((contour.segments.shape[0], 1))))
                    tempa = np.matmul(position_matrix_inv, tempa.T)
                    # Round the z-coordinates (slice) of 'tempa'
                    tempa[2, :] = np.round(tempa[2, :])
                else: # image coords
                    slcNum = np.argwhere(scan_sop_inst_list == contour.referencedSopInstanceUID)
                    slcNum = slcNum[0,0]
                    if scn.flipSliceOrderFlag(planC.scan[scan_num]):
                        slcNum = numSlcs - slcNum - 1
                    #tempa = np.hstack((contour.segments, np.ones((contour.segments.shape[0], 1))))
                    #tempa[:, 2] = slcNum
                    #tempa = np.matmul(im_to_phys_transM, tempa.T)
                    tempa = contour.segments
                    tempa[:,2] = slcNum
                    tempa = np.hstack((tempa, np.ones((contour.segments.shape[0], 1)))).T

                tempb = np.matmul(im_to_virtual_phys_transM, tempa)
                tempb = tempb[:3,:].T
                self.contour[ctr_num].segments = tempb

        # Sort contours per CT slices
        dcm_contour_list = self.contour
        contr_sop_inst_list = np.array([c.referencedSopInstanceUID for c in dcm_contour_list])
        scan_info = planC.scan[scan_num].scanInfo
        #scan_sop_inst_list = np.array([s.sopInstanceUID for s in scan_info])
        num_slices = len(planC.scan[scan_num].scanInfo)
        contour_list = np.empty(num_slices,Contour)

        # For multi-frame images (e.g. Enhanced PET) every slice belongs to the same
        # SOP Instance, so the referenced SOP Instance UID cannot identify a slice and
        # contours must be matched by their z-coordinate instead.
        sopIdentifiesSlice = len(np.unique(scan_sop_inst_list)) == num_slices

        for slc_num in range(num_slices):
            contour_list[slc_num] = []
            scan_sop_inst = planC.scan[scan_num].scanInfo[slc_num].sopInstanceUID
            if scan_sop_inst != "" and sopIdentifiesSlice:
                seg_matches = np.where(contr_sop_inst_list == scan_sop_inst)
            else:
                seg_matches = [[]]
            if scan_sop_inst == "" or not sopIdentifiesSlice or len(seg_matches[0]) == 0:
                matches = []
                for iCtr,ctr in enumerate(dcm_contour_list):
                    if np.all((ctr.segments[:,2] - zValsV[slc_num])**2 < 1e-5):
                        matches.append(iCtr)
                seg_matches = (np.asarray(matches,dtype='int64'),)
            segments = []
            for seg_num in seg_matches[0]: # 0 for 1-d array. we only care about the 1st dim
                segment = Segment()
                segment.points = dcm_contour_list[seg_num].segments
                segments.append(segment)
            if np.any(segments):
                contour = Contour()
                contour.segments = segments
                contour.referencedSopInstanceUID = dcm_contour_list[seg_num].referencedSopInstanceUID
                contour.referencedSopClassUID = dcm_contour_list[seg_num].referencedSopClassUID
                contour_list[slc_num] = contour
        self.contour = contour_list
        return self

    def getStructureAssociatedScan(self, planC):
        """
        Args:
            planC (cerr.plan_container.PlanC): pyCERR's plan container object

        Returns:
            int: associated scan index for structure object based on the scan UID associated with
                the structure.
        """

        # Preallocate memory
        scanUID = [None] * len(planC.scan)

        # Get all associated scan UID from structures
        allAssocScanUID = [struct['assocScanUID'] for struct in planC.structure]

        # Get the scan UID from the scan field under planC
        scanUID = [scan['scanUID'] for scan in planC.scan]

        # Get associated scan UID's
        assocScanUID = self['assocScanUID']

        # Match all the UID to check which scan the structure belongs to.
        assocScans = [i for i, x in enumerate(scanUID) if x == assocScanUID]

        return assocScans[0]
    
    def getSitkImage(self, planC):
        """ Routine to convert pyCERR Structure object to SimpleITK Image object

        Args:
            planC (cerr.plan_container.PlanC): pyCERR's plan container object.

        Returns:
            sitk.Image: SimpleITK Image with value of 1 assigned to segmented pixels

        """
        mask3M = rs.getStrMask(self, planC)
        assocScanNum = scn.getScanNumFromUID(self.assocScanUID, planC)
        img = createSitkImage(mask3M, assocScanNum, planC)
        return img


    def getContourPolygons(self, planC, rcsFlag=False, dicomFlag=False):
        """This routine returns the list of polygonal coordinates for all the segments of input structutre.

        Args:
            planC (cerr.plan_container.PlanC): pyCERR's plan container object
            rcsFlag (bool): optional, flag to return polygonal coordinates in row,col,slc units.
                            By default, the polygonal coordinates are returned in physical units of cm.
            dicomFlag (bool): optional, flag to return polygonal coordinates in DICOM coordinate system and units of mm.

        Returns:
            list: list of nx3 arrays corresponding to polygonal segments, where n is the number of points in that segment,
                the columns of each array are x,y,z coordinates in physical units of cm or r,c,s units.

        """
        assocScanNum = scn.getScanNumFromUID(self.assocScanUID, planC)
        # Transformation matrix to convert to DICOM coordinates
        Image2VirtualPhysicalTransM = planC.scan[assocScanNum].Image2VirtualPhysicalTransM
        Image2PhysicalTransM = planC.scan[assocScanNum].Image2PhysicalTransM
        transM = np.matmul(Image2PhysicalTransM, np.linalg.inv(Image2VirtualPhysicalTransM))
        transM[:,:3] = transM[:,:3] * 10 # cm to mm
        numSlcs = len(self.contour)
        polygons = []
        sopInstanceUIDList = []
        sopClassUIDList = []
        for slc in range(numSlcs):
            if self.contour[slc]:
                sopInstanceUID = planC.scan[assocScanNum].scanInfo[slc].sopInstanceUID
                sopClassUID = planC.scan[assocScanNum].scanInfo[slc].sopClassUID
                for seg in self.contour[slc].segments:
                    if rcsFlag:
                        rowV, colV = rs.xytom(seg.points[:,0], seg.points[:,1],slc,planC, assocScanNum)
                        pts = np.array((rowV, colV, slc*np.ones_like(rowV)), dtype=np.float64).T
                    else:
                        pts = seg.points.copy()
                    if dicomFlag:
                        tempPtsM = np.hstack((pts, np.ones((pts.shape[0], 1))))
                        tempPtsM = np.matmul(transM, tempPtsM.T)
                        pts = np.round(tempPtsM[:3,:].T, 10)
                    polygons.append(pts)
                    sopInstanceUIDList.append(sopInstanceUID)
                    sopClassUIDList.append(sopClassUID)
        return polygons, sopInstanceUIDList, sopClassUIDList


    def getStructDict(self):
        """ Routine to get dictionary representation of structure metadata

        Returns:
            dict: fields of the dictionary are attributes of the Structure object.

        """

        structDict = self.__dict__.copy()
        contourList = []
        for ctr in structDict['contour']:
            if ctr:
                ctrDict = ctr.__dict__.copy()
                segList = []
                for seg in ctrDict['segments']:
                    segList.append(seg.__dict__.copy())
                ctrDict['segments'] = segList
                contourList.append(ctrDict)
            else:
                contourList.append([])
        structDict['contour'] = contourList
        return structDict

    def saveJson(self, jsonFileName, planC):
        """Serialize this structure to a JSON string.

        Args:
            jsonFileName (str): Currently unused; nothing is written. Use the module-level
                :func:`saveJson` to write structures to a file.
            planC (cerr.plan_container.PlanC): Currently unused.

        Returns:
            str: The structure as indented JSON.
        """
        #ctrSeq = rtstruct_iod.getROIContourSeq([0], planC)
        return json.dumps(self, ensure_ascii=False, indent=4, cls=jsonSerializeStruct)
        #strList = getJsonList(self, planC)
        #with open(jsonFileName, 'w', encoding='utf-8') as f:
        #    json.dump(strList, f, ensure_ascii=False, indent=4)

    def saveContoursToJson(self, planC, physicalUnitsFlag=True, jsonFileName=''):
        """ Save contour polygons in DICOM coordinate system to a json file.

        Args:
            planC (cerr.plan_container.PlanC): pyCERR's plan container object
            physicalUnitsFlag (bool): Flag to save coordinates in Physical units.
            jsonFileName (str): file name to write JSON.
                if empty, Only the JSON-formatted string is returned in-memory.

        Returns:
            str: JSON-formatted string containing the contour metadata.
        """

        assocScanNum = scn.getScanNumFromUID(self.assocScanUID, planC)
        # Transformation matrix to convert to DICOM coordinates
        Image2VirtualPhysicalTransM = planC.scan[assocScanNum].Image2VirtualPhysicalTransM
        Image2PhysicalTransM = planC.scan[assocScanNum].Image2PhysicalTransM
        transM = np.matmul(Image2PhysicalTransM, np.linalg.inv(Image2VirtualPhysicalTransM))
        transM[:,:3] = transM[:,:3] * 10 # cm to mm
        virt2ImTransM = np.linalg.inv(Image2VirtualPhysicalTransM)

        ctrList = []
        for ctr in self.contour:
            if hasattr(ctr, 'segments'):
                segList = []
                for seg in ctr.segments:
                    tempPtsM = seg.points.copy()
                    # Append 1st point to make it a closed planar
                    if tempPtsM.shape[0] > 1 and not np.all(tempPtsM[0,:] == tempPtsM[-1,:]):
                        tempPtsM = np.vstack([tempPtsM, tempPtsM[0,:]])
                    tempPtsM = np.hstack((tempPtsM, np.ones((tempPtsM.shape[0], 1))))
                    if physicalUnitsFlag:
                        tempPtsM = np.matmul(transM, tempPtsM.T)
                    else:
                        # Convert to voxel units
                        tempPtsM = np.matmul(virt2ImTransM, tempPtsM.T)
                    segList.append(np.round(tempPtsM[:3,:].T, 10).tolist())
                ctrDict = {}
                ctrDict['segments'] = segList
                ctrDict['referencedSopInstanceUID'] = ctr.referencedSopInstanceUID
                ctrDict['referencedSopClassUID'] = ctr.referencedSopClassUID
                ctrList.append(ctrDict)

        strDict = {}
        strDict['contour'] = ctrList
        strDict['name'] = self.structureName
        strDict['color'] = self.structureColor
        strDict['referencedFORUID'] = self.referencedFrameOfReferenceUID
        strDict['referencedSeriesUID'] = self.assocScanUID[3:]

        if jsonFileName:
            with open(jsonFileName, 'w', encoding='utf-8') as f:
                json.dump(strDict, f, ensure_ascii=False, indent=4)

        jsonString = json.dumps(strDict, ensure_ascii=False, indent=4)

        return jsonString


@dataclass
class Contour:
    """This class defines data object for storing segmented contours. The metadata can be populated from DICOM, NifTi and
    numpy arrays.

    Attributes:
        referencedSopInstanceUID (str): Instance UID of associated image slice.
        referencedSopClassUID (str): Class UID of associated image slice.
        segments (np.array): array of segments.

    """

    referencedSopInstanceUID: str = ""
    referencedSopClassUID: str = ""
    segments: np.array = field(default_factory=get_empty_np_array)

@dataclass
class Segment:
    """This class defines data object for storing contour segments.

    Attributes:
        points (numpy.ndarray): (n X 3) array containing x,y,z coordinates of the segment in pyCERR virtual coordinate system.

    """

    points: np.ndarray = field(default_factory=get_empty_np_array)

def _toJsonNative(obj):
    """Convert numpy and pydicom values that json cannot encode to native types.

    Structure metadata reaches the JSON encoders from several loaders, and not
    all of them produce plain Python values: a color triplet may hold
    ``np.int64``, a field restored from HDF5 may be an ``ndarray``, and a DICOM
    SEG display color is a pydicom ``MultiValue``.

    Args:
        obj: value the encoder could not serialize.

    Returns:
        A JSON-serializable equivalent, or ``None`` if ``obj`` is not one of the
        handled types (the caller then raises as before).
    """
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    # pydicom MultiValue and similar non-list sequences (str is already native)
    if hasattr(obj, '__iter__') and hasattr(obj, '__len__') and not isinstance(obj, (str, bytes, dict)):
        return list(obj)
    return None


class jsonSerializeSegment(json.JSONEncoder):
    def default(self, segObj):
        """Serialize a :class:`Segment` instance to a JSON-compatible dictionary.

        Args:
            segObj (Segment): Segment object to serialize.

        Returns:
            dict: Dictionary with a ``points`` key containing the serialized
                contour point coordinates.

        Raises:
            TypeError: When *segObj* is not a :class:`Segment` instance.
        """
        segDict = {}
        if not segObj:
            segDict['points'] = ''
        if isinstance(segObj, Segment):
            segDict['points'] = segObj.points.tolist()
            return segDict
        native = _toJsonNative(segObj)
        if native is not None:
            return native
        type_name = segObj.__class__.__name__
        raise TypeError("Unexpected type {0}".format(type_name))

class jsonSerializeContour(json.JSONEncoder):
    def default(self, ctrObj):
        """Serialize a :class:`Contour` instance to a JSON-compatible dictionary.

        Args:
            ctrObj (Contour): Contour object to serialize.

        Returns:
            dict: Dictionary containing ``referencedSopClassUID``,
                ``referencedSopInstanceUID``, and ``segments`` keys.

        Raises:
            TypeError: When *ctrObj* is not a :class:`Contour` instance.
        """
        ctrDict = {}
        if isinstance(ctrObj, Contour):
            ctrDict['referencedSopClassUID'] = ctrObj.referencedSopClassUID
            ctrDict['referencedSopInstanceUID'] = ctrObj.referencedSopInstanceUID
            segList = []
            for seg in ctrObj.segments:
                segList.append(json.dumps(seg, cls=jsonSerializeSegment))
            ctrDict['segments'] = segList
            return ctrDict
        native = _toJsonNative(ctrObj)
        if native is not None:
            return native
        type_name = ctrObj.__class__.__name__
        raise TypeError("Unexpected type {0}".format(type_name))

fieldsList = ['structureName', 'patientName', 'assocScanUID', 'strUID',
              'ROIInterpretedType', 'structureColor',
              'roiGenerationDescription', 'roiGenerationAlgorithm',
              'structSetSopInstanceUID', 'referencedFrameOfReferenceUID',
              'structureFileFormat']

class jsonSerializeStruct(json.JSONEncoder):
    def default(self, strObj):
        """Serialize a :class:`Structure` instance to a JSON-compatible dictionary.

        Only the fields listed in ``fieldsList`` are exported together with the
        nested contour data.

        Args:
            strObj (Structure): Structure object to serialize.

        Returns:
            dict: Dictionary whose keys are the fields from ``fieldsList`` plus
                a ``contour`` list of serialized contour entries.

        Raises:
            TypeError: When *strObj* is not a :class:`Structure` instance.
        """
        strDict = {}
        if isinstance(strObj, Structure):
            for fld in fieldsList:
                strDict[fld] = getattr(strObj, fld)
            ctrList = []
            for ctr in strObj.contour:
                if isinstance(ctr, Contour):
                    ctrList.append(json.dumps(ctr, cls=jsonSerializeContour))
                else:
                    ctrList.append('')
            strDict['contour'] = ctrList
            return strDict
        # Fields such as structureColor may hold numpy or pydicom values; the
        # encoder calls default() again for each one it cannot encode.
        native = _toJsonNative(strObj)
        if native is not None:
            return native
        type_name = strObj.__class__.__name__
        raise TypeError("Unexpected type {0}".format(type_name))

def getJsonList(structNumV, planC):
    """Return a JSON-formatted string (or list of strings) for the specified structures.

    Args:
        structNumV (Structure, int, float, np.integer, np.floating, or list):
            A single :class:`Structure` object, a scalar structure index, or a
            list of indices into ``planC.structure``.
        planC (cerr.plan_container.PlanC): pyCERR's plan container object.

    Returns:
        str or list[str]: A JSON-formatted string when *structNumV* is a
            :class:`Structure` object, otherwise a list of JSON-formatted
            strings—one per requested structure index.
    """
    if isinstance(structNumV, (Structure)):
        return json.dumps(structNumV, ensure_ascii=False, indent=4, cls=jsonSerializeStruct)
    else:
        if isinstance(structNumV, (int, float, np.integer, np.floating)):
            structNumV = [structNumV]
        strList = []
        for strNum in structNumV:
            strObj = planC.structure[strNum]
            strList.append(json.dumps(strObj, ensure_ascii=False, indent=4, cls=jsonSerializeStruct))
        return strList

def saveJson(structNumV, jsonFileName, planC):
    """Write structures to a JSON file (read back with :func:`importJson`).

    Args:
        structNumV (List): List of structure indices to export to JSON format.
        jsonFileName (str): JSON file name.
        planC (cerr.plan_container.PlanC): pyCERR's plan container object

    Returns:
        None
    """

    strList = getJsonList(structNumV, planC)
    with open(jsonFileName, 'w', encoding='utf-8') as f:
        json.dump(strList, f, ensure_ascii=False, indent=4)

def importJson(planC, strList=None, jsonFileName=None):
    """

    Args:
        planC (cerr.plan_container.PlanC): pyCERR's plan container object.
        strList (list of structures): (optional) list of structure metadata imported from json.
                                      Required when jsonFileName is None.
        jsonFileName: (optional) JSON file name containing structure metadata.
                      Required when strList is None.

    Returns:
        cerr.plan_container.PlanC: pyCERR's plan container object.
    """

    if jsonFileName:
        with open(jsonFileName, 'r', encoding='utf-8') as f:
            strList = json.load(f)
    elif strList:
        pass
    else:
        return 'Provide filepath or strList'
    strUIDs = [s.strUID for s in planC.structure]
    for strJsonObj in strList:
        strJsonObj = json.loads(strJsonObj)
        if strJsonObj['strUID'] in strUIDs:
            warnings.warn("Structure " + strJsonObj['strUID'] + " not imported from JSON as it already exists in planC")
            continue
        strObj = Structure()
        for fld in fieldsList:
            setattr(strObj, fld, strJsonObj[fld])
        ctrList = strJsonObj['contour']
        num_contours = len(ctrList)
        contour_list = np.empty(num_contours,Contour)
        for ctr_num, ctr in enumerate(ctrList):
            if not ctr:
                contour_list[ctr_num] = []
                continue
            ctr = json.loads(ctr)
            ctrObj = Contour()
            if 'segments' not in ctr:
                continue
            segList = ctr['segments']
            segments = []
            for seg in segList:
                seg = json.loads(seg)
                segment = Segment()
                segment.points = np.asarray(seg['points'])
                segments.append(segment)
            ctrObj.segments = segments
            ctrObj.referencedSopClassUID = ctr['referencedSopClassUID']
            ctrObj.referencedSopInstanceUID = ctr['referencedSopInstanceUID']
            contour_list[ctr_num] = ctrObj
        strObj.contour = contour_list
        planC.structure.append(strObj)
        planC.structure[-1].rasterSegments = rs.generateRastersegs(planC.structure[-1], planC)

    return planC


def parseContours(contour_seq):
    """This routine parses the ContourSequence metadata from DICOM and returns a list of pyCERR Contour objects.

    Args:
        contour_seq (pydicom.dataset.Dataset): Pydicom Dataset object for ContourSequence, DICOM tag (3006,0040).

    Returns:
        List[cerr.dataclasses.structure.Contour]: list of pyCERR Contour objects
    """

    num_contours = len(contour_seq)
    contour_list = np.empty(num_contours,Contour)
    for ctr_num,contr in enumerate(contour_seq):
        sop_instance_uid = ""
        sop_class_uid = ""
        if  hasattr(contr,"ContourImageSequence"):
            ref_seq = contr.ContourImageSequence #
            sop_instance_uid = ref_seq[0].ReferencedSOPInstanceUID
            sop_class_uid = ref_seq[0].ReferencedSOPClassUID
        geometry_type = contr.ContourGeometricType
        num_pts = contr.NumberOfContourPoints
        contour_data = contr.ContourData
        contour_data = np.transpose(np.reshape(contour_data,(3,num_pts),order="F"))
        contour_data = contour_data / 10
        if not np.array_equal(contour_data[0,:],contour_data[-1,:]):
            contour_data = np.vstack((contour_data,contour_data[0,:]))
        contour = Contour()
        contour.referencedSopClassUID = sop_class_uid
        contour.referencedSopInstanceUID = sop_instance_uid
        contour.segments = contour_data
        contour_list[ctr_num] = contour
    return contour_list


def loadStructure(file_list):
    """This routine parses a list of DICOM files and imports metadata from RTSTRUCT and SEG modalities
    to a list of pyCERR's Structure objects
    .

    Args:
        file_list (List[str]): List of DICOM file paths.

    Returns:
        List[cerr.dataclasses.structure.Structure]: List of pyCERR's Structure objects.

    """

    struct_list = []
    for file in file_list:
        ds = dcmread(file)
        if ds.Modality == "RTSTRUCT":
            roi_contour_seq = ds.ROIContourSequence
            str_roi_seq = ds.StructureSetROISequence
            roi_obs_seq = ds.RTROIObservationsSequence
            ctrSeqRefRoiNums = np.array([roiCtr.ReferencedROINumber.real for roiCtr in roi_contour_seq])
            obsSeqRefRoiNums = np.array([roiObs.ReferencedROINumber.real for roiObs in roi_obs_seq])
            num_structs = len(roi_contour_seq)
            #for str_num, (roi_contour,str_roi) in enumerate(zip(roi_contour_seq,str_roi_seq)):
            for str_num, str_roi in enumerate(str_roi_seq):
                struct_meta = Structure() #parse_structure_fields(roi_contour_seq,str_roi_seq)
                struct_meta.patientName = str(ds.PatientName)
                if hasattr(ds,"ManufacturerModelName"): struct_meta.manufacturerModelName = ds.ManufacturerModelName
                if hasattr(ds,"Manufacturer"): struct_meta.writer = ds.Manufacturer
                struct_meta.dateWritten = ds.StructureSetDate
                if hasattr(ds,"SeriesDescription"): struct_meta.structureDescription = ds.SeriesDescription
                struct_meta.roiNumber = str_roi.ROINumber.real
                struct_meta.structureName = str_roi.ROIName
                struct_meta.roiGenerationAlgorithm = str_roi.ROIGenerationAlgorithm
                if ("3006","0038") in str_roi:
                    struct_meta.roiGenerationDescription  = str_roi["3006","0038"].value
                ref_FOR_uid = str_roi.ReferencedFrameOfReferenceUID.name
                struct_meta.referencedFrameOfReferenceUID = ref_FOR_uid

                struct_meta.structureFileName = ds.filename
                if hasattr(ds,"DeidentificationMethod"): struct_meta.deIdentificationMethod = ds.DeidentificationMethod
                if hasattr(ds,"DeidentificationMethodCodeSequence"):
                    for deIdMethod in ds.DeidentificationMethodCodeSequence:
                        methodStr = deIdMethod.CodeValue + ': ' + deIdMethod.CodeMeaning
                        struct_meta.deidentificationMethodDescription = np.append(struct_meta.deidentificationMethodDescription, methodStr)

                # Find the matching ROIContourSequence element
                indCtrSeq = ctrSeqRefRoiNums == struct_meta.roiNumber
                indObsSeq = obsSeqRefRoiNums == struct_meta.roiNumber
                roi_contour = roi_contour_seq[np.where(indCtrSeq)[0][0]]
                roi_obs = roi_obs_seq[np.where(indObsSeq)[0][0]]

                if not hasattr(roi_contour,"ContourSequence"):
                    continue
                struct_meta.contour = parseContours(roi_contour.ContourSequence)
                struct_meta.numberOfScans = len(roi_contour.ContourSequence) # number of scan slices
                if hasattr(roi_contour, "ROIDisplayColor"):
                    colorTriplet = roi_contour.ROIDisplayColor
                    struct_meta.structureColor  = [int(val) for val in colorTriplet]
                else:
                    struct_meta.structureColor = getColorForStructNum(str_num)
                struct_meta.ROIInterpretedType = roi_obs.RTROIInterpretedType
                struct_meta.strUID = uid.createUID("structure")
                struct_meta.structSetSopInstanceUID =  ds.SOPInstanceUID.name
                struct_meta.structureFileFormat = "RTSTRUCT"
                #structureColor
                # struct_meta.roiGenerationAlgorithm = str_roi.ROIGenerationAlgorithm
                # if ("3006","0038") in str_roi:
                #     struct_meta.roiGenerationDescription  = str_roi["3006","0038"].value
                # struct_meta.contour = parse_contours(roi_contour.ContourSequence)
                # ref_FOR_uid = str_roi.ReferencedFrameOfReferenceUID
                ref_FOR_seq = ds.ReferencedFrameOfReferenceSequence
                for ref_FOR in ref_FOR_seq:
                    if ref_FOR.FrameOfReferenceUID.name == ref_FOR_uid:
                        struct_meta.assocScanUID = "CT." + ref_FOR.RTReferencedStudySequence[0].RTReferencedSeriesSequence[0].SeriesInstanceUID
                        # Associated scan found. Break out of for loop
                        break
                struct_list.append(struct_meta)
        elif ds.Modality == "SEG":
            # Read segmentation mask
            mask3M = ds.pixel_array
            mask3M = np.transpose(mask3M,[1,2,0])
            numStructs = len(ds.SegmentSequence)
            if hasattr(ds.PerFrameFunctionalGroupsSequence[0], 'SegmentIdentificationSequence'):
                refSegNums = np.array([segId.SegmentIdentificationSequence[0].ReferencedSegmentNumber for segId in ds.PerFrameFunctionalGroupsSequence])
            else:
                #numFrames = len(ds.SharedFunctionalGroupsSequence[0].DerivationImageSequence[0].SourceImageSequence)
                numFrames = len(ds.PerFrameFunctionalGroupsSequence)
                refSegNums = np.array([segId.ReferencedSegmentNumber for segId in ds.SharedFunctionalGroupsSequence[0].SegmentIdentificationSequence] * numFrames)
            for strNum in range(numStructs):
                struct_meta = Structure() #parse_structure_fields(roi_contour_seq,str_roi_seq)
                struct_meta.structureFileFormat = "SEG"
                struct_meta.patientName = str(ds.PatientName)
                struct_meta.writer = ds.Manufacturer
                if hasattr(ds,"SeriesDate"): struct_meta.dateWritten = ds.SeriesDate
                if hasattr(ds,"SeriesDescription"): struct_meta.structureDescription = ds.SeriesDescription
                struct_meta.roiNumber = ds.SegmentSequence[strNum].SegmentNumber
                struct_meta.structureName = ds.SegmentSequence[strNum].SegmentLabel
                struct_meta.numberOfScans = len(ds.PerFrameFunctionalGroupsSequence) # number of scan slices
                struct_meta.strUID = uid.createUID("structure")
                struct_meta.structSetSopInstanceUID =  ds.SOPInstanceUID
                if hasattr(ds.SegmentSequence[strNum], 'SegmentAlgorithmType'):
                    struct_meta.roiGenerationAlgorithm = ds.SegmentSequence[strNum].SegmentAlgorithmType
                if hasattr(ds.SegmentSequence[strNum], 'SegmentAlgorithmName'):
                    struct_meta.roiGenerationDescription  = ds.SegmentSequence[strNum].SegmentAlgorithmName
                if hasattr(ds.SegmentSequence[strNum], 'RecommendedDisplayCIELabValue'):
                    struct_meta.structureColor = ds.SegmentSequence[strNum].RecommendedDisplayCIELabValue
                struct_meta.structureColor = getColorForStructNum(strNum)
                ref_FOR_uid = ds.FrameOfReferenceUID
                refSeriesInstanceUID = ds.ReferencedSeriesSequence[0].SeriesInstanceUID
                struct_meta.assocScanUID = "CT." + refSeriesInstanceUID
                # Segment number
                perFrameSegNum = np.argwhere(refSegNums == ds.SegmentSequence[strNum].SegmentNumber)
                perFrameSegNum = perFrameSegNum[:,0]
                contour_list = np.empty((0),Contour)
                for frameNum in perFrameSegNum:
                    if hasattr(ds.PerFrameFunctionalGroupsSequence[0], 'DerivationImageSequence'):
                        sopInstanceUID = ds.PerFrameFunctionalGroupsSequence[frameNum].DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID
                        sopClassUID = ds.PerFrameFunctionalGroupsSequence[frameNum].DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPClassUID
                    else:
                        sopInstanceUID = ds.SharedFunctionalGroupsSequence[0].DerivationImageSequence[0].SourceImageSequence[frameNum].ReferencedSOPInstanceUID
                        sopClassUID = ds.SharedFunctionalGroupsSequence[0].DerivationImageSequence[0].SourceImageSequence[frameNum].ReferencedSOPClassUID

                    mask2D = mask3M[:,:,frameNum]
                    if not np.any(mask2D):
                        continue

                    contours = measure.find_contours(mask2D == 1, 0.5)
                    num_contours = len(contours)
                    for iContour, contour in enumerate(contours):
                        contObj = Contour()
                        segment = np.empty((contour.shape[0],3))
                        colV = contour[:, 1]
                        rowV = contour[:, 0]
                        slcV = np.ones_like(rowV) # just a paceholder. This is assigned later on based on SOPInstance UID match
                        ptsM = np.asarray((colV,rowV,slcV))
                        ptsM = np.vstack((ptsM, np.ones((1, ptsM.shape[1]))))
                        #ptsM = np.matmul(planC.scan[assocScanNum].Image2PhysicalTransM, ptsM)[:3,:].T
                        contObj.segments = ptsM[:3,:].T
                        contObj.referencedSopInstanceUID = sopInstanceUID
                        contObj.referencedSopClassUID = sopClassUID
                        #contour_list.append(contObj)
                        contour_list = np.append(contour_list,contObj)
                struct_meta.contour = contour_list

                struct_list.append(struct_meta)

    return struct_list

def importNii(file_list, assocScanNum, planC, labels_dict=None):
    """This routine imports segmentation from a list of nii files into planC.

    Args:
        file_list (List or str): List of nii file paths or a string containing path for a single file.
        assocScanNum (int): index of scan in planC to associate the segmentation.
        planC (cerr.plan_container.PlanC): pyCERR's plan container object.
        labels_dict (dict): optional, structure name to label mapping, e.g. {'GTV':1, 'Lung_total': 2}.
            When omitted, every non-zero label in each file is imported as 'Label <value>'.

    Returns:
        cerr.plan_container.PlanC: pyCERR's plan container object
    """

    if isinstance(file_list,str) and os.path.exists(file_list):
        file_list = [file_list]
    struct_list = []
    numStructs = len(planC.structure)
    numAdded = 0
    # Scan grid to resample masks onto (its geometry only: building the scan image is slow)
    scanSize, scanOrigin, scanSpacing, scanDirection = planC.scan[assocScanNum].getSitkGeometry()
    for file in file_list:
        reader = sitk.ImageFileReader()
        reader.SetFileName(file)
        reader.LoadPrivateTagsOn()
        reader.ReadImageInformation()
        image = reader.Execute()

        # Get mask on scan grid
        extrapVal = 0
        resample = sitk.ResampleImageFilter()
        resample.SetSize(scanSize)
        resample.SetOutputOrigin(scanOrigin)
        resample.SetOutputSpacing(scanSpacing)
        resample.SetOutputDirection(scanDirection)
        resample.SetInterpolator(getattr(sitk,'sitkNearestNeighbor'))
        resample.SetDefaultPixelValue(extrapVal)

        imgSize = image.GetSize()
        if len(imgSize) == 3:
            resampMaskImage = resample.Execute(image)
            maskOnScan3M = scn.getCERRScanArrayFromITK(resampMaskImage, assocScanNum, planC)

            all_labels = np.unique(maskOnScan3M)
            all_labels = all_labels[all_labels != 0]
            # Build the names per file: never store them in labels_dict, so one
            # file's labels cannot carry over to the next file or call.
            if labels_dict:
                fileLabels = labels_dict
            else:
                fileLabels = {"Label " + str(label): label for label in all_labels}

            for key, label in fileLabels.items():
                planC = importStructureMask(maskOnScan3M == label, assocScanNum, key, planC, None)

        elif len(imgSize) == 4:
            # Create the filter
            extractFilter = sitk.ExtractImageFilter()
            size3d = list(imgSize)
            size3d[3] = 0
            extractFilter.SetSize(size3d)
            maskList = []
            labelList = []
            for i in range(imgSize[-1]):
                extractFilter.SetIndex([0,0,0,i])
                resampMaskImage = resample.Execute(extractFilter.Execute(image))
                maskOnScan3M = scn.getCERRScanArrayFromITK(resampMaskImage, assocScanNum, planC)
                maskList.append(maskOnScan3M)
                labelList.append(max(np.unique(maskOnScan3M)))

            if labels_dict:
                fileLabels = labels_dict
            else:
                fileLabels = {"Label " + str(label): label for label in labelList}

            for key, label in fileLabels.items():
                ind = labelList.index(label)
                planC = importStructureMask(maskList[ind] == label, assocScanNum, key, planC, None)

    return planC


def importStructureMask(mask3M, assocScanNum, structName, planC, structNum=None):
    """

    Args:
        mask3M (np.ndarray): binary mask for segmentation which is of the same shape as the associated scan
        assocScanNum (int): index of scan object within planC.scan to associate the structure
        structName (str): Name of the structure
        planC (cerr.plan_container.PlanC): pyCERR's container object
        structNum (int or None): optional, index of structure object within planC.structure to replace

    Returns:
        cerr.plan_container.PlanC: pyCERR's container object with updated planC.structure attribute
    """

    # Only voxels == 1 are contoured. Contour just the rows and columns the mask covers
    # (padded by one voxel to account for boundary edges), and only slices it occupies:
    # the same contours as on the whole slice, at a fraction of the cost for large scans.
    binMask3M = np.asarray(mask3M == 1)
    slcHasMask = binMask3M.any(axis=(0, 1))
    rowsV = np.flatnonzero(binMask3M.any(axis=(1, 2)))
    colsV = np.flatnonzero(binMask3M.any(axis=(0, 2)))
    rowMin, colMin = (rowsV[0], colsV[0]) if rowsV.size else (0, 0)
    rowMax, colMax = (rowsV[-1], colsV[-1]) if rowsV.size else (-1, -1)
    paddedMask3M = np.pad(binMask3M[rowMin:rowMax + 1, colMin:colMax + 1, :].astype(np.uint8),
                          ((1, 1), (1, 1), (0, 0)), 'constant', constant_values=0)
    dt = datetime.now()
    if isinstance(structNum,(int, float, np.integer, np.floating)):
        struct_meta = planC.structure[structNum]
    else:
        struct_meta = Structure()
        structNum = len(planC.structure)
        struct_meta.structureColor = getColorForStructNum(structNum)
        struct_meta.strUID = uid.createUID("structure")
        struct_meta.structSetSopInstanceUID = generate_uid()
        struct_meta.assocScanUID = planC.scan[assocScanNum].scanUID
    struct_meta.structureFileFormat = "NPARRAY"
    struct_meta.structureName = structName
    struct_meta.dateWritten = dt.strftime("%Y%m%d")
    struct_meta.roiNumber = ""
    contour_list = np.empty((0),Contour)
    numSlcs = len(planC.scan[assocScanNum].scanInfo)
    for slc in np.flatnonzero(slcHasMask):
        # if upsamplingRate > 1:
        #     img = sitk.GetImageFromArray(paddedMask3M[:,:,slc].astype(float))
        #     resample = sitk.ResampleImageFilter()
        #     # resample.SetOutputDirection(output_direction)
        #     # resample.SetOutputOrigin(output_origin)
        #     # resample.SetOutputSpacing(output_spacing)
        #     origSiz = paddedMask3M[:,:,slc].shape
        #     outputSize = [siz * upsamplingRate for siz in origSiz]
        #     outputSpacing = [siz/upsamplingRate for siz in img.GetSpacing()]
        #     resample.SetReferenceImage(img)
        #     resample.SetSize(outputSize)
        #     resample.SetOutputSpacing(outputSpacing)
        #     resample.SetOutputOrigin(img.GetOrigin())
        #     resample.SetDefaultPixelValue(0)
        #     resample.SetInterpolator(getattr(sitk,upsamplingMethod))
        #     sitkResampImg = resample.Execute(img)
        #     upsampled2M = sitk.GetArrayFromImage(sitkResampImg)
        #     gaussian = sitk.SmoothingRecursiveGaussianImageFilter()
        #     gaussian.SetSigma(outputSpacing[0])
        #     blurImage = gaussian.Execute(sitkResampImg)
        #     blurMask2M = sitk.GetArrayFromImage(blurImage)
        #     contours = measure.find_contours(blurMask2M, 0.5)
        #     origRowV = np.linspace(0,origSiz[0])
        #     origColV = np.linspace(0,origSiz[1])
        #     upsampRowV = np.linspace(0,outputSize[0])
        #     upsampColV = np.linspace(0,outputSize[1])
        # else:
        contours = measure.find_contours(paddedMask3M[:,:,slc] == 1, 0.5)
        if scn.flipSliceOrderFlag(planC.scan[assocScanNum]):
            slcNum = numSlcs - slc - 1
        else:
            slcNum = slc
        # _,_,niiZ = image.TransformIndexToPhysicalPoint((0,0,slc))
        # ind = np.where((zDicomV - niiZ)**2 < slcMatchTol)
        # if len(ind[0]) == 1:
        #     ind = ind[0][0]
        # else:
        #     raise Exception('No matching slices found.')
        sopClassUID = planC.scan[assocScanNum].scanInfo[slc].sopClassUID
        sopInstanceUID = planC.scan[assocScanNum].scanInfo[slc].sopInstanceUID

        num_contours = len(contours)
        for iContour, contour in enumerate(contours):
            contObj = Contour()
            segment = np.empty((contour.shape[0],3))
            # if upsamplingRate > 1:
            #     colV = np.interp(contour[:, 1] , upsampColV, origColV, 0, 0) - 1
            #     rowV = np.interp(contour[:, 0] , upsampRowV, origRowV, 0, 0) - 1
            # else:
            colV = contour[:, 1] - 1 + colMin # - 1 to account for padding, + offset of the cropped region
            rowV = contour[:, 0] - 1 + rowMin
            slcV = np.ones_like(rowV) * slcNum
            ptsM = np.asarray((colV,rowV,slcV))
            ptsM = np.vstack((ptsM, np.ones((1, ptsM.shape[1]))))
            ptsM = np.matmul(planC.scan[assocScanNum].Image2PhysicalTransM, ptsM)[:3,:].T
            contObj.segments = ptsM
            contObj.referencedSopInstanceUID = sopInstanceUID
            contObj.referencedSopClassUID = sopClassUID
            #contour_list.append(contObj)
            contour_list = np.append(contour_list,contObj)
        struct_meta.contour = contour_list
#     struct_meta = structr.load_nii_structure(nii_file_name,assocScanNum,planC,labels_dict)
    numOrigStructs = len(planC.structure)
    if structNum == numOrigStructs:
        planC.structure.append(struct_meta)
    #str_num = len(planC.structure) - 1
    planC.structure[structNum].convertDcmToCerrVirtualCoords(planC)
    planC.structure[structNum].rasterSegments = rs.generateRastersegs(planC.structure[structNum], planC)
    return planC

def _maskToSitkImage(mask3M, assocScanNum, planC):
    """SimpleITK image of a 3D mask in DICOM slice order: uint8 for labels below 256,
    float32 otherwise. Values are truncated to integers, as before.

    The array is cast straight to uint8 when the labels fit, rather than via int64
    """
    maxLabelVal = mask3M.max()
    if maxLabelVal < 256:
        sitkArray = np.transpose(mask3M.astype(np.uint8), (2, 0, 1)) # z,y,x order
    else:
        sitkArray = np.transpose(mask3M.astype(int), (2, 0, 1))
    # CERR slice ordering is opposite of DICOM
    if scn.flipSliceOrderFlag(planC.scan[assocScanNum]):
        sitkArray = np.flip(sitkArray, axis = 0)
    img = sitk.GetImageFromArray(sitkArray)
    if maxLabelVal >= 256:
        img = sitk.Cast(img, sitk.sitkFloat32)
    return img


def createSitkImage(mask3M, assocScanNum, planC):
    """
    Args:
        mask3M (np.ndarray or list): 3D binary or label mask of the same shape as the associated scan,
                            or a list of such 3D masks (written as a multi-component image).
        assocScanNum (int): index of scan object within planC.scan to associate the structure
        planC (cerr.plan_container.PlanC): pyCERR's container object

    Returns:
        SimpleITK.Image: SimpleITK Image
    """

    # Get Image coordinates
    originXyz = list(np.matmul(planC.scan[assocScanNum].Image2PhysicalTransM, np.asarray([0,0,0,1]).T)[:3] * 10)
    xV, yV, zV = planC.scan[assocScanNum].getScanXYZVals()
    dx = np.abs(xV[1] - xV[0]) * 10
    dy = np.abs(yV[1] - yV[0]) * 10
    dz = planC.scan[assocScanNum].getSliceSpacing() * 10
    spacing = [dx, dy, dz]
    img_ori = planC.scan[assocScanNum].scanInfo[0].imageOrientationPatient
    slice_normal = img_ori[[1,2,0]] * img_ori[[5,3,4]] \
                   - img_ori[[2,0,1]] * img_ori[[4,5,3]]
    # Get row-major directions for ITK
    dir_cosine_mat = np.hstack((img_ori.reshape(3,2,order="F"),slice_normal.reshape(3,1)))
    direction = dir_cosine_mat.reshape(9,order='C')

    # 3-d vs 4-d
    if isinstance(mask3M, np.ndarray) and len(mask3M.shape) == 3:
        img = _maskToSitkImage(mask3M, assocScanNum, planC)
        img.SetOrigin(originXyz)
        img.SetSpacing(spacing)
        img.SetDirection(direction)
    else:
        sitkArray = []
        # Extract each 3D slice from the numpy array
        for ind in range(len(mask3M)):
            # Get the 3D slice and convert it to a SimpleITK image
            volImg = _maskToSitkImage(mask3M[ind], assocScanNum, planC)
            volImg.SetOrigin(originXyz)
            volImg.SetSpacing(spacing)
            volImg.SetDirection(direction)
            sitkArray.append(volImg)
        img = sitk.JoinSeries(sitkArray)

    return img


def getColorForStructNum(structNum):
    """This routine returns the rgb color triplet to assign to a new structure object.

    Args:
        structNum (int): index of structure object in planC.structure

    Returns:
        List: rgb triplet
    """

    colorMat = np.array([[ 230,   161,     0],
           [0,   230,     0],
           [230,     0,     0],
           [ 0,   207,   207],
           [172,     0,   172],
           [172,   172,     0],
           [138,   172,   230],
           [184,    57,    57],
           [230,     0,   230],
           [172,   115,     0],
           [ 0,   230,   115],
           [230,   115,   230],
           [115,   230,     0],
           [69,     0,   207],
           [0,   161,    69],
           [161,    69,     0],
           [0,   184,   207],
           [161,     0,   184],
           [207,   138,     0],
           [76,   151,   230],
           [230,    76,    76],
           [230,     0,   207],
           [207,   115,     0],
           [0,   230,    92],
           [207,   138,   207],
           [138,   207,     0],
           [161,    92,   184],
           [138,   207,    46]])
    # cycle colors
    colorIndex = np.mod(structNum, colorMat.shape[0])
    # Native ints, not np.int64: the triplet ends up on Structure.structureColor,
    # which json cannot serialize as numpy scalars.
    return [int(val) for val in colorMat[colorIndex, :]]


def copyToScan(structNum, scanNum, planC):
    """This routine copies structure object at index structNum to scan objact at index scanNum in planC.scan.

    Args:
        structNum (int): index of structure object in planC.structure
        scanNum (int): index of scan object in planC.scan
        planC (cerr.plan_container.PlanC): pyCERR's planc ontainer object

    Returns:
        cerr.plan_container.PlanC): updated planC with new planC.structure element associated with scanNum

    """

    # Get associated scan number for structNum
    origScanNum = scn.getScanNumFromUID(planC.structure[structNum].assocScanUID, planC)
    mask3M = rs.getStrMask(structNum,planC)
    # Get x,y,z, grid for the original scan
    xOrigV, yOrigV, zOrigV = planC.scan[origScanNum].getScanXYZVals()
    # Get x,y,z grid for the new scan
    xNewV, yNewV, zNewV = planC.scan[scanNum].getScanXYZVals()
    # Interpolate mask from original scan to the new scan
    extrapVal = 0
    newMask3M = imgResample3D(mask3M.astype(float), xOrigV, yOrigV, zOrigV, xNewV, yNewV, zNewV, 'sitkLinear',extrapVal) >= 0.5
    structName = planC.structure[structNum].structureName
    structNum = None
    planC = importStructureMask(newMask3M, scanNum, structName, planC, structNum)
    return planC


def getStructNumFromUID(assocStrUID, planC) -> int:
    """This routine returns the index of the planC.structure element corresponding to the input pyCERR's structure UID

    Args:
        assocStrUID (str): UID of the structure object
        planC (cerr.plan_container.PlanC): pyCERR's plan container object

    Returns:
        int: Index of the planC.structure element corresponding to the input UID
             None when there is no matching element in planC.structure corresponding to the input UID.
    """

    uid_list = [s.strUID for s in planC.structure]
    if assocStrUID in uid_list:
        return uid_list.index(assocStrUID)
    else:
        return None

def getStructNumFromSOPInstanceUID(assocStrUID,planC) -> int:
    """This routine returns the index of the planC.structure element corresponding to the input SOP Instance UID

    Args:
        assocStrUID (str): SOP Instance UID of the structure object
        planC (cerr.plan_container.PlanC): pyCERR's plan container object

    Returns:
        int: Index of the planC.structure element corresponding to the input UID
             None when there is no matching element in planC.structure corresponding to the input SOP Instance UID.
    """

    uid_list = [s.structSetSopInstanceUID for s in planC.structure]
    if assocStrUID in uid_list:
        return uid_list.index(assocStrUID)
    else:
        return None

def calcIsocenter(strNum, planC):
    """This routine calculates the isocenter of the input structure index in planC.structure

    Args:
        strNum (int): Index of structure object in planC.structure
        planC (cerr.plan_container.PlanC): pyCERR's plan container

    Returns:
        List: x,y,z coordinates in pyCERR's virtual coordinate system for the isocenter.
    """

    assocScanNum = scn.getScanNumFromUID(planC.structure[strNum].assocScanUID, planC)
    mask3M = rs.getStrMask(strNum,planC)
    rV, cV, sV = np.where(mask3M)
    midSliceInd = int(np.round(sV.mean()))
    midRowInd = int(np.round(rV.mean()))
    midColInd = int(np.round(cV.mean()))
    # store isocenter to update viewer to display the central slice later on
    xV, yV, zV = planC.scan[assocScanNum].getScanXYZVals()
    isocenter = [xV[midColInd], yV[midRowInd], zV[midSliceInd]]
    return isocenter

def getMatchingIndex(structName, strList, matchCriteria='exact'):
    """This routine returns the index of element/s from the list of structure names that match the input name(s).

    Args:
        structName (str or list[str]): Structure name, or list of structure names, to find matches for.
        strList: List of structure names
        matchCriteria: Criteria used to find the match
            'EXACT' - returns indices of exact matches
            'FIRSTCHARS' - returns indices where first characters of elements in the list match input structName
            other - returns indices where elements in the list contain input structName as a substring

    Returns:
        list[int]: Indices of matching names, in order of the input names, without duplicates
            (empty when nothing matches). Matching is case-insensitive.

    Example:
        ::

            from cerr.dataclasses import structure as cerrStr

            names = [s.structureName for s in planC.structure]
            structNum = cerrStr.getMatchingIndex('GTV-1', names, 'exact')[0]

    """

    if isinstance(structName, str):
        nameList = [structName]
    else:
        nameList = list(structName)

    indMatchV = []
    for name in nameList:
        if matchCriteria.upper() == 'EXACT':
            matches = [i for i, s in enumerate(strList) if s.lower() == name.lower()]
        elif matchCriteria.upper() == 'FIRSTCHARS':
            matches = [i for i, s in enumerate(strList) if s.lower().startswith(name.lower())]
        else:
            # implementation for 'contains' match criteria
            matches = [i for i, s in enumerate(strList) if name.lower() in s.lower()]
        for i in matches:
            if i not in indMatchV:
                indMatchV.append(i)
    return indMatchV


def resolveStructRef(struct, planC):
    """Resolve a structure reference (index or name) to its index in planC.

    Args:
        struct (int or str): Either an index into ``planC.structure``, or a
            ``structureName`` to look up (case-insensitive).
        planC (cerr.plan_container.PlanC): pyCERR's plan container object.

    Returns:
        int: Index into ``planC.structure``.
    """
    if isinstance(struct, str):
        strList = [s.structureName for s in planC.structure]
        matches = getMatchingIndex(struct, strList, 'exact')
        if not matches:
            raise ValueError("No structure named '%s' found in "
                             "planC.structure." % struct)
        if len(matches) > 1:
            raise ValueError("Multiple structures named '%s' found in "
                             "planC.structure: indices %s." % (struct, matches))
        return matches[0]
    return int(struct)


def getClosedMask(structNum, structuringElementSizeCm, planC, saveFlag=False,\
              replaceFlag=None, procSructName=None):
    """
    Function for morphological closing and hole-filling for binary masks

    Args:
        structNum : int for index of structure in planC.
        structuringElementSizeCm : float for size of structuring element for closing in cm
        planC: pyCERR plan container object.
        saveFlag: [optional, default=False] bool flag for saving processed mask to planC.
        replaceFlag: [optional, default=False] bool flag for replacing input mask with
                    processed mask in planC.
        procSructName: [optional, default=None] string for output structure name.
                      Original structure name is used if None.

    Returns:
        filledMask3M: np.ndarray(dtype=bool) for filled mask.
        planC: pyCERR plan container object.
    """

    # Get binary mask of structure
    mask3M = rs.getStrMask(structNum,planC)

    # Get mask resolution
    assocScanNum = scn.getScanNumFromUID(planC.structure[structNum].assocScanUID,\
                                              planC)
    inputResV = planC.scan[assocScanNum].getScanSpacing()

    filledMask3M = maskUtils.closeMask(mask3M,inputResV,structuringElementSizeCm)

    # # Create structuring element
    # structuringElement = createStructuringElement(structuringElementSizeCm,\
    #                                               inputResV, dimensions=3)
    #
    # # Apply morphological closing
    # closedMask3M = morphologicalClosing(mask3M, structuringElement)
    #
    # # Fill any remaining holes
    # filledMask3M = fillHoles(closedMask3M)

    # Save to planC
    if saveFlag:
        if procSructName is None:
            procSructName = planC.structure[structNum].structureName

        assocScanNum = scn.getScanNumFromUID(planC.structure[structNum].assocScanUID,\
                                                  planC)
        newStructNum = None
        if replaceFlag:
            # Delete structNum
            #del planC.structure[structNum]
            newStructNum = structNum
        #pc.import_structure_mask(filledMask3M, assocScanNum, procSructName, planC)
        planC = importStructureMask(filledMask3M, assocScanNum, procSructName, planC, newStructNum)


    return filledMask3M, planC

def getLargestConnComps(structNum, numConnComponents, planC=None, saveFlag=None,\
                        replaceFlag=None, procSructName=None):
    """
    Function to retain 'N' largest connected components in input binary mask

    Args:
        structNum: int for index of structure in planC
                   (OR) np.ndarray(dtype=bool) 3D binary mask.
        numConnComponents: number of connected components.
        planC: [optional, default=None] pyCERR plan container object.
        saveFlag: [optional, default=False] bool flag for importing filtered mask
                  to planC if set to True.
        replaceFlag: [optional, default=False] bool flag for replacing
                     input mask with processed mask to planC if set to True.
        procSructName: [optional, default=None] string for output structure name.
                      Original structure name is used if empty.

    Returns:
        maskOut3M: np.ndarray(dtype=bool) filtered binary mask.
        planC: pyCERR plan container object.

    """


    if np.isscalar(structNum):
        # Get binary mask of structure
        mask3M = rs.getStrMask(structNum,planC)
    else:
        # Input is binary structure mask
        mask3M = structNum

    maskOut3M = maskUtils.largestConnComps(mask3M, numConnComponents)

    # if np.sum(mask3M) > 1:
    #     #Extract connected components
    #     labeledArray, numFeatures = label(mask3M, structure=np.ones((3, 3, 3)))
    #
    #     # Sort by size
    #     ccSiz = [len(labeledArray[labeledArray == i]) for i in range(1, numFeatures + 1)]
    #     rankV = np.argsort(ccSiz)[::-1]
    #     if len(rankV) > numConnComponents:
    #         selV = rankV[:numConnComponents]
    #     else:
    #         selV = rankV[:]
    #
    #     # Return N largest
    #     maskOut3M = np.zeros_like(mask3M, dtype=bool)
    #     for n in selV:
    #         idxV = labeledArray == n + 1
    #         maskOut3M[idxV] = True
    # else:
    #     maskOut3M = mask3M

    if planC is not None and saveFlag and np.isscalar(structNum):
        if procSructName is None:
            procSructName = planC.structure[structNum].structureName

        assocScanNum = scn.getScanNumFromUID(planC.structure[structNum].assocScanUID,\
                                                  planC)
        newStructNum = None
        if replaceFlag:
            # Delete structNum
            #del planC.structure[structNum]
            newStructNum = structNum
        planC = importStructureMask(maskOut3M, assocScanNum, procSructName, planC, newStructNum)

    return maskOut3M, planC


def getSurfaceExpand(structNum, marginCm, planC, restrict_2d=False):
    """Expand or contract a structure mask by a uniform surface margin and save the result to planC.

    Args:
        structNum (int): Index of the structure in ``planC.structure``.
        marginCm (float): Expansion margin in centimetres. Negative values produce
            a contraction (shrinkage) of the mask.
        planC (cerr.plan_container.PlanC): pyCERR's plan container object.
        restrict_2d (bool): When ``True``, the expansion is limited to the
            in-plane (2-D) directions only. Defaults to ``False``.

    Returns:
        cerr.plan_container.PlanC: Updated plan container object with the
            expanded/contracted structure appended to ``planC.structure``.

    Example:
        A 1 cm margin around structure 0, and a 0.5 cm contraction::

            from cerr.dataclasses import structure as cerrStr

            planC = cerrStr.getSurfaceExpand(0, 1.0, planC)
            planC = cerrStr.getSurfaceExpand(0, -0.5, planC)

    """
    assocScanNum = scn.getScanNumFromUID(planC.structure[structNum].assocScanUID, planC)
    dxyz = planC.scan[assocScanNum].getScanSpacing()
    contractFlag = False
    if marginCm < 0:
        contractFlag = True
    #     marginCm = -marginCm
    # rowMargin = int(np.ceil(marginCm / dxyz[1]))
    # colMargin = int(np.ceil(marginCm / dxyz[0]))
    # slcMargin = int(np.ceil(marginCm / dxyz[2]))
    # if restrict_2d:
    #     slcMargin = 0
    # marginV = [rowMargin,colMargin,slcMargin]
    mask3M = rs.getStrMask(structNum, planC)
    expandedMask3M = maskUtils.surfaceExpand(mask3M, dxyz, marginCm, restrict_2d)
    if contractFlag:
        sructName = planC.structure[structNum].structureName + '_shrink_' + str(marginCm) + ' cm'
    else:
        sructName = planC.structure[structNum].structureName + '_expand_' + str(marginCm) + ' cm'
    planC = importStructureMask(expandedMask3M, assocScanNum, sructName, planC)
    return planC


def getMasksOnScan(structNumV, planC):
    """Fetch masks for a list of structures, validating that they share a scan.

    Args:
        structNumV (list[int or str]): Indices into ``planC.structure`` or structure names.
        planC (cerr.plan_container.PlanC): pyCERR's plan container object.

    Returns:
        tuple: ``(maskList, assocScanNum)`` where ``maskList`` is a list of
        boolean ``np.ndarray`` masks (one per structure, all the same shape)
        and ``assocScanNum`` is the shared associated scan index.
    """
    structNumV = [resolveStructRef(s, planC) for s in structNumV]
    if len(structNumV) < 2:
        raise ValueError("At least two structures are required for this "
                         "operation.")

    assocScans = [scn.getScanNumFromUID(planC.structure[s].assocScanUID, planC)
                  for s in structNumV]
    if len(set(assocScans)) != 1:
        raise ValueError("All structures must be associated with the same "
                         "scan. Got scan indices: %s" % assocScans)
    assocScanNum = assocScans[0]

    maskList = [rs.getStrMask(s, planC).astype(bool) for s in structNumV]
    return maskList, assocScanNum


def structUnion(structNumV, planC, unionStructName=None):
    """Compute the union of two or more structures and add it to planC.

    Args:
        structNumV (list[int or str]): Indices of the structures or structure names (>= 2) to combine,
            in ``planC.structure``. All structures must share the same
            associated scan.
        planC (cerr.plan_container.PlanC): pyCERR's plan container object.
        unionStructName (str or None): Name for the new structure. A descriptive
            default is generated when ``None``.

    Returns:
        cerr.plan_container.PlanC: planC with the union structure appended.

    Example:
        ::

            from cerr.dataclasses import structure as cerrStr

            planC = cerrStr.structUnion(['Lung_L', 'Lung_R'], planC, 'Lungs')

    """
    structNumV = [resolveStructRef(s, planC) for s in structNumV]
    maskList, assocScanNum = getMasksOnScan(structNumV, planC)
    unionMask3M = np.zeros(maskList[0].shape, dtype=bool)
    for m in maskList:
        unionMask3M |= m
    if unionStructName is None:
        names = [planC.structure[s].structureName for s in structNumV]
        unionStructName = "_UNION_".join(names)
    planC = importStructureMask(unionMask3M, assocScanNum, unionStructName, planC)
    return planC


def structIntersect(structNumV, planC, intrStructName=None):
    """Compute the intersection of two or more structures and add it to planC.

    Args:
        structNumV (list[int or str]): Indices of the structures or structure names (>= 2) to combine,
            in ``planC.structure``. All structures must share the same
            associated scan.
        planC (cerr.plan_container.PlanC): pyCERR's plan container object.
        intrStructName (str or None): Name for the new structure. A descriptive
            default is generated when ``None``.

    Returns:
        cerr.plan_container.PlanC: Updated plan container object with the
        intersection structure appended to ``planC.structure``.

    Example:
        ::

            from cerr.dataclasses import structure as cerrStr

            planC = cerrStr.structIntersect(['PTV', 'Rectum'], planC, 'PTV_in_rectum')

    """
    structNumV = [resolveStructRef(s, planC) for s in structNumV]
    maskList, assocScanNum = getMasksOnScan(structNumV, planC)
    intersectMask3M = maskList[0].copy()
    for m in maskList[1:]:
        intersectMask3M &= m
    if intrStructName is None:
        names = [planC.structure[s].structureName for s in structNumV]
        intrStructName = "_INTERSECT_".join(names)
    planC = importStructureMask(intersectMask3M, assocScanNum, intrStructName, planC)
    return planC


def structDiff(structNum1, structNum2, planC, diffStructName=None):
    """Compute the set difference (structNum1 - structNum2) and add it to planC.

    Args:
        structNum1 (int or str): Structure index or name in ``planC.structure``.
        structNum2 (int): Structure index or name in ``planC.structure``. Must share the same associated scan as
            ``structNum1``.
        planC (cerr.plan_container.PlanC): pyCERR's plan container object.
        diffStructName (str or None): Name for the new structure. A descriptive
            default is generated when ``None``.

    Returns:
        cerr.plan_container.PlanC: Updated plan container object with the
        difference structure appended to ``planC.structure``.

    Example:
        Lungs excluding the GTV::

            from cerr.dataclasses import structure as cerrStr

            planC = cerrStr.structDiff('Lungs', 'GTV', planC, 'Lung_GTV')

    """
    structNum1 = resolveStructRef(structNum1, planC)
    structNum2 = resolveStructRef(structNum2, planC)
    maskList, assocScanNum = getMasksOnScan([structNum1, structNum2], planC)
    diffMask3M = maskList[0] & ~maskList[1]
    if diffStructName is None:
        name1 = planC.structure[structNum1].structureName
        name2 = planC.structure[structNum2].structureName
        diffStructName = "%s-%s" % (name1, name2)
    planC = importStructureMask(diffMask3M, assocScanNum, diffStructName, planC)
    return planC


def getGaussianBlurredMask(structNum, sigmaVoxel, planC, saveFlag=False,\
              replaceFlag=None, procSructName=None):
    """
    Function for Gaussian blurring of binary masks

    Args:
        structNum (int): int for index of structure in planC.
        sigmaVoxel (float): sigma used in Gaussian in units of number of voxels.
         corresponding to each image dimension.
        planC: pyCERR plan container object.
        saveFlag: [optional, default=False] bool flag for saving processed mask to planC.
        replaceFlag: [optional, default=False] bool flag for replacing input mask with
                    processed mask in planC.
        procSructName: [optional, default=None] string for output structure name.
                      Original structure name is used if None.

    Returns:
        filledMask3M: np.ndarray(dtype=bool) for filled mask.
        planC: pyCERR plan container object.
    """

    # Get binary mask of structure
    mask3M = rs.getStrMask(structNum,planC)

    # Get mask resolution
    assocScanNum = scn.getScanNumFromUID(planC.structure[structNum].assocScanUID,\
                                              planC)
    #inputResV = planC.scan[assocScanNum].getScanSpacing() * sigmaVoxel

    blurredMask3M = maskUtils.blurring(mask3M, sigmaVoxel)

    # Save to planC
    if saveFlag:
        if procSructName is None:
            procSructName = planC.structure[structNum].structureName

        assocScanNum = scn.getScanNumFromUID(planC.structure[structNum].assocScanUID,\
                                                  planC)
        newStructNum = None
        if replaceFlag:
            # Delete structNum
            #del planC.structure[structNum]
            newStructNum = structNum
        planC = importStructureMask(blurredMask3M >= 0.5, assocScanNum, procSructName, planC, newStructNum)


    return blurredMask3M, planC


def getBsplineSmoothing(structNum, resolutionFactor, smootingFactor, planC, \
              replaceFlag=None, procSructName=None):
    """

    Args:
        structNum (int): Index of structure in planC.structure
        resolutionFactor (float): Factor to control the number of points in the
            output contours relative to the original. For example,
            resolutionFactor of 1.2 would add 20% points to the original contours.
        smootingFactor (float): Factor to control smoothing of the contours. It can be 0, meaning
            no smoothing is applied. Value of 0.1-0.15 is reasonable.
        planC (cerr.plan_container.PlanC): pyCERR's plan container object
        replaceFlag (bool): when True, contours of the originl structure are replaced by
         smooth contours. If False, a new structure is added to planC.
        procSructName (str, optional): Name of structure. When not specifid, the original
         structure name is retained.

    Returns:
        cerr.plan_container.PlanC: pyCERR's plan container object.
    """

    assocScanNum = scn.getScanNumFromUID(planC.structure[structNum].assocScanUID, planC)
    numSlcs = len(planC.structure[structNum].contour)

    if replaceFlag is None or replaceFlag == False:
        struct_meta = Structure()
        struct_meta.structureColor = getColorForStructNum(structNum)
        struct_meta.strUID = uid.createUID("structure")
        struct_meta.structSetSopInstanceUID = generate_uid()
        struct_meta.assocScanUID = planC.structure[structNum].assocScanUID
        struct_meta.structureFileFormat = planC.structure[structNum].structureFileFormat
        struct_meta.structureName = planC.structure[structNum].structureName
        struct_meta.dateWritten = planC.structure[structNum].dateWritten
        struct_meta.roiNumber = planC.structure[structNum].roiNumber

    contour_list = [[] for slc in range(numSlcs)]

    for slc in range(numSlcs):
        if planC.structure[structNum].contour[slc]:
            sopClassUID = planC.scan[assocScanNum].scanInfo[slc].sopClassUID
            sopInstanceUID = planC.scan[assocScanNum].scanInfo[slc].sopInstanceUID
            segments_list = []
            if replaceFlag is None or replaceFlag == False:
                contObj = Contour()
            else:
                contObj = planC.structure[structNum].contour[slc]
            for seg in planC.structure[structNum].contour[slc].segments:
                if len(seg.points) > 3:
                    xyM = bspline_smooth(seg.points, resolutionFactor, smootingFactor)
                    zVals = np.full((len(xyM), 1), seg.points[0, 2])
                    ptsM = np.hstack((xyM, zVals))
                else:
                    ptsM = seg.points

                if replaceFlag is None or replaceFlag == False:
                    segment = Segment()
                    segment.points = ptsM
                else:
                    segment = seg
                    segment.points = ptsM
                segments_list.append(segment)

            contObj.segments = segments_list
            contObj.referencedSopInstanceUID = sopInstanceUID
            contObj.referencedSopClassUID = sopClassUID
            contour_list[slc] = contObj


    if replaceFlag is None or replaceFlag == False:
        struct_meta.contour = contour_list
        planC.structure.append(struct_meta)
        structNum = len(planC.structure) - 1
    else:
        planC.structure[structNum].contour = contour_list

    if procSructName is not None:
        planC.structure[structNum].structureName = procSructName

    planC.structure[structNum].rasterSegments = rs.generateRastersegs(planC.structure[structNum], planC)

    return planC



def getLabelMap(planC, labelDict=None, strNumV=None, dim=3):
    """
    Function to create label map for user-specified structures.

    Args:
        planC (plan_container.planC): pyCERR plan_container object.
        labelDict (dict): [optional, default={}] dictionary mapping indices with structure names.
        strNumV (list) : [optional, default=None] Structure indices to be exported.
        dim (int): [optional, default=3] int indicating dimensions of output label map.
                   When set to 3, returns 3D label map np.array(dtype=int).
                   When set to 4, returns 4D array of binary masks (required for overlapping structures).

    Returns:
       labelMap3M: np.ndarray(dtype=int) for label map.

    Example:
        ::

            from cerr.dataclasses import structure as cerrStr

            labelDict = {'GTV-1': 1, 'Bone': 2}            # structure name -> label
            labelMap3M, structNumV = cerrStr.getLabelMap(planC, labelDict)

    """

    # if labelDict is None:
    #     labelDict = {}
    #     # Assign default labels
    #     for idx in range(len(strNumV)):
    #         strName = planC.structure[strNumV[idx]].structureName
    #         labelDict[strName] = idx + 1

    strList = [s.structureName for s in planC.structure]
    if strNumV is None or len(strNumV) == 0:
        strNames =  labelDict.keys()
        strNumV = []
        for strName in strNames:
            strInd = getMatchingIndex(strName, strList, 'exact')
            if len(strInd) > 0:
                strNumV.append(strInd[0])

    allLabels = labelDict.keys()

    if dim == 3:
        assocScan = planC.structure[strNumV[0]].getStructureAssociatedScan(planC)
        shape = planC.scan[assocScan].getScanSize()
        labelMap = np.zeros(shape, dtype=int)
        for strNum in strNumV:
            strName = planC.structure[strNum].structureName
            #strLabel = [label for label in allLabels if labelDict[label] == strName]
            #if isinstance(strLabel, str):
            #    strLabel = int(strLabel)
            if strName in allLabels:
                strLabel = labelDict[strName]
                mask3M = rs.getStrMask(strNum, planC)
                #if np.any(np.logical_and(mask3M, labelMap > 0)):
                #    raise Exception("Overlapping structures encountered. Please set dim=4.")
                labelMap[mask3M] = strLabel
    elif dim == 4:
        labelMap = getMaskList(strNumV, planC, labelDict=labelDict)
    else:
        raise ValueError("Invalid input. Dim must be 3 or 4.")

    return labelMap, strNumV

def getMaskList(strNumV, planC, labelDict=None, binFlag=False):
    """
        Function to create list of label maps (default) or binary masks (binFlag=True) of user-specified structures.

        Args:
            strNumV: list of structure indices to be exported.
            planC: pyCERR plan_container object.
            labelDict: [optional, default={}] dictionary mapping indices with structure names.
            binFlag: Set to true to return binary masks rather than label maps (default)

        Returns:
           maskList: list(dtype=bool) of binary masks.
    """

    if labelDict is None or len(labelDict)==0:
        labelDict = {}
        # Assign default labels
        for idx in range(len(strNumV)):
            strName = planC.structure[strNumV[idx]].structureName
            #labelDict[idx + 1] = strName
            labelDict[strName] = idx + 1

    maskList = []
    allLabels = list(labelDict.keys())
    for idx in range(len(strNumV)):
        scanNum = scn.getScanNumFromUID(planC.structure[strNumV[idx]].assocScanUID, planC)
        mask3M = rs.getStrMask(strNumV[idx], planC)
        mask3M = mask3M.astype(int)
        strName = planC.structure[strNumV[idx]].structureName
        #matchLabels = [label for label in allLabels if labelDict[label] == strName]
        #strLabel = matchLabels[0] if len(matchLabels)>0 else None
        if strName in allLabels:
            strLabel = labelDict[strName]
            if not binFlag:
                mask3M[mask3M == 1] = strLabel
        else:
            continue
        #mask3M = np.moveaxis(mask3M, [0, 1], [1, 0])
        #if scn.flipSliceOrderFlag(planC.scan[scanNum]):
        #    mask3M = np.flip(mask3M, axis=2)
        #if isinstance(strLabel, str):
        #        strLabel = int(strLabel)
        #maskList.insert(strLabel-1, mask3M)
        maskList.append(mask3M)

    return maskList
