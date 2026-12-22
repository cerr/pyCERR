"""
This module defines the container class PlanC and methods to import metadata from DICOM and NifTI formats.
"""

import json
import pickle
from dataclasses import dataclass, field
from datetime import datetime, date
from typing import List
import warnings
import SimpleITK as sitk
import numpy as np
import pandas as pd
from pydicom.uid import generate_uid
import h5py
import nibabel as nib
import cerr.dataclasses.scan_info as scn_info
from cerr.utils import uid
from cerr.contour import rasterseg as rs
from cerr.dataclasses import beams as bms
from cerr.dataclasses import dose as rtds
from cerr.dataclasses import scan as scn
from cerr.dataclasses import deform as dfrm
from cerr.dataclasses import structure as structr
from cerr.dataclasses.structure import Contour, getLabelMap, createSitkImage
from cerr.dataclasses import header as headr

def get_empty_list():
    """Return an empty list, used as a default factory for dataclass fields.

    Returns:
        list: An empty list.
    """
    return []

@dataclass
class PlanC:
    """Plan Container for imaging metadata. Each Attribute of this class holds metadata for a particular type
    of imaging object. Additional attributes can be added to this class without breaking the functionality
    from other attributes.

    Attributes:
        header (cerr.dataclasses.header.Header): Header storing information about date of creation, version etc.
        scan (List[cerr.dataclasses.scan.Scan]): List of pyCERR's scan objects for modalities such as CT, MR, PT or derived types.
        structure (List[cerr.dataclasses.structure.Structure]): List of pyCERR's structure objects for modalities such as
            RTSTRUCT, SEG or user defined segmentation masks.
        dose (List[cerr.dataclasses.dose.Dose]): List of pyCERR's dose objects for RTDOSE modality.
        beams (List[cerr.dataclasses.beams.Beams]): List of pyCERR's beams objects for RTPLAN modality.
        deform: (List[cerr.dataclasses.deform.Deform]): List of pyCERR's deformable image registration objects.

    """

    header: headr.Header = None
    scan: List[scn.Scan] = field(default_factory=get_empty_list) #scan.Scan()
    structure: List[structr.Structure] = field(default_factory=get_empty_list) #structure.Structure()
    dose: List[rtds.Dose] = field(default_factory=get_empty_list) #dose.Dose()
    beams: List[bms.Beams] = field(default_factory=get_empty_list) #beams.Beams()
    deform: List[dfrm.Deform] = field(default_factory=get_empty_list) #beams.Beams()

    def addScan(self, new_scan) -> scan:
        """Append a new scan object to the plan container's scan list.

        Args:
            new_scan (cerr.dataclasses.scan.Scan): The scan object to add.
        """
        self.scan.append(new_scan)

    class json_serialize(json.JSONEncoder):
        def default(self, obj):
            """Serialize pyCERR dataclass objects to JSON-compatible representations.

            Args:
                obj: The object to serialize. Handled types are
                    cerr.dataclasses.scan.Scan,
                    cerr.dataclasses.dose.Dose, and
                    cerr.dataclasses.structure.Structure.

            Returns:
                dict: A dictionary containing the object's UID, or an empty
                    string for unrecognized types.
            """
            if isinstance(obj, scn.Scan):
                return {'scan':obj.scanUID}
            elif isinstance(obj, rtds.Dose):
                return {'dose': obj.doseUID}
            elif isinstance(obj, structr.Structure):
                return {'structure':obj.strUID}
            return "" #json.JSONEncoder.default(self, obj)

def getSortedItems(itemList):
    """Sort a list of H5 group-item names of the form ``Item_N`` by their numeric suffix.

    Args:
        itemList (list): List of strings such as ``['Item_2', 'Item_0', 'Item_1']``.

    Returns:
        list: The same items sorted in ascending numeric order, or the original
            list unchanged if it is empty.
    """
    if not itemList:
        return itemList
    itemList = np.array(itemList)
    return itemList[np.argsort([int(item[5:]) for item in itemList])].tolist()

def addToH5Grp(h5Grp,structDict,key):
    """Write a single key from a dictionary into an HDF5 group as an attribute or dataset.

    Scalar strings and numbers are stored as HDF5 attributes; lists and arrays
    are stored as compressed HDF5 datasets.

    Args:
        h5Grp (h5py.Group): The HDF5 group to write into.
        structDict (dict): Dictionary containing the data to write.
        key (str): The key in ``structDict`` whose value should be written.

    Returns:
        h5py.Group: The updated HDF5 group.
    """
    if isinstance(structDict[key], (str)):
        # np.bytes_ (np.string_ was removed in NumPy 2.0); read side decodes it.
        h5Grp.attrs[key] = np.bytes_(structDict[key])
    elif isinstance(structDict[key], (int, float, np.number)):
        h5Grp.attrs[key] = structDict[key]
    elif isinstance(structDict[key], (list, np.ndarray)):
        arr = np.array(structDict[key])
        if arr.dtype.kind in ("U", "S") or (arr.dtype.kind == "O" and arr.size
                                             and all(isinstance(x, (str, bytes)) for x in arr.flat)):
            # Several strings (e.g. dose deidentificationMethodDescription built with np.append):
            # h5py cannot store numpy's fixed-width unicode ('<U..'), so write variable-length UTF-8.
            strs = np.array([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr.flat],
                            dtype=object).reshape(arr.shape)
            h5Grp.create_dataset(key, arr.shape, dtype=h5py.string_dtype("utf-8"), data=strs)
        else:
            h5Grp.create_dataset(key, arr.shape, dtype=arr.dtype, data=structDict[key],
                                 compression="gzip", compression_opts=4)
    return h5Grp


def saveToH5(planC, h5File, scanNumV=None, structNumV=None, doseNumV=None, deformNumV=None):
    """Routine to serialize planC to H5 file

    By default every scan, structure, dose and deformation in planC is written.
    Pass a list of indices to write a subset of that type; an empty list writes
    none of it.

    Args:
        planC (cerr.plan_container.PlanC): pyCERR's plan container object
        h5File (str): File path/name to save planC
        scanNumV: Indices for scan objects from planC.scan to export to h5 file. Default: all.
        structNumV: Indices for structure objects from planC.structure to export to h5 file. Default: all.
        doseNumV: Indices for dose objects from planC.dose to export to h5 file. Default: all.
        deformNumV: Indices for deformation objects from planC.deform to export to h5 file. Default: all.

    Returns:
        int: 0 when the file is written.

    Example:
        Save the whole plan container and read it back, then save only the first scan
        and its first two structures::

            from cerr import plan_container as pc

            pc.saveToH5(planC, 'planC.h5')
            planC = pc.loadFromH5('planC.h5')

            pc.saveToH5(planC, 'subset.h5', scanNumV=[0], structNumV=[0, 1],
                        doseNumV=[], deformNumV=[])

    """
    if scanNumV is None:
        scanNumV = range(len(planC.scan))
    if structNumV is None:
        structNumV = range(len(planC.structure))
    if doseNumV is None:
        doseNumV = range(len(planC.dose))
    if deformNumV is None:
        deformNumV = range(len(planC.deform))
    dt = datetime.now()
    planC.header.dateLastSaved = dt.strftime("%Y%m%d")
    with h5py.File(h5File, 'w') as f:
        planCGrp = f.create_group('planC')
        headerGrp = planCGrp.create_group('header')
        scanGrp = planCGrp.create_group('scan')
        structGrp = planCGrp.create_group('structure')
        doseGrp = planCGrp.create_group('dose')
        deformGrp = planCGrp.create_group('deform')
        headerGrp = saveH5Header(headerGrp, planC)
        scanGrp = saveH5Scan(scanGrp, scanNumV, planC)
        structGrp = saveH5Structure(structGrp, structNumV, planC)
        doseGrp = saveH5Dose(doseGrp, doseNumV, planC)
        deformGrp = saveH5Deform(deformGrp, deformNumV, planC)
    return 0

def saveNiiStructure(niiFileName, labelDict, planC, strNumV=None, dim=3):
    """
    Function to export a pyCERR's structure objects to NIfTi format mask/label map.

    Args:
        niiFileName: string specifying path to output NIfTI file.
        labelDict: dictionary mapping indices with structure names
        planC: pyCERR plan_container object.
        strNumV: [optional, default=None] list of structure indices to be exported.
        dim: [optional, default=3]: writes a 3D array to nii, 4: writes 4D array to nii.

    Returns:
        0 on successful export.
    """
    if isinstance(strNumV, (int, float, np.number)):
        strNumV = [strNumV]

    scanNumV = [scn.getScanNumFromUID(planC.structure[strNum].assocScanUID, planC) for strNum in strNumV]
    assocScanNum = np.unique(scanNumV)
    if len(assocScanNum) > 1:
        return
    assocScanNum = assocScanNum[0]
    maskOut, strNumV = getLabelMap(planC, labelDict, strNumV, dim)

    maskImg = createSitkImage(maskOut, assocScanNum, planC)
    sitk.WriteImage(maskImg, niiFileName)


    # if dim == 3:
    #     # Export label map
    #     maskOut, strNumV = getLabelMap(planC, labelDict, strNumV, dim)
    # elif dim == 4:
    #     # Export stack of binary masks
    #     # Required for overlapping structures
    #     maskList = getLabelMap(planC, labelDict, strNumV, dim)
    # else:
    #     raise ValueError("Invalid input. dim must be 3 (label map) or 4 (stack of binary masks)")
    #
    # maskOut = np.moveaxis(maskOut,[0,1],[1,0])
    #
    # assocScan = planC.structure[strNumV[0]].getStructureAssociatedScan(planC)
    #
    # # https://neurostars.org/t/direction-orientation-matrix-dicom-vs-nifti/14382/2
    # if scn.flipSliceOrderFlag(planC.scan[assocScan]): # np.all(np.sign(zDiff) < 0):
    #     #if not planC.scan[scan_num].isCerrSliceOrderMatchDcm():
    #     maskOut = np.flip(maskOut,axis=2)
    #
    # affine3M = planC.scan[assocScan].getNiiAffine()
    # strImg = nib.Nifti1Image(maskOut.astype('uint16'), affine3M)
    # nib.save(strImg, niiFileName)

    return 0

def loadFromH5(h5File, initplanC=''):
    """Routine to load contents of H5 file into planC

    Args:
        h5File (str): File path/name of .h5 file containing matadata from planC
        initplanC (cerr.plan_container.PlanC): pyCERR's plan container object

    Returns:
        cerr.plan_container.PlanC: pyCERR's plan container object with the header, scans, structures,
        doses and deformations imported from the input H5 file.

    Example:
        Read a file written by :func:`saveToH5`::

            from cerr import plan_container as pc

            planC = pc.loadFromH5('planC.h5')

    """

    if not isinstance(initplanC, PlanC):
        planC = PlanC(header=headr.Header()) #pc.PlanC()
    else:
        planC = initplanC
        if not isinstance(planC.header, headr.Header):
            planC.header = headr.Header()

    with h5py.File(h5File, 'r') as f:
        if 'header' in f['planC']:
            headerGrp = f['planC']['header']
            planC = loadH5Header(headerGrp, planC)
        if 'scan' in f['planC']:
            scanGrp = f['planC']['scan']
            planC = loadH5Scan(scanGrp, planC)
        if 'structure' in f['planC']:
            structGrp = f['planC']['structure']
            planC = loadH5Strucutre(structGrp, planC)
        if 'dose' in f['planC']:
            doseGrp = f['planC']['dose']
            planC = loadH5Dose(doseGrp, planC)
        if 'deform' in f['planC']:
            deformGrp = f['planC']['deform']
            planC = loadH5Deform(deformGrp, planC)
    return planC

def saveH5Header(headerGrp, planC):
    """Write planC header attributes into an HDF5 group.

    Args:
        headerGrp (h5py.Group): The HDF5 group that will receive the header data.
        planC (cerr.plan_container.PlanC): pyCERR's plan container object.

    Returns:
        h5py.Group: The updated HDF5 header group.
    """
    # Routine to write header attributes from planC to H5 group
    headerDict = planC.header.__dict__.copy()
    keys = list(headerDict.keys())
    for key in keys:
        headerGrp = addToH5Grp(headerGrp,headerDict,key)
    return headerGrp

def saveH5Scan(scanGrp, scanNumV, planC):
    """Write selected scan objects from planC into an HDF5 group.

    Args:
        scanGrp (h5py.Group): The HDF5 group that will receive the scan data.
        scanNumV (list[int]): Indices into ``planC.scan`` identifying which scans
            to export.
        planC (cerr.plan_container.PlanC): pyCERR's plan container object.

    Returns:
        h5py.Group: The updated HDF5 scan group.
    """
    # Routine to write scan attributes from planC to H5 group
    scnCount = 0
    for scanNum in scanNumV:
        scnDict = planC.scan[scanNum].getScanDict()
        itemGrpName = 'Item_' + str(scnCount)
        scnCount += 1
        scnItem = scanGrp.create_group(itemGrpName)
        keys = list(scnDict.keys())
        keys.remove('scanInfo')
        for key in keys:
            scnItem = addToH5Grp(scnItem,scnDict,key)
        # populate contour group
        scnInfoGrp = scnItem.create_group('scanInfo')
        sInfoCount = 0
        for sInfo in scnDict['scanInfo']:
            sInfoItemName = 'Item_' + str(sInfoCount)
            sInfoCount += 1
            sInfoItem = scnInfoGrp.create_group(sInfoItemName)
            keys = list(sInfo.keys())
            for key in keys:
                sInfoItem = addToH5Grp(sInfoItem,sInfo,key)
    return scanGrp


def saveH5Dose(structGrp, structNumV, planC):
    """Write selected dose objects from planC into an HDF5 group.

    Args:
        structGrp (h5py.Group): The HDF5 group that will receive the dose data.
        structNumV (list[int]): Indices into ``planC.dose`` identifying which dose
            objects to export.
        planC (cerr.plan_container.PlanC): pyCERR's plan container object.

    Returns:
        h5py.Group: The updated HDF5 dose group.
    """
    # Routine to write dose attributes from planC to H5 group
    doseCount = 0
    for doseNum in structNumV:
        doseDict = planC.dose[doseNum].getDoseDict()
        itemGrpName = 'Item_' + str(doseCount)
        doseCount += 1
        doseItem = structGrp.create_group(itemGrpName)
        keys = list(doseDict.keys())
        for key in keys:
            doseItem = addToH5Grp(doseItem, doseDict, key)
    return structGrp

def saveH5Deform(deformGrp, deformNumV, planC):
    """Write selected deformation objects from planC into an HDF5 group.

    Args:
        deformGrp (h5py.Group): The HDF5 group that will receive the deformation data.
        deformNumV (list[int]): Indices into ``planC.deform`` identifying which
            deformation objects to export.
        planC (cerr.plan_container.PlanC): pyCERR's plan container object.

    Returns:
        h5py.Group: The updated HDF5 deformation group.
    """
    # Routine to write deform attributes from planC to H5 group
    deformCount = 0
    for deformNum in deformNumV:
        deformDict = planC.deform[deformNum].getDeformDict()
        itemGrpName = 'Item_' + str(deformCount)
        deformCount += 1
        deformItem = deformGrp.create_group(itemGrpName)
        keys = list(deformDict.keys())
        for key in keys:
            deformItem = addToH5Grp(deformItem,deformDict,key)
    return deformGrp

def saveH5Structure(structGrp, structNumV, planC):
    """Write selected structure objects from planC into an HDF5 group.

    Each structure's contour segments are serialised recursively into nested
    HDF5 sub-groups.

    Args:
        structGrp (h5py.Group): The HDF5 group that will receive the structure data.
        structNumV (list[int]): Indices into ``planC.structure`` identifying which
            structures to export.
        planC (cerr.plan_container.PlanC): pyCERR's plan container object.

    Returns:
        h5py.Group: The updated HDF5 structure group.
    """
    # Routine to write structure attributes from planC to H5 group
    strCount = 0
    for structNum in structNumV:
        structDict = planC.structure[structNum].getStructDict()
        itemGrpName = 'Item_' + str(strCount)
        strCount += 1
        structItem = structGrp.create_group(itemGrpName)
        keys = list(structDict.keys())
        keys.remove('contour')
        for key in keys:
            structItem = addToH5Grp(structItem,structDict,key)
        # populate contour group
        ctrGrp = structItem.create_group('contour')
        ctrCount = 0
        for ctr in structDict['contour']:
            ctrItemName = 'Item_' + str(ctrCount)
            ctrItem = ctrGrp.create_group(ctrItemName)
            if ctr:
                keys = list(ctr.keys())
                keys.remove('segments')
                for key in keys:
                    ctrItem = addToH5Grp(ctrItem,ctr,key)
                # Add segments: one 'segments' group per slice holding every
                # contour on that slice (rings and multi-part structures
                # have more than one)
                segGrp = ctrItem.create_group('segments')
                segCount = 0
                for seg in ctr['segments']:
                    segItemName = 'Item_' + str(segCount)
                    segItem = segGrp.create_group(segItemName)
                    segCount += 1
                    keys = list(seg.keys())
                    for key in keys:
                        segItem = addToH5Grp(segItem, seg, key)
            ctrCount += 1

    return structGrp

def readAttribsAndDsets(obj, h5Grp, excludeKeys=[]):
    """Populate a Python object's fields from matching HDF5 attributes and datasets.

    Scalar fields stored as HDF5 attributes are decoded from bytes when
    necessary.  Array fields stored as HDF5 datasets are loaded via slice
    notation.  Fields listed in ``excludeKeys`` are skipped.

    Args:
        obj: Any object whose ``__dict__`` fields should be populated.
        h5Grp (h5py.Group): The HDF5 group containing attributes and datasets
            that correspond to ``obj``'s fields.
        excludeKeys (list[str]): Optional list of field names to skip.

    Returns:
        obj: The same object with fields populated from the HDF5 group.
    """
    # Routine to read object attributes into H5 group
    structFields = list(obj.__dict__.keys())
    for key in excludeKeys:
        structFields.remove(key)
    # Attributes
    h5StructAttribs = list(h5Grp.attrs.keys())
    for structAttrib in structFields:
        if structAttrib in h5StructAttribs:
            attribVal = h5Grp.attrs[structAttrib]
            if isinstance(attribVal, np.bytes_):
                attribVal = attribVal.decode('UTF-8')
            setattr(obj, structAttrib, attribVal)
    # Datasets
    h5StructDsets = list(h5Grp.keys())
    for structAttrib in structFields:
        if structAttrib in h5StructDsets:
            dset = h5Grp[structAttrib]
            if h5py.check_string_dtype(dset.dtype) is not None:
                setattr(obj, structAttrib, np.array(dset.asstr()[()]).astype(str))   # strings back as str
            else:
                setattr(obj, structAttrib, dset[:])

    return obj


def loadH5Header(headerGrp, planC):
    """Load header metadata from an HDF5 group into planC.

    Args:
        headerGrp (h5py.Group): The HDF5 group containing header attributes.
        planC (cerr.plan_container.PlanC): pyCERR's plan container object to update.

    Returns:
        cerr.plan_container.PlanC: The updated plan container with header populated.
    """
    headerObj = headr.Header()
    planC.header = headr.Header()
    headerObj = readAttribsAndDsets(headerObj, headerGrp)
    planC.header.dateLastSaved = headerObj.dateLastSaved
    planC.header.dateCreated = headerObj.dateCreated
    return planC

def loadH5Scan(scanGrp, planC):
    """Load scan objects from an HDF5 group into planC, skipping duplicates.

    Each ``Item_N`` sub-group in ``scanGrp`` is deserialised into a
    :class:`cerr.dataclasses.scan.Scan` object together with its associated
    ``scanInfo`` entries.  Scans whose ``scanUID`` already exists in
    ``planC.scan`` are skipped with a warning.

    Args:
        scanGrp (h5py.Group): The HDF5 group containing serialised scan items.
        planC (cerr.plan_container.PlanC): pyCERR's plan container object to update.

    Returns:
        cerr.plan_container.PlanC: The updated plan container with scans appended.
    """
    scanUIDs = [s.scanUID for s in planC.scan]
    scanFieldToExclude = ['scanInfo']
    scanItems = scanGrp.keys()
    # Sort scanItems in order item_1, item_2,...
    scanItems = getSortedItems(list(scanItems))
    for scanItem in scanItems:
        scanObj = scn.Scan()
        if scanGrp[scanItem].attrs['scanUID'] in scanUIDs:
            warnings.warn("Scan " + scanGrp[scanItem].attrs['scanUID'] + " not imported from H5 as it already exists in planC")
            continue
        # populate structure field
        scanObj = readAttribsAndDsets(scanObj, scanGrp[scanItem], scanFieldToExclude)
        # populate contour field
        h5sInfoList = scanGrp[scanItem]['scanInfo'].keys()
        sInfoList = []
        # Sort h5sInfoList in order item_1, item_2,...
        h5sInfoList = getSortedItems(list(h5sInfoList))
        for siItem in h5sInfoList:
            siH5 = scanGrp[scanItem]['scanInfo'][siItem]
            siObj = scn_info.ScanInfo()
            siObj = readAttribsAndDsets(siObj, siH5)
            sInfoList.append(siObj)
        scanObj.scanInfo = sInfoList
        planC.scan.append(scanObj)

    return planC

def loadH5Deform(deformGrp, planC):
    """Load deformation objects from an HDF5 group into planC, skipping duplicates.

    Each ``Item_N`` sub-group in ``deformGrp`` is deserialised into a
    :class:`cerr.dataclasses.deform.Deform` object.  Deformations whose
    ``deformUID`` already exists in ``planC.deform`` are skipped with a warning.

    Args:
        deformGrp (h5py.Group): The HDF5 group containing serialised deformation items.
        planC (cerr.plan_container.PlanC): pyCERR's plan container object to update.

    Returns:
        cerr.plan_container.PlanC: The updated plan container with deformations appended.
    """
    deformUIDs = [d.deformUID for d in planC.deform]
    deformItems = deformGrp.keys()
    # Sort deformItems in order item_1, item_2,...
    deformItems = getSortedItems(list(deformItems))
    for deformItem in deformItems:
        deformObj = dfrm.Deform()
        if deformGrp[deformItem].attrs['deformUID'] in deformUIDs:
            warnings.warn("Deform " + deformGrp[deformItem].attrs['deformUID'] + " not imported from H5 as it already exists in planC")
            continue
        # populate deform fields
        deformObj = readAttribsAndDsets(deformObj, deformGrp[deformItem])
        planC.deform.append(deformObj)

    return planC


def loadH5Dose(doseGrp, planC):
    """Load dose objects from an HDF5 group into planC, skipping duplicates.

    Each ``Item_N`` sub-group in ``doseGrp`` is deserialised into a
    :class:`cerr.dataclasses.dose.Dose` object.  Dose objects whose ``doseUID``
    already exists in ``planC.dose`` are skipped with a warning.

    Args:
        doseGrp (h5py.Group): The HDF5 group containing serialised dose items.
        planC (cerr.plan_container.PlanC): pyCERR's plan container object to update.

    Returns:
        cerr.plan_container.PlanC: The updated plan container with doses appended.
    """
    doseUIDs = [d.doseUID for d in planC.dose]
    doseItems = getSortedItems(list(doseGrp.keys()))
    for doseItem in doseItems:
        doseObj = rtds.Dose()
        if doseGrp[doseItem].attrs['doseUID'] in doseUIDs:
            warnings.warn("Dose " + doseGrp[doseItem].attrs['doseUID'] + " not imported from H5 as it already exists in planC")
            continue
        # populate dose fields
        doseObj = readAttribsAndDsets(doseObj, doseGrp[doseItem])
        planC.dose.append(doseObj)

    return planC


def loadH5Strucutre(structGrp, planC):
    """Load structure objects from an HDF5 group into planC, skipping duplicates.

    Each ``Item_N`` sub-group in ``structGrp`` is deserialised into a
    :class:`cerr.dataclasses.structure.Structure` object together with its
    contour and segment data.  Structures whose ``strUID`` already exists in
    ``planC.structure`` are skipped with a warning.

    Args:
        structGrp (h5py.Group): The HDF5 group containing serialised structure items.
        planC (cerr.plan_container.PlanC): pyCERR's plan container object to update.

    Returns:
        cerr.plan_container.PlanC: The updated plan container with structures appended.
    """
    strUIDs = [s.strUID for s in planC.structure]
    strFieldToExclude = ['contour']
    ctrFieldToExclude = ['segments']
    structItems = structGrp.keys()
    # Sort structItems in order item_1, item_2,...
    structItems = getSortedItems(list(structItems))
    for strItem in structItems:
        structObj = structr.Structure()
        if structGrp[strItem].attrs['strUID'] in strUIDs:
            warnings.warn("Structure " + structGrp[strItem].attrs['strUID'] + " not imported from H5 as it already exists in planC")
            continue
        # populate structure field
        structObj = readAttribsAndDsets(structObj, structGrp[strItem], strFieldToExclude)
        # populate contour field
        h5CtrList = structGrp[strItem]['contour'].keys()
        planCtrList = []
        # Sort h5CtrList in order item_1, item_2,...
        h5CtrList = getSortedItems(list(h5CtrList))
        for ctrItem in h5CtrList:
            ctr = structGrp[strItem]['contour'][ctrItem]
            if ctr.keys():
                ctrObj = Contour()
                ctrObj = readAttribsAndDsets(ctrObj, ctr, ctrFieldToExclude)
                segList = ctr['segments'].keys()
                planSegList = []
                # Sort segList in order item_1, item_2,...
                segList = getSortedItems(list(segList))
                for segItem in segList:
                    seg = ctr['segments'][segItem]
                    segObj = structr.Segment()
                    segObj = readAttribsAndDsets(segObj, seg)
                    planSegList.append(segObj)
                ctrObj.segments = planSegList
                planCtrList.append(ctrObj)
            else:
                planCtrList.append([])
        structObj.contour = planCtrList

        # Append to existing structure list in planc
        planC.structure.append(structObj)

    return planC


def loadDcmDir(dcmDir, opts={}, initplanC=''):
    """This routine imports metadata from DICOM directory and sub-directories into an instance of PlanC.

    Args:
        dcmDir (str or list): absolute path to a directory containing dicom files, or a list of
                     directories and/or files. Raises FileNotFoundError if a path does not exist.
        opts (dict): dictionary of import options. Currently supported options are:

                     * 'suvType': Choose from 'BW' (default), 'BSA', 'LBM',
                       'LBMJAMES128', 'LBMJANMA', 'IBW', 'AS_STORED'. Applies to PT
                       scans and is independent of the normalization the scanner
                       applied, except for 'AS_STORED' which keeps it. None and ''
                       are rejected as ambiguous; omit the key to get 'BW'.
                     * 'groupByAcquisitionNumber': Choose from True, False (default)

                     e.g. ``opts = {'suvType': 'LBM', 'groupByAcquisitionNumber': True}``
        initplanC (PlanC): An instance of PlanC to add the metadata. If not specified, metadata is added to an empty PlanC instance

    Returns:
        PlanC: An instance of PlanC with metadata populated from DICOM files in dcm_dir

    Example:
        Load the lung CT phantom bundled with pyCERR::

            import os
            from cerr import datasets
            from cerr import plan_container as pc

            dcmDir = os.path.join(os.path.dirname(datasets.__file__),
                                  'radiomics_phantom_dicom', 'pat_1')
            planC = pc.loadDcmDir(dcmDir)
            print(len(planC.scan), [s.structureName for s in planC.structure])
            # 1 ['GTV-1']

            # Append a second study of the same patient to the same container
            planC = pc.loadDcmDir('/path/to/other/study', initplanC=planC)

    """

    import os

    if not isinstance(initplanC, PlanC):
        planC = PlanC(header=headr.Header()) #pc.PlanC()
    else:
        planC = initplanC
        if not isinstance(planC.header, headr.Header):
            planC.header = headr.Header()

    # Split string into list of directories
    if isinstance(dcmDir, (str)):
        if os.path.isdir(dcmDir) or os.path.isfile(dcmDir):
            dcmDir = [dcmDir]
        else:
            dcmDir = dcmDir.split()

    fileList = []
    missingList = []
    if isinstance(dcmDir, (list, np.ndarray)):
        for i,itemInList in enumerate(dcmDir):
            if os.path.isdir(itemInList):
                for root, _, files in os.walk(itemInList):
                    for i,file in enumerate(files):
                        fileList.append(os.path.join(root, file))
            elif os.path.isfile(itemInList):
                fileList.append(itemInList)
            else:
                missingList.append(str(itemInList))
    if missingList:
        raise FileNotFoundError("DICOM path(s) not found: " + ", ".join(missingList))

    # pc.PlanC is the container to hold various dicom objects
    # Parse dcm_dir an extract a map of CT, RTSTRUCT, RTDOSE etc files to pass to populate_planC_field routine
    df_img = parseDcmHeader(fileList)
    #pt_groups = df_img.groupby(by=["PatientName","PatientID","Modality"])
    # Ignore fileName column from grouping

    numOrigStructs = len(planC.structure)
    numOrigDoses = len(planC.dose)
    # Stable DICOM UIDs of objects already in planC, used to skip re-imports of
    # the same series/object (cf. the H5 loaders). Scans share an intra-import
    # series UID legitimately (multi-volume), so compare new scans only against
    # those already present before this call - not against each other.
    origScanUIDs = [s.scanUID for s in planC.scan]
    origStructSopUIDs = [s.structSetSopInstanceUID for s in planC.structure]
    origDoseSopUIDs = [getattr(d, 'sopInstanceUID', '') for d in planC.dose]

    if 'groupByAcquisitionNumber' in opts and opts['groupByAcquisitionNumber'] == True:
        pt_groups = df_img.groupby(by=df_img.columns.to_list()[:-1],dropna=False)
    else:
        grouping_cols = [c for c in df_img.columns.to_list()[:-1] if c != 'AcquisitionNumber']
        pt_groups = df_img.groupby(by=grouping_cols, dropna=False)

    pt_groups.size()
    # REG (deformable registration) files are processed after the main loop so
    # their base/moving scans are already present in planC for matching.
    regFileList = []
    for group_name,group_content in pt_groups:
        print(group_name)
        d = group_content.to_dict()
        files = group_content.iloc[:,-1]
        modality = group_content.iloc[0,4]
        if modality in ["CT","PT", "MR", "NM", "US", "OT"]:
            # populate scan attributes
            scan_meta = populatePlanCField('scan', files, opts)
            kept = []
            for s in scan_meta:
                if s.scanUID in origScanUIDs:
                    warnings.warn("Scan " + str(s.scanUID) + " not imported "
                                  "from DICOM as it already exists in planC")
                else:
                    kept.append(s)
            planC.scan.extend(kept)
        elif modality in ["RTSTRUCT", "SEG"]:
            # populate structure attributes
            struct_meta = populatePlanCField('structure', files)
            kept = []
            for s in struct_meta:
                sop = s.structSetSopInstanceUID
                if sop and sop in origStructSopUIDs:
                    warnings.warn("Structure " + str(sop) + " not imported "
                                  "from DICOM as it already exists in planC")
                else:
                    kept.append(s)
            planC.structure.extend(kept)
        elif modality == "RTPLAN":
            # populate beams attributes
            beams_meta = populatePlanCField('beams', files)
            planC.beams.extend(beams_meta)
        elif modality == "RTDOSE":
            # populate dose attributes
            dose_meta = populatePlanCField('dose', files)
            kept = []
            for dmeta in dose_meta:
                sop = getattr(dmeta, 'sopInstanceUID', '')
                if sop and sop in origDoseSopUIDs:
                    warnings.warn("Dose " + str(sop) + " not imported "
                                  "from DICOM as it already exists in planC")
                else:
                    kept.append(dmeta)
            planC.dose.extend(kept)
        elif modality == "REG":
            # Defer until all scans are loaded (see below).
            regFileList.extend(list(files))
        else:
            print("Modality " + modality + " not supported")

    # Fix duplicate scanUID in case of multiple volumes belong to the same series
    scanUIDList = np.asarray([s.scanUID for s in planC.scan])
    uniqScanUIDList = np.unique(scanUIDList)
    for uid in uniqScanUIDList:
        ids = np.where(scanUIDList == uid)[0]
        if len(ids) > 1:
            cnt = 1
            for id in ids:
                planC.scan[id].scanUID = planC.scan[id].scanUID + '.' + str(cnt)
                cnt += 1

    # Fix assocScanUID for structures
    assocScanUIDList = [s.assocScanUID for s in planC.structure]
    for structNum, uid in enumerate(assocScanUIDList):
        ids = np.where(scanUIDList == uid)[0]
        # If no matching scan, use all scans to figure out the scan associated with this structure
        if len(ids) == 0:
            ids = range(len(planC.scan))
        if len(ids) > 1:
            ctrList = planC.structure[structNum].contour
            sopInstanceUIDList = [c.referencedSopInstanceUID for c in ctrList if not isinstance(c,list)]
            for id in ids:
                scanSopInstanceUIDList = [s.sopInstanceUID for s in planC.scan[id].scanInfo]
                if np.sum([s in scanSopInstanceUIDList for s in sopInstanceUIDList]) >= len(sopInstanceUIDList)/2:
                    planC.structure[structNum].assocScanUID = planC.scan[id].scanUID
                    break

    # Fix assocScanUID for doses
    # assocScanUIDList = [s.assocScanUID for s in planC.dose]
    # for doseNum, uid in enumerate(assocScanUIDList):
    #     ids = np.where(scanUIDList == uid)[0]
    #     #if len(ids) > 1:
    #     planC.dose[doseNum].assocScanUID = planC.scan[ids].scanUID

    numStructs = len(planC.structure)
    numDoses = len(planC.dose)

    # Remove structures not associated with any scan
    scanUIDs = [s.scanUID for s in planC.scan]

    # Convert structure coordinates to CERR's virtual coordinates
    structsToRemove = []
    for str_num in range(numOrigStructs,numStructs):
        if planC.structure[str_num].assocScanUID not in scanUIDs:
            structsToRemove.append(str_num)
            continue
        planC.structure[str_num].convertDcmToCerrVirtualCoords(planC)
        #planC.structure[str_num].generate_rastersegs(planC) # this calls polyFill
        planC.structure[str_num].rasterSegments = rs.generateRastersegs(planC.structure[str_num], planC)
    for str_num in range(len(structsToRemove)-1,-1,-1):
        del(planC.structure[structsToRemove[str_num]])

    # Convert dose coordinates to CERR's virtual coordinates
    for dose_num in range(numOrigDoses,numDoses):
        planC.dose[dose_num].convertDcmToCerrVirtualCoords(planC)
        # Assign fraction group ID from the referenced RTPLAN
        beamNum = planC.dose[dose_num].getAssociatedBeamNum(planC)
        if beamNum is not None:
            planC.dose[dose_num].fractionGroupID = planC.beams[beamNum].RTPlanLabel
        assocScanNum = scn.getScanNumFromUID(planC.dose[dose_num].assocScanUID, planC)
        if assocScanNum is not None:
            planC.dose[dose_num].cerrToDcmTransM = planC.scan[assocScanNum].cerrToDcmTransM

    # Import deformable registration (REG) files now that scans (and their
    # final scanUIDs) are available for frame-of-reference matching.
    for regFile in regFileList:
        try:
            planC = loadDcmReg(regFile, planC)
        except Exception as e:
            warnings.warn("REG " + str(regFile) + " not imported "
                          "from DICOM: " + str(e))

    return planC

    # Save planC to file
    #sio.savemat(save_file, {'planC': planC})
    #with open(save_file, 'wb') as pickle_file:
    #    pickle.dump(planC, pickle_file)

def populatePlanCField(field_name, file_list, opts={}):
    """Load imaging metadata from a list of DICOM files into the appropriate pyCERR dataclass.

    Args:
        field_name (str): The planC field to populate. Accepted values are
            ``'scan'``, ``'structure'``, ``'dose'``, and ``'beams'``.
        file_list (pandas.Series or list): Collection of DICOM file paths
            belonging to a single series/modality group.
        opts (dict): Optional import options forwarded to the underlying loader.
            Recognised keys include ``'suvType'``.

    Returns:
        list: A list of dataclass objects corresponding to ``field_name``
            (e.g. a list of :class:`cerr.dataclasses.scan.Scan` for
            ``field_name='scan'``).
    """
    if field_name == "scan":
        scan_meta = []
        scan_meta.append(scn.loadSortedScanInfo(file_list))
        scan_meta[0].convertDcmToCerrVirtualCoords()
        scan_meta[0].convertDcmToRealWorldUnits(opts)
        if scan_meta[0].scanInfo[0].imageType == "PT SCAN":
            # SUV Type (0054,1006) describes the normalization already applied to
            # the stored values, not the one being requested. Default to body
            # weight and only override when the caller explicitly asks. An
            # explicit None/'' is passed through so convertToSUV rejects it
            # rather than silently converting to a normalization not asked for.
            suvType = opts['suvType'] if 'suvType' in opts else 'BW'
            scan_meta[0].convertToSUV(suvType)
        return scan_meta

    elif field_name == "structure":
        struct_meta = structr.loadStructure(file_list)
        return struct_meta

    elif field_name == "dose":
        dose_meta = rtds.loadDose(file_list)
        return dose_meta

    elif field_name == "beams":
        beams_meta = bms.load_beams(file_list)
        return beams_meta

def loadScanFromDB(sacnInfoList, niiFile, initplanC=''):
    """This routine imports scan from a list of scanInfo dicts and scanArray into planC

    Args:
        sacnInfoList (list): List of dictionaries whose fields corresponsd to scanInfo fields
        niiFile (np.ndarray):3D array of size numRows x numCols x numSlices, where the
            slice-dimension corresponds to entries in sacnInfoList
        initplanC (cerr.plan_container.PlanC): optional, pyCERR's plan container object to append the scan

    Returns:
        cerr.plan_container.PlanC: pyCERR's plan container object with scan imported to planC.scan[-1]

    """

    # Read scan from Nii file
    # Keep the file's own orientation: parseScanInfoFromDB overwrites the
    # orientation and positions with the DICOM values from the database.
    planC = loadNiiScan(niiFile, 'CT SCAN', direction='', initplanC=initplanC)

    # Populate scanInfo for the latest scan from sacnInfoList
    scn.parseScanInfoFromDB(planC.scan[-1], sacnInfoList)

    return planC

def loadPlanCFromPkl(file_name=""):
    """Load a planC object previously serialised with Python's pickle module.

    Args:
        file_name (str): Path to the pickle file to load.

    Returns:
        cerr.plan_container.PlanC: The deserialised plan container object.
    """
    # Load planC from file
    #planC = sio.loadmat(file_name)
    with open(file_name, 'rb') as pickle_file:
        planC = pickle.load(pickle_file)
    return planC

def loadNiiScan(nii_file_name, imageType ="CT SCAN", direction='LPS', initplanC=''):
    """This routine imports scan from NifTi file into planC

    Args:
        nii_file_name (str): path of NifTi file containing the scan
        imageType (str): typte of scan. e.g. 'CT SCAN', 'MR SCAN', 'PT SCAN'
        direction (str or None): optional, the orientation to reorder the scan's voxels
                         to (axes are permuted/flipped, no interpolation), as a 3-letter DICOM orientation code passed to SimpleITK's
                         DICOMOrient, e.g. 'LPS', 'RAS'. Patient positions such as 'HFS' are
                         not valid. Defaults to 'LPS', which gives NIfTI scans the same row/column
                         orientation as head-first axial DICOM scans (imageOrientationPatient
                         [1,0,0,0,1,0]), so they display the right way up in the viewers whatever
                         voxel order the file was written in (most tools write RAS).
                         A NIfTI file does not record the patient position (HFS, FFS, ...) or
                         the voxel order of the DICOM it came from, so for a NIfTI file on its
                         own 'LPS' is the sensible default. When the same scan, or one in the
                         same orientation, is also loaded from DICOM, pass that scan's
                         orientation to get the DICOM voxel order back, whatever order the file
                         was written in, e.g. ``direction=planC.scan[0].getScanOrientation()``
                         ('RPS' for a feet-first scan; see the planC user guide). Without it, a feet-first scan (DICOM orientation [-1,0,0,0,1,0]) comes
                         back with its columns and slice order reversed relative to DICOM.
                         Pass '' or None to keep the voxel order stored in the file, e.g. for a
                         file written by ``Scan.saveNii`` or when the array must match another
                         grid voxel-for-voxel. Whatever is chosen, the physical (patient)
                         coordinates of each voxel are unchanged, and structures and doses
                         loaded onto the scan line up with it.
        initplanC (cerr.plan_container.PlanC): optional, pyCERR's plan container object to append the scan

    Returns:
        cerr.plan_container.PlanC: pyCERR's plan container object with scan imported to planC.scan[-1]

    Example:
        Load a CT, then append an MR to the same container::

            from cerr import plan_container as pc

            planC = pc.loadNiiScan('ct.nii.gz', imageType='CT SCAN')
            planC = pc.loadNiiScan('mr.nii.gz', imageType='MR SCAN', initplanC=planC)

    """
    if not isinstance(initplanC, PlanC):
        planC = PlanC(header=headr.Header())
    else:
        planC = initplanC
        if not isinstance(planC.header, headr.Header):
            planC.header = headr.Header()
    reader = sitk.ImageFileReader()
    reader.SetFileName(nii_file_name)
    reader.LoadPrivateTagsOn()
    reader.ReadImageInformation()
    image = reader.Execute()
    # Assign direction
    numAxes = len(image.GetSize())
    if direction and numAxes == 3:
        image = sitk.DICOMOrient(image,direction)
    elif direction and numAxes == 4:
        # DICOMOrient handles 3-D images only; orient each volume separately
        size4 = list(image.GetSize())
        volumes = [sitk.DICOMOrient(sitk.Extract(image, size4[:3] + [0], [0, 0, 0, t]), direction)
                   for t in range(size4[3])]
        image = sitk.JoinSeries(volumes, image.GetOrigin()[3], image.GetSpacing()[3])
    # Get numpy array for scan
    axisOff = numAxes - 3
    scanArray3M = sitk.GetArrayFromImage(image)
    scanArray3M = np.moveaxis(scanArray3M,[axisOff+0,axisOff+1,axisOff+2],[axisOff+2,axisOff+0,axisOff+1])
    #Construct position matrix from ITK Image
    #pos1V = np.asarray(image.TransformIndexToPhysicalPoint((0,0,0))) / 10
    #pos2V = np.asarray(image.TransformIndexToPhysicalPoint((0,0,1))) / 10
    #deltaPosV = pos2V - pos1V
    pixelSpacing = np.asarray(image.GetSpacing()[:2]) / 10
    img_ori = np.array(image.GetDirection())
    dir_cosine_mat = img_ori.reshape(numAxes, numAxes,order="C")
    dir_cosine_mat = dir_cosine_mat[:3,:3]
    #pixelSiz = image.GetSpacing()
    dcmImgOri = dir_cosine_mat.reshape(9,order='F')[:6]
    #original_orient_str = sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(img_ori)
    slice_normal = dcmImgOri[[1,2,0]] * dcmImgOri[[5,3,4]] \
                   - dcmImgOri[[2,0,1]] * dcmImgOri[[4,5,3]]

    # # Transformation for DICOM Image to DICOM physical coordinates
    # # Pt coordinate to DICOM image coordinate mapping
    # # Based on ref: https://nipy.org/nibabel/dicom/dicom_orientation.html
    # position_matrix = np.hstack((np.matmul(dir_cosine_mat[:,:2],np.diag(pixelSpacing)),
    #                             np.array([[deltaPosV[0], pos1V[0]], [deltaPosV[1], pos1V[1]], [deltaPosV[2], pos1V[2]]])))
    #
    # position_matrix = np.vstack((position_matrix, np.array([0, 0, 0, 1])))

    if numAxes == 3:
        numScans = 1
    elif numAxes == 4:
        numScans = scanArray3M.shape[0]
    siz = scanArray3M.shape
    org_root = '1.3.6.1.4.1.9590.100.1.2.'
    for scanNum in range(numScans):
        scan = scn.Scan()
        forUID = generate_uid(prefix=org_root)
        studyInstanceUID = generate_uid(prefix=org_root)
        seriesInstanceUID = generate_uid(prefix=org_root)
        scan_info = np.empty(siz[-1],dtype=scn_info.ScanInfo) #scn_info.ScanInfo()
        #pixelSiz = image.GetSpacing()
        currentDate = str(date.today())
        now = datetime.now()
        currentTime = now.strftime("%H:%M:%S")
        count = 0
        for slc in range(siz[axisOff+2]):
            if numAxes == 3:
                imgPatPos = np.asarray(image.TransformIndexToPhysicalPoint((0,0,slc)))
            elif numAxes == 4:
                imgPatPos = np.asarray(image.TransformIndexToPhysicalPoint((0,0,slc,scanNum)))[:3]
            s_info = scn_info.ScanInfo()
            s_info.frameOfReferenceUID = forUID
            s_info.imagePositionPatient = imgPatPos
            s_info.imageOrientationPatient = dcmImgOri
            s_info.grid1Units = pixelSpacing[1]
            s_info.grid2Units = pixelSpacing[0]
            s_info.sizeOfDimension1 = siz[0+axisOff]
            s_info.sizeOfDimension2 = siz[1+axisOff]
            s_info.zValue = - np.sum(slice_normal * s_info.imagePositionPatient) / 10
            s_info.imageType = imageType
            s_info.seriesInstanceUID = seriesInstanceUID
            s_info.studyInstanceUID = studyInstanceUID
            s_info.studyDescription = ''
            s_info.seriesDate = currentDate
            s_info.seriesTime = currentTime
            s_info.studyNumberOfOrigin = ''
            s_info.scanFileName = nii_file_name
            #scan_info.append(s_info)
            scan_info[count] = s_info
            count += 1
        #original_orient_str = sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(img_ori)
        sort_index = [i for i,x in sorted(enumerate(scan_info),key=scn.get_slice_position, reverse=False)]
        scan_info = scan_info[sort_index]
        scan_info = scn_info.deduce_voxel_thickness(scan_info)
        scan.scanInfo = scan_info
        if numAxes == 3:
            scan.scanArray = scanArray3M[:,:,sort_index]
        elif numAxes == 4:
            scan.scanArray = scanArray3M[scanNum,:,:,:][:,:,sort_index]
        scan.scanUID = "CT." + seriesInstanceUID
        scan.convertDcmToCerrVirtualCoords()
        scan.convertDcmToRealWorldUnits()
        planC.scan.append(scan)
    return planC

def loadNrrdScan(nrrd_file_name, imageType ="CT SCAN", direction='LPS', initplanC=''):
    """This routine imports scan from NRRD file into planC

    NRRD files are read with the same SimpleITK reader as NIfTI, so this routine passes the
    file to :func:`loadNiiScan`. See it for the voxel-order and coordinate conventions.

    Args:
        nrrd_file_name (str): path of NRRD file containing the scan
        imageType (str): type of scan. e.g. 'CT SCAN', 'MR SCAN', 'PT SCAN'
        direction (str or None): optional, the orientation to reorder the scan's voxels to,
                         as a 3-letter DICOM orientation code, e.g. 'LPS' (default), 'RAS'.
                         Pass '' or None to keep the voxel order stored in the file (see
                         :func:`loadNiiScan` for when to do this).
        initplanC (cerr.plan_container.PlanC): optional, pyCERR's plan container object to append the scan

    Returns:
        cerr.plan_container.PlanC: pyCERR's plan container object with scan imported to planC.scan[-1]

    Example:
        Load the CT of a directory of NRRD files::

            import glob, os
            from cerr import plan_container as pc

            ctFile = glob.glob(os.path.join(nrrdDir, '*_IMG_CT.nrrd'))[0]
            planC = pc.loadNrrdScan(ctFile, imageType='CT SCAN')

    """
    return loadNiiScan(nrrd_file_name, imageType=imageType, direction=direction,
                       initplanC=initplanC)


def loadNiiDose(nii_file_name, assocScanNum, planC, fractionGroupID = "RT-dose"):
    """Load a dose distribution from a NIfTI file into planC.

    Args:
        nii_file_name (str): Path to the NIfTI file containing the dose array.
        assocScanNum (int): Index into ``planC.scan`` of the scan associated
            with this dose distribution.
        planC (cerr.plan_container.PlanC): pyCERR's plan container object to
            which the dose will be appended.
        fractionGroupID (str): Optional label for the fraction group.
            Defaults to ``'RT-dose'``.

    Returns:
        cerr.plan_container.PlanC: The updated plan container with the dose
            appended to ``planC.dose``.

    Example:
        Attach a dose stored as NIfTI to scan 0::

            from cerr import plan_container as pc

            planC = pc.loadNiiDose('dose.nii.gz', 0, planC)
            doseNum = len(planC.dose) - 1

    """
    planC = rtds.importNii(nii_file_name, assocScanNum, planC)
    planC.dose[-1].fractionGroupID = fractionGroupID
    return planC

def loadNiiStructure(nii_file_name, assocScanNum, planC, labels_dict=None):
    """This routine imports segmentation from NifTi file into planC

    Args:
        nii_file_name (str): path of NifTi file containing the structure/s
        assocScanNum (int): index of scan from planC.scan associated with segmentation
        planC (cerr.plan_container.PlanC): optional, pyCERR's plan container object to append structure/s
        labels_dict (dict): optional, dictionary mapping structure names to labels. e.g. {'GTV':1, 'Lung_total':2}.
            When omitted, every non-zero label in the file is imported as 'Label <value>'.

    Returns:
        cerr.plan_container.PlanC: pyCERR's plan container object with structure/s imported to planC.structure

    Example:
        Import a label map as named structures on scan 0::

            from cerr import plan_container as pc

            labelDict = {'GTV_P': 1, 'GTV_N': 2}        # structure name -> label value
            planC = pc.loadNiiStructure('labels.nii.gz', 0, planC, labelDict)

    """

    planC = structr.importNii(nii_file_name, assocScanNum, planC, labels_dict)
    # struct_meta = structr.import_nii(nii_file_name,assocScanNum,planC,labels_dict)
    # numOrigStructs = len(planC.structure)
    # planC.structure.extend(struct_meta)
    # numStructs = len(planC.structure)
    # # Convert structure coordinates to CERR's virtual coordinates
    # for str_num in range(numOrigStructs,numStructs):
    #     planC.structure[str_num].convertDcmToCerrVirtualCoords(planC)
    #     planC.structure[str_num].rasterSegments = rs.generate_rastersegs(planC.structure[str_num],planC)
    return planC


def loadNrrdDose(nrrd_file_name, assocScanNum, planC, fractionGroupID = "RT-dose"):
    """Load a dose distribution from an NRRD file into planC.

    NRRD files are read with the same SimpleITK reader as NIfTI, so this routine passes the
    file to :func:`loadNiiDose`.

    Args:
        nrrd_file_name (str): Path to the NRRD file containing the dose array.
        assocScanNum (int): Index into ``planC.scan`` of the scan associated
            with this dose distribution.
        planC (cerr.plan_container.PlanC): pyCERR's plan container object to
            which the dose will be appended.
        fractionGroupID (str): Optional label for the fraction group.
            Defaults to ``'RT-dose'``.

    Returns:
        cerr.plan_container.PlanC: The updated plan container with the dose
            appended to ``planC.dose``.

    Example:
        Attach a dose stored as NRRD to scan 0::

            from cerr import plan_container as pc

            planC = pc.loadNrrdDose('dose.nrrd', 0, planC)
            doseNum = len(planC.dose) - 1

    """
    return loadNiiDose(nrrd_file_name, assocScanNum, planC, fractionGroupID=fractionGroupID)


def loadNrrdStructure(nrrd_file_name, assocScanNum, planC, labels_dict=None):
    """This routine imports segmentation from an NRRD file into planC

    NRRD files are read with the same SimpleITK reader as NIfTI, so this routine passes the
    file to :func:`loadNiiStructure`.

    Args:
        nrrd_file_name (str): path of NRRD file containing the structure/s
        assocScanNum (int): index of scan from planC.scan associated with segmentation
        planC (cerr.plan_container.PlanC): pyCERR's plan container object to append structure/s
        labels_dict (dict): optional, dictionary mapping structure names to labels. e.g. {'GTV':1, 'Lung_total':2}.
            When omitted, every non-zero label in the file is imported as 'Label <value>'.

    Returns:
        cerr.plan_container.PlanC: pyCERR's plan container object with structure/s imported to planC.structure

    Example:
        Import an NRRD label map as named structures on scan 0::

            from cerr import plan_container as pc

            labelDict = {'GTV_P': 1, 'GTV_N': 2}        # structure name -> label value
            planC = pc.loadNrrdStructure('labels.nrrd', 0, planC, labelDict)

    """
    return loadNiiStructure(nrrd_file_name, assocScanNum, planC, labels_dict=labels_dict)


def loadNiiVf(dvf_file, baseScanNum, planC):
    """This routine loads deformation vector field from file into planC

    Args:
        dvf_file (str): path to file containing the DFV
        baseScanNum (int): index of scan from planC.scan
        planC (cerr.plan_container.PlanC): pyCERR's plan container object to append vector field

    Returns:
        cerr.plan_container.PlanC: pyCERR's plan container object with vector field imported to planC.deform

    """

    # Get image direction of the baseScanNum
    scanOrientV = planC.scan[baseScanNum].scanInfo[0].imageOrientationPatient
    slice_normal = scanOrientV[[1,2,0]] * scanOrientV[[5,3,4]] \
           - scanOrientV[[2,0,1]] * scanOrientV[[4,5,3]]
    scanOrientV = np.hstack((scanOrientV, slice_normal))
    scanOrientMat = np.asarray(scanOrientV)
    scanOrientMat.reshape(3, 3,order="F")
    dcmDirection = scanOrientMat.reshape(9,order='C')

    #origin = list(image.GetOrigin())
    #orient_nii = np.asarray(image.GetDirection())
    #orient_nii.reshape(3, 3,order="C")
    #orient_nii = np.reshape(orient_nii, (3,3), order = "C")
    #dcmImgOrient = orient_nii.reshape(9,order='F')[:6]
    #if np.max((dcmImgOrient - scanOrientV)**2) > 1e-5:
    #    #scanOrientV
    #    #scanDirection = []
    #    #image.SetDirection(scanDirection)
    #    raise Exception("nii file orientation does not match the associated scan")


    # Read 4d dvf from nii file, re-orienting to baseScanNum
    reader = sitk.ImageFileReader()
    reader.SetFileName(dvf_file)
    reader.LoadPrivateTagsOn()
    reader.ReadImageInformation()
    image = reader.Execute()
    img_ori = image.GetDirection()
    image.SetDirection(dcmDirection)
    #original_orient_str = sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(img_ori)
    #image = sitk.DICOMOrient(image,"LPS") # temp
    dvf_matrix = sitk.GetArrayFromImage(image)
    origin = list(image.GetOrigin())
    orient = np.array(image.GetDirection()[:6])
    dim = list(image.GetSize())
    res = list(image.GetSpacing())

    deform = dfrm.Deform()
    deform.deformUID = uid.createUID("deform")
    deform.deformOutFileType = 'vf'
    deform.deformOutFilePath = dvf_file
    deform.baseScanUID = planC.scan[baseScanNum].scanUID

    dvf_matrix = np.moveaxis(dvf_matrix,[0,1,2,3],[2,0,1,3])
    siz = dvf_matrix.shape
    numSlcs = siz[2]
    imagePositionPatientV = np.zeros((numSlcs,3))
    zValuesV = np.zeros(numSlcs)
    for slc in range(numSlcs):
        imagePositionPatientV[slc,:] = np.asarray(image.TransformIndexToPhysicalPoint((0,0,slc)))
        zValuesV[slc] = - np.sum(slice_normal * imagePositionPatientV[slc,:]) / 10
    sort_index = np.argsort(zValuesV)
    zValuesV = zValuesV[sort_index]
    imagePositionPatientV = imagePositionPatientV[sort_index,:]
    dvf_matrix = dvf_matrix[:,:,sort_index,:]

    deform.dvfMatrix = dvf_matrix
    deform.imagePositionPatientV = imagePositionPatientV
    deform.zValuesV = zValuesV
    deform.imageOrientationPatient = orient
    deform.dx = res[0] / 10
    deform.dy = res[1] / 10

    # Convert DVF to CERR virtual
    deform.convertDcmToCerrVirtualCoords()
    planC.deform.append(deform)

    return planC


def _matchScanUIDsByFOR(deform, baseFOR, movFOR, planC):
    """Set deform.baseScanUID / movScanUID from scans matching the FOR UIDs.

    Multiple scans may share a frame of reference; the first match wins.
    """
    for s in planC.scan:
        forUID = s.scanInfo[0].frameOfReferenceUID
        if forUID and forUID == baseFOR and not deform.baseScanUID:
            deform.baseScanUID = s.scanUID
        if forUID and forUID == movFOR and not deform.movScanUID:
            deform.movScanUID = s.scanUID
    return deform


def _appendRigidDeform(regFile, ds, rigidMatrix, matrixType, baseFOR, movFOR,
                       planC):
    """Append a rigid-registration Deform object to planC.deform.

    ``rigidMatrix`` follows the DICOM Spatial Registration convention: it maps
    points in the moving (source) frame of reference to the base (registered)
    frame of reference, in LPS mm.
    """
    deform = dfrm.Deform()
    deform.deformUID = uid.createUID("deform")
    deform.deformOutFileType = 'rigid'
    deform.deformOutFilePath = regFile
    deform.registrationTool = 'dicom'
    deform.algorithm = getattr(ds, 'SeriesDescription', '') or 'DICOM REG'
    deform = _matchScanUIDsByFOR(deform, baseFOR, movFOR, planC)
    deform.deformParams = {
        'rigidMatrix': np.asarray(rigidMatrix, dtype=float).tolist(),
        'rigidMatrixType': matrixType,
        'baseFrameOfReferenceUID': baseFOR,
        'movFrameOfReferenceUID': movFOR,
    }
    planC.deform.append(deform)
    return planC


def _composeMatrixSequence(mtxSeq):
    """Compose the items of a DICOM Matrix Sequence, applied in item order."""
    composed = np.eye(4)
    matrixType = 'RIGID'
    for mItem in mtxSeq:
        m = np.array(mItem.FrameOfReferenceTransformationMatrix,
                     dtype=float).reshape(4, 4)
        composed = np.matmul(m, composed)
        matrixType = getattr(mItem, 'FrameOfReferenceTransformationMatrixType',
                             matrixType)
    return composed, matrixType


def loadDcmReg(regFile, planC):
    """Import a DICOM REG (spatial registration) file into planC.deform.

    Supports both REG flavors:

    * **Deformable Spatial Registration** (SOP class
      ``1.2.840.10008.5.1.4.1.1.66.3``) with a deformation grid: the DVF is
      parsed into ``Deform.dvfMatrix`` (``deformOutFileType == 'dvf'``). This is
      the inverse of the REG export in :mod:`cerr.dcm_export.reg_iod`. If the
      moving item carries only pre/post rigid matrices and no grid, the
      composed matrix is imported as a rigid registration instead.
    * **Spatial Registration** (SOP class ``1.2.840.10008.5.1.4.1.1.66.1``)
      with rigid/affine matrices: the composed 4x4 matrix is stored in
      ``deform.deformParams['rigidMatrix']`` (``deformOutFileType == 'rigid'``).
      Per the DICOM convention the matrix maps moving (source) frame points to
      base (registered) frame points, LPS mm. Use
      :func:`cerr.registration.register.warpScanRigid` to apply it.

    The base (fixed) and moving scans are matched to scans already in ``planC``
    by Frame of Reference UID when possible; the corresponding ``scanUID`` values
    are stored on the deform object. Any pre/post-deformation rigid matrices
    accompanying a grid are preserved in ``deform.deformParams``.

    Args:
        regFile (str): path to a DICOM REG file.
        planC (cerr.plan_container.PlanC): pyCERR's plan container object.

    Returns:
        cerr.plan_container.PlanC: ``planC`` with the registration appended to
        ``planC.deform``.
    """
    from pydicom import dcmread

    ds = dcmread(regFile)
    if getattr(ds, 'Modality', '') != 'REG':
        raise ValueError("File is not a REG modality DICOM: " + str(regFile))

    # ---- Rigid Spatial Registration IOD (66.1) ----
    if 'DeformableRegistrationSequence' not in ds:
        if 'RegistrationSequence' not in ds:
            raise ValueError("REG file has neither DeformableRegistration"
                             "Sequence nor RegistrationSequence: " + str(regFile))
        # The base item carries an identity matrix in the dataset's own frame
        # of reference; the moving item carries the actual transform.
        regFOR = getattr(ds, 'FrameOfReferenceUID', '')
        baseFOR = regFOR
        movFOR = ''
        rigidMatrix = np.eye(4)
        matrixType = 'RIGID'
        for item in ds.RegistrationSequence:
            itemFOR = getattr(item, 'FrameOfReferenceUID', '')
            m, mType = _composeMatrixSequence(
                item.MatrixRegistrationSequence[0].MatrixSequence)
            if np.allclose(m, np.eye(4)) and (itemFOR == regFOR or not itemFOR):
                baseFOR = itemFOR or regFOR
            else:
                rigidMatrix = m
                matrixType = mType
                movFOR = itemFOR
        return _appendRigidDeform(regFile, ds, rigidMatrix, matrixType,
                                  baseFOR, movFOR, planC)

    # ---- Deformable Spatial Registration IOD (66.3) ----
    # The moving item carries the deformation grid; the base item (Frame of
    # Reference Identity) does not.
    gridItem = None
    baseFOR = ''
    movFOR = ''
    preMatrix = None
    postMatrix = None
    for item in ds.DeformableRegistrationSequence:
        if 'DeformableRegistrationGridSequence' in item:
            gridItem = item.DeformableRegistrationGridSequence[0]
        elif 'PreDeformationMatrixRegistrationSequence' not in item and \
                'PostDeformationMatrixRegistrationSequence' not in item:
            baseFOR = getattr(item, 'SourceFrameOfReferenceUID', '')
            continue
        movFOR = getattr(item, 'SourceFrameOfReferenceUID', '')
        if 'PreDeformationMatrixRegistrationSequence' in item:
            preMatrix = np.array(
                item.PreDeformationMatrixRegistrationSequence[0]
                .FrameOfReferenceTransformationMatrix, dtype=float).reshape(4, 4)
        if 'PostDeformationMatrixRegistrationSequence' in item:
            postMatrix = np.array(
                item.PostDeformationMatrixRegistrationSequence[0]
                .FrameOfReferenceTransformationMatrix, dtype=float).reshape(4, 4)

    if gridItem is None:
        # Matrices-only deformable REG: import as a rigid registration.
        if preMatrix is None and postMatrix is None:
            raise ValueError("REG file has no DeformableRegistrationGrid"
                             "Sequence and no pre/post matrices: " + str(regFile))
        rigidMatrix = np.eye(4)
        if preMatrix is not None:
            rigidMatrix = np.matmul(preMatrix, rigidMatrix)
        if postMatrix is not None:
            rigidMatrix = np.matmul(postMatrix, rigidMatrix)
        return _appendRigidDeform(regFile, ds, rigidMatrix, 'RIGID',
                                  baseFOR, movFOR, planC)

    # Grid geometry (DICOM LPS, mm). GridDimensions is (cols, rows, slices).
    nCols, nRows, nSlcs = [int(v) for v in gridItem.GridDimensions]
    res = [float(v) for v in gridItem.GridResolution]        # (sx, sy, sz) mm
    origin = np.array([float(v) for v in gridItem.ImagePositionPatient])
    iop = np.array([float(v) for v in gridItem.ImageOrientationPatient])
    rowDir = iop[:3]
    colDir = iop[3:]
    sliceNormal = np.cross(rowDir, colDir)

    # VectorGridData is float32, x-fastest, with (dx, dy, dz) LPS-mm per voxel:
    # index order matches sitk's (slice, row, col) C-ordering used on export.
    vec = np.frombuffer(bytes(gridItem.VectorGridData), dtype=np.float32)
    expectedLen = nCols * nRows * nSlcs * 3
    if vec.size != expectedLen:
        raise ValueError("VectorGridData length %d does not match grid "
                         "dimensions %s (expected %d)."
                         % (vec.size, [nCols, nRows, nSlcs], expectedLen))
    dvfZYX = vec.reshape(nSlcs, nRows, nCols, 3)  # (slice, row, col, component)
    # pyCERR Deform.dvfMatrix is (rows, cols, slices, component).
    dvfMatrix = np.moveaxis(dvfZYX, [0, 1, 2, 3], [2, 0, 1, 3])

    deform = dfrm.Deform()
    deform.deformUID = uid.createUID("deform")
    deform.deformOutFileType = 'dvf'
    deform.deformOutFilePath = regFile
    deform.registrationTool = 'dicom'
    deform.algorithm = getattr(ds, 'SeriesDescription', '') or 'DICOM REG'

    # Match base/moving scans by Frame of Reference UID.
    deform = _matchScanUIDsByFOR(deform, baseFOR, movFOR, planC)

    # Per-slice image position (mm) and CERR z-values (cm), sorted by z.
    imagePositionPatientV = np.zeros((nSlcs, 3))
    zValuesV = np.zeros(nSlcs)
    for slc in range(nSlcs):
        imagePositionPatientV[slc, :] = origin + res[2] * slc * sliceNormal
        zValuesV[slc] = - np.sum(sliceNormal * imagePositionPatientV[slc, :]) / 10
    sortIndex = np.argsort(zValuesV)
    zValuesV = zValuesV[sortIndex]
    imagePositionPatientV = imagePositionPatientV[sortIndex, :]
    dvfMatrix = dvfMatrix[:, :, sortIndex, :]

    deform.dvfMatrix = dvfMatrix
    deform.imagePositionPatientV = imagePositionPatientV
    deform.zValuesV = zValuesV
    deform.imageOrientationPatient = iop
    deform.dx = res[0] / 10
    deform.dy = res[1] / 10
    deform.deformParams = {
        'baseFrameOfReferenceUID': baseFOR,
        'movFrameOfReferenceUID': movFOR,
        'preDeformationMatrix': preMatrix.tolist() if preMatrix is not None else None,
        'postDeformationMatrix': postMatrix.tolist() if postMatrix is not None else None,
    }

    # Convert DVF to CERR virtual
    deform.convertDcmToCerrVirtualCoords()
    planC.deform.append(deform)

    return planC


def importScanArray(scan3M, xV, yV, zV, modality, assocScanNum, planC):
    """This routine imports a scan from numpy array into planC

    Args:
        scan3M (numpy.ndarray): 3D scan array of shape (rows, cols, slices)
        xV (numpy.ndarray): x-coordinates of the columns in pyCERR virtual coordinates (cm)
        yV (numpy.ndarray): y-coordinates of the rows in pyCERR virtual coordinates (cm)
        zV (numpy.ndarray): z-coordinates of the slices in pyCERR virtual coordinates (cm)
        modality (str): modality of the scan, e.g. 'CT', 'MR', 'PT'
        assocScanNum (int): index of an existing scan in planC.scan from which the orientation
            and coordinate transformation are taken
        planC (cerr.plan_container.PlanC): pyCERR's plan container object

    Returns:
        cerr.plan_container.PlanC: pyCERR's plan container object with scan imported to planC.scan

    Example:
        Add a smoothed copy of scan 0 as a new scan on the same grid::

            from scipy.ndimage import gaussian_filter
            from cerr import plan_container as pc

            xV, yV, zV = planC.scan[0].getScanXYZVals()
            smooth3M = gaussian_filter(planC.scan[0].getScanArray().astype(float), 1.0)
            planC = pc.importScanArray(smooth3M, xV, yV, zV, 'CT', 0, planC)
            newScanNum = len(planC.scan) - 1

    """


    org_root = '1.3.6.1.4.1.9590.100.1.2.' # to create seriesInstanceUID
    seriesInstanceUID = generate_uid(prefix=org_root)
    scan = scn.Scan()
    scan_info = [] #scn_info.ScanInfo()
    siz = scan3M.shape
    # Get DICOM ImagePositionPatient i.e. x,y,z of 1at voxel
    forUID = planC.scan[assocScanNum].scanInfo[0].frameOfReferenceUID
    dcmImgOri = planC.scan[assocScanNum].scanInfo[0].imageOrientationPatient
    studyInstanceUID = planC.scan[assocScanNum].scanInfo[0].studyInstanceUID
    studyDescription = planC.scan[assocScanNum].scanInfo[0].studyDescription
    studyDate = planC.scan[assocScanNum].scanInfo[0].studyDate
    studyTime = planC.scan[assocScanNum].scanInfo[0].studyTime
    studyNumberOfOrigin = planC.scan[assocScanNum].scanInfo[0].studyNumberOfOrigin
    currentDate = date.today().strftime('%Y%m%d')
    now = datetime.now()
    currentTime = now.strftime('%H%M%S')
    dx = xV[1] - xV[0]
    dy = yV[0] - yV[1]
    for slc in range(siz[2]):
        if xV.ndim == 2 and yV.ndim==2:
            #xV is a num_cols x num slices matrix
            #yV is a num_rows x num_slices matrix
            #with x,y values varying across slices
            dx = xV[1,slc] - xV[0,slc]
            dy = yV[0,slc] - yV[1,slc]
            cerrImgPatPos = [xV[0,slc], yV[0,slc], zV[slc], 1]
        else:
            cerrImgPatPos = [xV[0], yV[0], zV[slc], 1]
        dcmImgPos = np.matmul(planC.scan[assocScanNum].cerrToDcmTransM, cerrImgPatPos)[:3]
        s_info = scn_info.ScanInfo()
        s_info.frameOfReferenceUID = forUID
        s_info.imagePositionPatient = dcmImgPos
        s_info.imageOrientationPatient = dcmImgOri
        s_info.grid1Units = dy
        s_info.grid2Units = dx
        s_info.zValue = zV[slc]
        s_info.sizeOfDimension1 = siz[0]
        s_info.sizeOfDimension2 = siz[1]
        s_info.imageType = modality
        s_info.seriesInstanceUID = seriesInstanceUID
        s_info.studyInstanceUID = studyInstanceUID
        s_info.studyDescription = studyDescription
        s_info.studyDate = studyDate
        s_info.studyTime = studyTime
        s_info.seriesDate = currentDate
        s_info.seriesTime = currentTime
        s_info.studyNumberOfOrigin = studyNumberOfOrigin
        scan_info.append(s_info)
    scan_info = scn_info.deduce_voxel_thickness(scan_info)
    scan.scanInfo = scan_info
    scan.scanArray = scan3M
    scan.scanUID = "CT." + seriesInstanceUID
    scan.scanType = modality
    scan.convertDcmToCerrVirtualCoords()
    #scan.convertDcmToRealWorldUnits()
    planC.scan.append(scan)
    return planC


def importDoseArray(dose3M, xV, yV, zV, planC, assocScanNum, doseInfo=None):
    """This routine imports rt dose from numpy array into planC

    Args:
        dose3M (numpy.ndarray): 3D dose array
        xV (numpy.ndarray): x-coordinates of dose grid
        yV (numpy.ndarray): y-coordinates of dose grid
        zV (numpy.ndarray): z-coordinates of dose grid
        planC (cerr.plan_container.PlanC): pyCERR's plan container object
        assocScanNum (int): Index of scan associated with dose
        doseInfo (dict, optional): Dictionary of attributes of cerr.dataclasses.dose.Dose
            to set on the new dose (default None), e.g. {'fractionGroupID': 'Plan A', 'doseUnits': 'GY'}.

    Returns:
        cerr.plan_container.PlanC: pyCERR's plan container object with dose imported to planC.dose

    Example:
        Add a uniform 2 Gy dose on the grid of scan 0. Keys of ``doseInfo`` are attribute
        names of :class:`cerr.dataclasses.dose.Dose`::

            import numpy as np
            from cerr import plan_container as pc

            xV, yV, zV = planC.scan[0].getScanXYZVals()
            dose3M = np.full(planC.scan[0].getScanArray().shape, 2.0)   # (rows, cols, slices)
            planC = pc.importDoseArray(dose3M, xV, yV, zV, planC, 0,
                                       {'fractionGroupID': 'Uniform', 'doseUnits': 'GY'})

    """

    #Initialize dose info
    dose_meta = rtds.Dose()
    currentDate = date.today().strftime('%Y%m%d')
    opt_info = dose_meta.__dict__.keys()

    # Populate assoc. scan UID
    assocScanUID = ""
    if assocScanNum is not None:
        assocScanUID = planC.scan[assocScanNum].scanUID
    dose_meta.doseUID = uid.createUID("dose")
    dose_meta.assocScanUID = assocScanUID

    # Get grid spacing
    dx = abs(np.median(np.diff(xV)))
    dy = -abs(np.median(np.diff(yV)))
    size = dose3M.shape

    # Populate dose metadata
    dose_meta.imageType = 'DOSE'
    dose_meta.dateWritten = currentDate
    if assocScanNum is not None:
        # The dose is on its scan's grid, so it shares the scan's frame of reference.
        dose_meta.frameOfReferenceUID = planC.scan[assocScanNum].scanInfo[0].frameOfReferenceUID
    dose_meta.doseArray = dose3M
    dose_meta.zValues = zV
    dose_meta.verticalGridInterval = dy
    dose_meta.horizontalGridInterval = dx
    dose_meta.coord1OFFirstPoint = xV[0]
    dose_meta.coord2OFFirstPoint = yV[0]
    dose_meta.coord3OfFirstPoint = zV[0]
    dose_meta.sizeOfDimension1 = size[1]
    dose_meta.sizeOfDimension2 = size[0]
    dose_meta.sizeOfDimension3 = size[2]
    cerrDosePatPos = [xV[0], yV[0], zV[-1], 1]
    dcmDosePtPos = np.matmul(planC.scan[assocScanNum].cerrToDcmTransM, cerrDosePatPos)[:3]
    dose_meta.imageOrientationPatient = planC.scan[assocScanNum].scanInfo[0].imageOrientationPatient
    dose_meta.imagePositionPatient = dcmDosePtPos
    dose_meta.Image2PhysicalTransM = dose_meta.getImage2PhysicalTransM(assocScanNum, planC)
    #dose_meta.convertDcmToCerrVirtualCoords(planC)


    if isinstance(doseInfo, dict):
        input_keys = doseInfo.keys()
        for input_key in input_keys:
            if input_key in opt_info:
                setattr(dose_meta, input_key, doseInfo[input_key])

    planC.dose.append(dose_meta)

    return planC


def importStructureMask(mask3M, assocScanNum, structName, planC, structNum=None):
    """This routine imports a binary mask into planC as a structure

    Args:
        mask3M (numpy.ndarray): binary mask containing segmentation, with the shape of the associated scan
        assocScanNum (int): index of scan from planC.scan associated with segmentation
        structName (str): name of structure
        planC (cerr.plan_container.PlanC): pyCERR's plan container object
        structNum (int or None): optional, index of structure object within planC.structure to replace

    Returns:
        cerr.plan_container.PlanC: pyCERR's plan container object with structure imported to planC.structure

    Example:
        Threshold scan 0 and add the result as a structure::

            from cerr import plan_container as pc

            mask3M = planC.scan[0].getScanArray() > 250          # same shape as the scan
            planC = pc.importStructureMask(mask3M, 0, 'Bone', planC)
            structNum = len(planC.structure) - 1

    """

    planC = structr.importStructureMask(mask3M, assocScanNum, structName, planC, structNum)
    return planC


def _orientationGroup(orientation, knownOrientations, tolerance=1e-3):
    """Index of an ImageOrientationPatient within the orientations of its series, adding it when it is new. Compared
    with a tolerance, not rounded: values of one volume can differ by a hair, also across a rounding boundary.

    Args:
        orientation (list): the 6 direction cosines
        knownOrientations (list): orientations seen so far in the series (appended to)
        tolerance (float): largest difference per direction cosine within one orientation

    Returns:
        int: index in knownOrientations
    """
    orientation = np.asarray(orientation, dtype=float)
    for index, known in enumerate(knownOrientations):
        if np.allclose(orientation, known, rtol=0, atol=tolerance):
            return index
    knownOrientations.append(orientation)
    return len(knownOrientations) - 1


def parseDcmHeader(fileList):
    """This routine parses header from DICOM files in the input directory

    Args:
        fileList (list): list of DICOM files

    Returns:
        pandas.DataFrame: Data frame containing header values of DICOM files. The header attributes consist of
        "PatientName","PatientID","StudyInstanceUID","SeriesInstanceUID","Modality",
        "bValue","TemporalPosition","TriggerTime","NumSlices","OrientationGroup","FilePath".
        OrientationGroup numbers the image orientations within a series (a localizer can hold several), so that
        each becomes its own scan.

    """

    from pydicom.misc import is_dicom
    from pydicom import dcmread
    import os
    from pydicom.tag import Tag
    from pydicom import dataelem

    # Patient Name, Patient ID, StudyInstanceUID, SeriesInstanceUID,
    # Modality, b-value * 3, temporalIndex, trigger, numSlices, EchoTime
    tag_list = [Tag(0x0010,0x0010), Tag(0x0010,0x0020), Tag(0x0020,0x000D), Tag(0x0020,0x000E),
        Tag(0x0008, 0x0060), Tag(0x0043,0x1039), Tag(0x0018,0x9087), Tag(0x0019,0x100C),
        Tag(0x0020,0x0100), Tag(0x0018,0x1060), Tag(0x0021,0x104F), Tag(0x0018,0x0081),
                Tag(0x0020,0x0012)]
    tag_heading = ["PatientName","PatientID","StudyInstanceUID","SeriesInstanceUID",
                   "Modality","bValue1","bValue2","bValue3","TemporalPosition",
                   "TriggerTime","NumSlices","EchoTime","AcquisitionNumber","OrientationGroup","FilePath"]
    orientationTag = Tag(0x0020,0x0037)
    seriesOrientations = {}  # SeriesInstanceUID -> the orientations seen so far

    img_meta = []
    #for root, _, files in os.walk(dcm_dir):
    for i,file_path in enumerate(fileList):
        #file_path = os.path.join(root, file)
        if is_dicom(file_path):
            ds = dcmread(file_path,specific_tags=[*tag_list, orientationTag])
            #tag_vals = [ds[t].value if t in ds else "" for t in tag_list]
            tag_vals = []
            for t in tag_list:
                if t in ds:
                    val = ds[t].value
                    if isinstance(val, dataelem.MultiValue):
                        val = tuple(val)
                    else: #isinstance(val, pydicom.valuerep.PersonName):
                        val = str(val)
                else:
                    val = ''
                tag_vals.append(val)
            orientations = seriesOrientations.setdefault(tag_vals[3], [])
            tag_vals.append(_orientationGroup(ds[orientationTag].value, orientations) if orientationTag in ds else 0)
            tag_vals.append(ds.filename)
            img_meta.append(tag_vals)
    df = pd.DataFrame(img_meta,columns=tag_heading)
    return df

