"""Dose-volume histograms and dose metrics.

:func:`getDVH` returns the dose and volume of each voxel of a structure, :func:`doseHist`
bins them into a histogram, and the metric functions (:func:`Dx`, :func:`Vx`,
:func:`meanDose`, :func:`minDose`, :func:`maxDose`, :func:`medianDose`, :func:`MOHx`,
:func:`MOCx`, :func:`eud`) compute standard DVH metrics from it. See the
:doc:`/user_guide/dvh` guide.
"""
import numpy as np
from cerr.dataclasses import scan as scn

EPS = np.finfo(float).eps

def getDVH(structNum, doseNum, planC):
    """Routine to calculate Dose and Volume vectors to be used for Histogram calculation

    Args:
        structNum (int): Index of the structure in ``planC.structure``
        doseNum (int): Index of the dose in ``planC.dose``
        planC (cerr.plan_container.PlanC): pyCERR's plan container object

    Returns:
        np.ndarray (dosesV): dose at each voxel of the structure, interpolated at the voxel centers
        np.ndarray (volsV): volume in cc of each voxel in dosesV
        int (isError): error flag. 0: No error, 1: the structure has no voxels

    Example:
        Mean dose and D95 of structure 0 for dose 0::

            from cerr import dvh

            dosesV, volsV, isErr = dvh.getDVH(0, 0, planC)
            doseBinsV, volsHistV = dvh.doseHist(dosesV, volsV, 0.05)
            print(volsV.sum())                              # structure volume, cc
            print(dvh.meanDose(doseBinsV, volsHistV))
            print(dvh.Dx(doseBinsV, volsHistV, 95, 1))      # D95%

    """


    # Get the scan number associated with the requested structure.
    assocScanUID = planC.structure[structNum].assocScanUID
    scanSet = scn.getScanNumFromUID(assocScanUID,planC)

    ROIImageSize = [
        planC.scan[scanSet].scanInfo[0].sizeOfDimension1,
        planC.scan[scanSet].scanInfo[0].sizeOfDimension2
    ]

    deltaY = planC.scan[scanSet].scanInfo[0].grid1Units

    # Get raster segments for structure.
    segmentsM = planC.structure[structNum].rasterSegments

    isError = 0
    if not np.any(segmentsM):
        isError = 1
    numSegs = segmentsM.shape[0]

    # Relative sampling of ROI voxels in this place, compared to CT spacing.
    # Set when rasterSegments are generated (usually on import).
    sampleRate = 1

    # Sample the rows
    indFullV = list(range(1, numSegs + 1))
    if sampleRate != 1:
        indFullV = [i for i in range(1, len(indFullV) + 1) if (i + sampleRate - 1) % sampleRate == 0]

    # Block process to avoid swamping on large structures
    DVHBlockSize = 50

    blocks = int(np.ceil(len(indFullV) / DVHBlockSize))
    volsV = []
    dosesV = []

    start = 0

    for b in range(blocks):

        # Build the interpolation points matrix

        dummy = np.zeros(DVHBlockSize * ROIImageSize[1])
        x1V = dummy.copy()
        y1V = dummy.copy()
        z1V = dummy.copy()
        volsSectionV = dummy.copy()

        if start + DVHBlockSize > len(indFullV):
            stop = len(indFullV)
        else:
            stop = start + DVHBlockSize

        indV = indFullV[start:stop]
        tol = 1e-5
        mark = 0
        for i in indV:

            tmpV = segmentsM[i - 1, 0:10]
            delta = tmpV[4] * sampleRate
            xV = np.arange(tmpV[2], tmpV[3]+tol, delta)
            len_x = len(xV)
            rangeV = np.ones(len_x)
            yV = tmpV[1] * rangeV
            zV = tmpV[0] * rangeV
            sliceThickness = tmpV[9]
            v = delta * (deltaY * sampleRate) * sliceThickness
            x1V[mark: (mark + len_x)] = xV
            y1V[mark: (mark + len_x)] = yV
            z1V[mark: (mark + len_x)] = zV
            volsSectionV[mark:mark + len_x] = v
            mark += len_x

        # Cut unused matrix elements
        x1V = x1V[:mark]
        y1V = y1V[:mark]
        z1V = z1V[:mark]
        volsSectionV = volsSectionV[:mark]

        # Interpolate.
        dosesSectionV = planC.dose[doseNum].getDoseAt(x1V, y1V, z1V)

        dosesV.extend(dosesSectionV)
        volsV.extend(volsSectionV)

        start = stop

    # volsV = volsV * sampleRate**2  # must account for sampling rate!
    dosesV = np.asarray(dosesV,dtype=float)
    volsV = np.asarray(volsV,dtype=float)

    return dosesV, volsV, isError

def accumulate(V1, V2, indV):
    """Accumulate values from V2 into V1 at positions specified by indV.

    For each element in V2, adds its value to V1 at the corresponding index
    given by indV.  Operates in-place and also returns the modified V1.

    Args:
        V1 (np.ndarray): Target array that will be updated in-place.
        V2 (np.ndarray): Source values to add into V1.
        indV (np.ndarray): Integer index array; indV[i] is the position in V1
            where V2[i] should be accumulated.

    Returns:
        np.ndarray: The updated V1 array.
    """
    for i in range(len(V2)):
        V1[indV[i]] += V2[i]
    return V1

def doseHist(doseV, volsV, binWidth):
    """Routine to calculate Dose Volume Histogram from input dose and volume vectors

    Args:
        doseV (List): vector of dose values for voxels in structNum
        volsV (List): vector of volumes corresponding to voxels in dosesV
        binWidth (float): Bin-width of dose bins.

    Returns:
        List (doseBinsV): vector of dose bin centers.
        List (volsHistV): vector of volumes accumulated in corresponding dose bins.

    Example:
        Differential and cumulative DVH with 0.05 Gy bins::

            import numpy as np
            from cerr import dvh

            dosesV, volsV, isErr = dvh.getDVH(0, 0, planC)
            doseBinsV, volsHistV = dvh.doseHist(dosesV, volsV, 0.05)
            cumVolsPctV = np.cumsum(volsHistV[::-1])[::-1] / volsHistV.sum() * 100

    """

    bufferNum = 1e-10
    if np.min(doseV) >= 0:
        maxD = np.max(doseV)

        indV = np.asarray(np.ceil(bufferNum + (doseV / binWidth)),dtype=int) - 1

        maxBin = np.ceil(bufferNum + (maxD / binWidth))

        doseBinsV = (np.arange(1, maxBin + 1) - 1) * binWidth + binWidth / 2

        volsHistV = np.zeros(int(maxBin), dtype=float)

        volsHistV = accumulate(volsHistV, volsV, indV)

    else:
        maxD = np.max(doseV)
        minD = np.min(doseV)

        indV = np.asarray(np.ceil(doseV / binWidth),dtype=int)
        indV = indV - np.min(indV)

        maxBin = np.ceil((maxD / binWidth) + bufferNum)
        minBin = np.ceil((minD / binWidth))

        doseBinsV = (np.arange(minBin, maxBin + 1) - 1) * binWidth + binWidth / 2

        volsHistV = np.zeros(int(maxBin - minBin + 1), dtype=float)

        volsHistV = accumulate(volsHistV, volsV, indV)

    return doseBinsV, volsHistV


#
# # Example usage
# doseV = np.array([1.2, 2.5, 3.5, 2.0, 1.5, 3.0])
# volsV = np.array([10, 20, 15, 25, 30, 40])
# binWidth = 1.0
#
# doseBinsV, volsHistV = doseHist(doseV, volsV, binWidth)
# print("Dose Bins:", doseBinsV)
# print("Volumes Histogram:", volsHistV)

def _meanDoseOfVolumeTail(doseBinsV, volsHistV, volCutoff, volumeType, hottest, name):
    """Volume-weighted mean dose of the hottest or coldest volCutoff of a structure.

    Whole bins are taken from the hot (or cold) end of the histogram, plus only
    the fraction of the bin straddling the cutoff that is needed to reach the
    requested volume exactly. Taking or dropping that whole bin instead makes the
    result depend on how much volume happens to share the boundary bin.

    See MOHx and MOCx for the arguments; name is used in error messages.
    """
    if isinstance(volCutoff, dict):  # for use with ROE
        if 'percent' in volCutoff:
            raise ValueError(f"{name} parameter 'percent' was renamed; use 'volCutoff' "
                             "(with 'volType': 1 for percent, 0 for cc).")
        volumeType = volCutoff['volType']['val'] if 'volType' in volCutoff else 1
        volCutoff = volCutoff['volCutoff']['val']
    if volumeType is None:
        volumeType = 1  # percent
    if volumeType not in (0, 1):
        raise ValueError(f'{name}: volumeType must be 0 (cc) or 1 (percent), got {volumeType!r}')

    doseBinsV = np.asarray(doseBinsV, dtype=float)
    volsHistV = np.asarray(volsHistV, dtype=float)
    totalVol = volsHistV.sum()
    if totalVol <= 0:
        raise ValueError(f'{name}: the dose-volume histogram contains no volume')

    if volumeType == 1:
        if not 0 <= volCutoff <= 100:
            raise ValueError(f'{name}: volCutoff must be within 0-100 percent, got {volCutoff}')
        targetVol = volCutoff / 100 * totalVol
    else:
        # Allow for rounding when the whole structure volume is requested.
        if not 0 <= volCutoff <= totalVol * (1 + 1e-9):
            raise ValueError(f'{name}: volCutoff must be within 0-{totalVol:.6g} cc '
                             f'(the structure volume), got {volCutoff}')
        targetVol = min(volCutoff, totalVol)

    if hottest:
        doseBinsV, volsHistV = doseBinsV[::-1], volsHistV[::-1]
    if targetVol == 0:
        # Limit of a vanishing volume: the most extreme bin that holds volume.
        return float(doseBinsV[np.argmax(volsHistV > 0)])

    volBeforeV = np.concatenate(([0.0], np.cumsum(volsHistV)[:-1]))
    takenV = np.clip(targetVol - volBeforeV, 0.0, volsHistV)
    return float(np.sum(doseBinsV * takenV) / takenV.sum())


def MOHx(doseBinsV, volsHistV, volCutoff, volumeType=None):
    """
    This routine computes the mean dose of the hottest volCutoff of the structure.

    Exactly the requested volume is averaged: when the cutoff falls inside a
    dose bin, only the needed fraction of that bin is included. The result is
    resolved to within half a dose bin, like the other histogram metrics.

    Args:
        doseBinsV (List): vector of dose bin centers.
        volsHistV (List): vector of volumes accumulated in corresponding dose bins.
        volCutoff (float): volume of the hottest region, in percent or cc.
        volumeType (int): 1: volCutoff is a percentage of the structure (default).
                          0: volCutoff is an absolute volume in cc.

    Returns:
        Float: mean dose of the hottest volCutoff

    Raises:
        ValueError: if volCutoff is outside 0-100 percent or larger than the
            structure volume, or if the histogram contains no volume.

    Example:
        Mean dose of the hottest 5% and of the hottest 2 cc of the structure::

            moh5 = dvh.MOHx(doseBinsV, volsHistV, 5)
            moh2cc = dvh.MOHx(doseBinsV, volsHistV, 2, 0)

    """
    return _meanDoseOfVolumeTail(doseBinsV, volsHistV, volCutoff, volumeType,
                                 hottest=True, name='MOHx')


def MOCx(doseBinsV, volsHistV, volCutoff, volumeType=None):
    """
    This routine computes the mean dose of the coldest volCutoff of the structure.

    Exactly the requested volume is averaged: when the cutoff falls inside a
    dose bin, only the needed fraction of that bin is included. The result is
    resolved to within half a dose bin, like the other histogram metrics.

    Args:
        doseBinsV (List): vector of dose bin centers.
        volsHistV (List): vector of volumes accumulated in corresponding dose bins.
        volCutoff (float): volume of the coldest region, in percent or cc.
        volumeType (int): 1: volCutoff is a percentage of the structure (default).
                          0: volCutoff is an absolute volume in cc.

    Returns:
        Float: mean dose of the coldest volCutoff

    Raises:
        ValueError: if volCutoff is outside 0-100 percent or larger than the
            structure volume, or if the histogram contains no volume.

    Example:
        Mean dose of the coldest 5% and of the coldest 2 cc of the structure::

            moc5 = dvh.MOCx(doseBinsV, volsHistV, 5)
            moc2cc = dvh.MOCx(doseBinsV, volsHistV, 2, 0)

    """
    return _meanDoseOfVolumeTail(doseBinsV, volsHistV, volCutoff, volumeType,
                                 hottest=False, name='MOCx')


def Vx(doseBinsV, volsHistV, doseCutoff, volumeType=None):
    """
    This routine computes the volume receiving at least x dose.

    Args:
        doseBinsV: (List): vector of dose bin centers.
        volsHistV (List): vector of volumes accumulated in corresponding dose bins.
        doseCutoff: dose cutoff in Gy.
        volumeType (int): 0: Return output volume as absolute cc (default).
                          1: Return output volume as a fraction (0 to 1) of the structure volume.
                          2: Return output volume as a percentage (0 to 100) of the structure volume.

    Returns:
        Float: Volume (absolute cc, fraction or percentage)

    Example:
        Volume receiving at least 20 Gy::

            v20cc = dvh.Vx(doseBinsV, volsHistV, 20, 0)     # absolute, cc
            v20frac = dvh.Vx(doseBinsV, volsHistV, 20, 1)   # fraction of the structure, 0-1
            v20pct = dvh.Vx(doseBinsV, volsHistV, 20, 2)    # percent of the structure, 0-100

    """

    if isinstance(doseCutoff, dict):  # For use with ROE
        volumeType = doseCutoff['volumeType']['val'] #0: cc, 1:fraction (0-1) 2: Percent (0-100)
        doseCutoff = doseCutoff['doseCutOff']['val']

    if volumeType is None:
        volumeType = 0   #By deafult, return vol in cc.

    # Add 0 to the beginning of volsHistV
    volsHistV = np.insert(volsHistV, 0, 0)

    cumVolsV = np.cumsum(volsHistV)
    cumVols2V = cumVolsV[-1] - cumVolsV
    inds = np.where(doseBinsV >= doseCutoff)[0]
    if len(inds) == 0:
        vx = 0
    else:
        vx = cumVols2V[np.min(inds)]

    if volumeType == 1:
        vx = vx / cumVolsV[-1]
    elif volumeType == 2:
        vx = vx / cumVolsV[-1] * 100
    else:
        # warning('Vx is being calculated in absolute terms.')
        pass

    return vx


def Dx(doseBinsV, volsHistV, volCutoff, volumeType=None):
    """"
    This routine computes the minimum dose to the hottest x% volume.

    Args:
        doseBinsV: (List): vector of dose bin centers.
        volsHistV (List): vector of volumes accumulated in corresponding dose bins.
        volCutoff: volume cutoff in cc or percentage.
        volumeType (int): 0: volume is input in absolute cc.
                          1: volume is input in percentage (default).

    Returns:
        Float: Minimum dose to the hottest volCutoff of the structure

    Example:
        Minimum dose to the hottest 95% and to the hottest 2 cc::

            d95 = dvh.Dx(doseBinsV, volsHistV, 95, 1)       # volume given in percent
            d2cc = dvh.Dx(doseBinsV, volsHistV, 2, 0)       # volume given in cc

    """

    if isinstance(volCutoff, dict):  # for use with ROE
        if 'volType' in volCutoff:
            raise ValueError("Dx parameter 'volType' was renamed; use 'volumeType' "
                             "(0 for cc, 1 for percent, 2 for fraction).")
        volumeType = volCutoff['volumeType']['val']
        volCutoff = volCutoff['volCutoff']['val']

    # Check if volumeType variable exists
    if volumeType is None:
        # warning('Input volume assumed to be in percentage. Set volumeType=0 for absolute values.')
        volumeType = 1 # in percentage
    if volumeType == 0: # convert to percentage
        volCutoff = volCutoff / np.sum(volsHistV) * 100

    cumVolsV = np.cumsum(volsHistV)
    cumVols2V = cumVolsV[-1] - cumVolsV
    if volCutoff == 0:
        volCutoff += np.finfo(float).eps
    ind = np.where(np.array(cumVols2V) / cumVolsV[-1] < volCutoff / 100)[0]
    if len(ind) > 0:
        ind = np.min(ind)
        dx = doseBinsV[ind]
    else:
        dx = 0

    return dx

def meanDose(doseBinsV, volsHistV):
    """
    This routine computes the mean dose

    Args:
        doseBinsV: (List): vector of dose bin centers.
        volsHistV (List): vector of volumes accumulated in corresponding dose bins.

    Returns:
        Float: Mean dose

    """

    return np.sum(doseBinsV * volsHistV) / np.sum(volsHistV)

def minDose(doseBinsV, volsHistV):
    """
    This routine computes the minimum dose

    Args:
        doseBinsV: (List): vector of dose bin centers.
        volsHistV (List): vector of volumes accumulated in corresponding dose bins.

    Returns:
        Float: Minimum dose

    """

    ind = np.where(volsHistV != 0)[0][0]
    return doseBinsV[ind]

def maxDose(doseBinsV, volsHistV):
    """
    This routine computes the maximum dose

    Args:
        doseBinsV: (List): vector of dose bin centers.
        volsHistV (List): vector of volumes accumulated in corresponding dose bins.

    Returns:
        Float: Maximum dose

    """

    ind = np.where(volsHistV != 0)[0][-1]
    return doseBinsV[ind]

def medianDose(doseBinsV, volsHistV):
    """
    This routine computes the median dose, i.e. the dose that half of the
    structure volume receives at least (volume-weighted median, D50%).

    Args:
        doseBinsV: (List): vector of dose bin centers.
        volsHistV (List): vector of volumes accumulated in corresponding dose bins.

    Returns:
        Float: Median dose

    """

    doseBinsV = np.atleast_1d(np.asarray(doseBinsV, dtype=float))
    volsHistV = np.atleast_1d(np.asarray(volsHistV, dtype=float))

    # First dose bin at which the cumulative volume reaches half of the total
    cumVolsV = np.cumsum(volsHistV)
    halfVol = cumVolsV[-1] / 2
    ind = int(np.searchsorted(cumVolsV, halfVol, side='left'))
    ind = min(ind, len(doseBinsV) - 1)

    # Exactly half of the volume lies at or below this bin: the median falls
    # between it and the next non-empty bin
    if np.isclose(cumVolsV[ind], halfVol):
        nextInds = np.where(volsHistV[ind + 1:] != 0)[0]
        if len(nextInds) > 0:
            return (doseBinsV[ind] + doseBinsV[ind + 1 + nextInds[0]]) / 2

    return doseBinsV[ind]

def eud(doseBinsV, volsHistV, exponent):
    """
    This routine computes the equivalent uniform dose given DVH and exponent.

    Args:
        doseBinsV: (List): vector of dose bin centers.
        volsHistV (List): vector of volumes accumulated in corresponding dose bins.
        exponent (int): exponent.

    Returns:
        Float: EUD

    Example:
        gEUD for a tumor (cold spots dominate) and a serial organ (hot spots dominate)::

            eudTumor = dvh.eud(doseBinsV, volsHistV, -10)
            eudSerial = dvh.eud(doseBinsV, volsHistV, 8)

    """
    if isinstance(exponent, dict):  # for use with ROE
        exponent = 1 / exponent['n']['val']

    doseBinsV = np.atleast_1d(np.asarray(doseBinsV, dtype=float))
    volsHistV = np.atleast_1d(np.asarray(volsHistV, dtype=float))
    totalVolume = np.sum(volsHistV)
    a = exponent + EPS

    result = np.sum((doseBinsV ** a) * (volsHistV / totalVolume)) ** (1 / a)
    return result
