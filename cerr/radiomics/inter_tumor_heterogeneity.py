"""Inter-site tumor heterogeneity (ISTH) features: cSE, cluVar and cluDiss.

Python port of CERR's ``getInterTumorHeteroFeature.m`` and ``computeAffMatChars.m``
(CERR_core/ModelImplementationLibrary/RadiomicsModels).

Each tumor site is partitioned into sub-regions by k-means clustering of voxel-wise
Haralick texture and intensity. The squared Euclidean distances between the sub-region
centroids of all sites form an affinity matrix, whose texture is summarized as:

- ``cSE``: cluster size entropy proxy (spread of the level-by-size matrix),
- ``cluVar``: third-order moment of the level-by-size matrix,
- ``cluDiss``: cluster dissimilarity, fourth-order moment of the level-by-size matrix.

Reference:
    Veeraraghavan H, Vargas HA, Jimenez Sanchez A, et al. Computed Tomography Measures of
    Inter-site tumor Heterogeneity for Classifying Outcomes in High-Grade Serous Ovarian
    Carcinoma: a Retrospective Study. bioRxiv 531046; doi: https://doi.org/10.1101/531046
"""

import warnings

import numpy as np
from scipy import ndimage
from sklearn.cluster import KMeans

import cerr.contour.rasterseg as rs
from cerr.radiomics import texture_utils
from cerr.radiomics.texture_filters import quantizeForPatchCooccur
from cerr.utils.mask import computeBoundingBox

# Haralick maps clustered with the image intensity (6th feature), as in CERR
HARALICK_FEATURES = ['Energy', 'Entropy', 'Contrast', 'Corr', 'InvDiffMom']


def getDefaultTextureParams():
    """Default patch-wise Haralick settings for ISTH features.

    As in CERR's example, except ``binWidth``: 5 (HU, for CT) instead of 0.05, which suits
    normalized images.

    Returns:
        dict: Parameters for the ``'HaralickCooccurance'`` filter of
        :func:`cerr.radiomics.texture_utils.processImage`.
    """
    return {'Type': 'all',
            'Directionality': 2,       # 1: 3D (13 directions), 2: 2D (4 directions)
            'NumLevels': None,
            'binWidth': 5,             # HU (CERR's example: 0.05, for normalized images)
            'minIntensity': None,
            'maxIntensity': None,
            'PatchSize': [2, 2, 0],    # patch radius in voxels (rows, cols, slices)
            'NumThreads': None}        # None: all cores (numba's setting)


def _matlabColon(start, step, stop):
    """Values of MATLAB's ``start:step:stop`` (with its round-off tolerance)."""
    if step == 0 or (stop - start) / step < 0:
        return np.zeros(0)
    num = int(np.floor((stop - start) / step + 1e-10)) + 1
    return start + step * np.arange(num)


def _matlabHist(valV, centersV):
    """Counts of MATLAB ``hist(valV, centersV)`` for a vector of bin centers."""
    centersV = np.asarray(centersV, dtype=float)
    if centersV.size == 1:
        return np.array([float(np.size(valV))])
    edgesV = (centersV[:-1] + centersV[1:]) / 2
    binV = np.searchsorted(edgesV, valV, side='right')
    return np.bincount(binV, minlength=centersV.size).astype(float)


def computeAffMatChars(affMatM, numLevels=10, minAThresh=1):
    """Characterize an affinity matrix by the sizes of its iso-level clusters.

    Port of CERR ``computeAffMatChars.m``. The matrix is quantized into ``numLevels`` levels
    (zeros are left out), 8-connected regions are found per level, and a level-by-size
    matrix of region counts is summarized.

    Args:
        affMatM (np.ndarray): 2D affinity matrix (e.g. scaled to 0..256).
        numLevels (int): [optional, default=10] Number of quantization levels.
        minAThresh (int): [optional, default=1] Minimum region area.

    Returns:
        tuple:
            - cvar (float): std of the column-wise std of the level-by-size matrix (cSE).
            - ckurt (float): 3rd-order moment of the level-by-size matrix (cluVar).
            - cskew (float): 4th-order moment of the level-by-size matrix (cluDiss).
            - aseg (np.ndarray): Quantized affinity matrix.
            - levelSizeMat (np.ndarray): ``numLevels x numSizes`` region counts.

        The names follow the MATLAB code; :func:`getInterTumorHeteroFeature` reports them
        as cSE, cluVar and cluDiss.
    """
    affMatM = np.asarray(affMatM, dtype=float)
    ulabels = np.arange(1, numLevels + 1)
    aseg = quantizeForPatchCooccur(affMatM, numLevels)
    aseg[affMatM < np.finfo(float).eps] = 0

    eightConn = np.ones((3, 3), dtype=int)
    clustersC = []
    maxA, minA = 0, 10000
    for lev in ulabels:
        labelM, numComp = ndimage.label(aseg == lev, structure=eightConn)
        if numComp == 0:
            clustersC.append(np.zeros(10))
        else:
            areaV = np.bincount(labelM.ravel())[1:].astype(float)
            clustersC.append(areaV)
            maxA = max(maxA, areaV.max())
            minA = min(minA, areaV.min())

    minA = max(minAThresh, minA)
    if minA == maxA:
        minA = maxA - 5

    r = (maxA - minA) / 10
    levels = _matlabColon(minA + 1, r, maxA)

    levelSizeMat = np.zeros((numLevels, levels.size))
    for n, c in enumerate(clustersC):
        sel = c[c >= minA]
        if sel.size == 0:
            continue
        levelSizeMat[n, :] = _matlabHist(sel, levels)

    meanLevel = np.mean(ulabels / ulabels.sum())
    meanSize = np.mean(levels / levels.sum())
    colStdV = np.std(levelSizeMat, axis=0, ddof=1)
    cvar = float(np.std(colStdV, ddof=1)) if colStdV.size > 1 else 0.0

    iM, jM = np.meshgrid(np.arange(1, numLevels + 1), np.arange(1, levels.size + 1), indexing='ij')
    dM = iM + jM - meanLevel - meanSize
    ckurt = float(np.sum(dM ** 3 * levelSizeMat) / levelSizeMat.size)
    cskew = float(np.sum(dM ** 4 * levelSizeMat) / levelSizeMat.size)

    return cvar, ckurt, cskew, aseg, levelSizeMat


def getSiteClusterFeatures(scan3M, mask3M, textureParamS, nCenters, randomState=None):
    """Cluster one tumor site into sub-regions and return their mean features.

    Args:
        scan3M (np.ndarray): 3D scan in real-world units (e.g. HU).
        mask3M (np.ndarray(dtype=bool)): Site mask, same shape as ``scan3M``.
        textureParamS (dict): Patch-wise Haralick parameters (see :func:`getDefaultTextureParams`).
        nCenters (int): Number of k-means clusters.
        randomState (int or np.random.Generator): [optional] Seed for k-means.

    Returns:
        np.ndarray: ``(nClusters, 6)`` mean Energy, Entropy, Contrast, Corr, InvDiffMom and
        intensity per sub-region.
    """
    minr, maxr, minc, maxc, mins, maxs, __ = computeBoundingBox(mask3M)
    simg = np.asarray(scan3M, dtype=float)[minr:maxr + 1, minc:maxc + 1, mins:maxs + 1]
    cropMask3M = np.asarray(mask3M, dtype=bool)[minr:maxr + 1, minc:maxc + 1, mins:maxs + 1]

    outS = texture_utils.processImage('HaralickCooccurance', simg, cropMask3M, dict(textureParamS))

    # Voxels in MATLAB find() order (column-major), features as columns
    maskIdxV = np.flatnonzero(cropMask3M.ravel(order='F'))
    mapsC = [outS[name] for name in HARALICK_FEATURES] + [simg]
    data = np.column_stack([m.ravel(order='F')[maskIdxV] for m in mapsC])

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        meanFeatV = np.nan_to_num(np.nanmean(data, axis=0), nan=0.0)
    sdata = data[:, meanFeatV != 0]

    km = KMeans(n_clusters=nCenters, init='k-means++', n_init=1, max_iter=100,
                random_state=randomState)
    labelV = km.fit_predict(sdata)

    clusterFeatC = [data[labelV == lab, :].mean(axis=0) for lab in np.unique(labelV)]
    return np.vstack(clusterFeatC)


def getInterTumorHeteroFeature(structNumV, textureParamS, nCenters, planC, randomState=None):
    """Compute inter-site tumor heterogeneity features cSE, cluVar and cluDiss.

    Port of CERR ``getInterTumorHeteroFeature.m``. All structures must be on the same scan.

    Args:
        structNumV (sequence of int): Indices of the tumor sites in ``planC.structure``.
        textureParamS (dict): Patch-wise Haralick parameters (see :func:`getDefaultTextureParams`):
            ``Type``, ``Directionality`` (1: 3D, 2: 2D), ``NumLevels``, ``binWidth``,
            ``minIntensity``, ``maxIntensity``, ``PatchSize`` (patch radius in voxels) and
            optionally ``NumThreads``.
        nCenters (int): Number of k-means clusters (sub-regions) per site.
        planC (cerr.plan_container.PlanC): pyCERR's plan container object.
        randomState (int or np.random.Generator): [optional, default=None] Seed for k-means.
            k-means starts from random centers, so results vary between runs unless set
            (MATLAB's ``kmeans`` is random too).

    Returns:
        dict or None: ``{'cSE': float, 'cluVar': float, 'cluDiss': float}``, or None when the
        structures are associated with different scans.

    Example:
        ::

            from cerr.radiomics import inter_tumor_heterogeneity as isth

            textureParamS = isth.getDefaultTextureParams()
            textureParamS['NumLevels'] = 32
            featureS = isth.getInterTumorHeteroFeature([0, 1, 2, 3], textureParamS, 5, planC,
                                                       randomState=0)
            cluDiss = featureS['cluDiss']
    """
    structNumV = [int(s) for s in np.atleast_1d(structNumV)]
    scanNumV = [planC.structure[s].getStructureAssociatedScan(planC) for s in structNumV]
    if len(set(scanNumV)) != 1:
        return None
    scanNum = scanNumV[0]
    scan3M = planC.scan[scanNum].getScanArray().astype(float)
    rng = np.random.default_rng(randomState) if randomState is not None else None

    siteFeatC = []
    for structNum in structNumV:
        # Stack only the slices the structure is on, as CERR's rasterToMask does
        slcMask3M, uniqueSlicesV = rs.raster_to_mask(planC.structure[structNum].rasterSegments,
                                                     scanNum, planC)
        if len(uniqueSlicesV) == 0:
            raise ValueError(f'Structure {structNum} is empty')
        siteSeed = None if rng is None else int(rng.integers(2 ** 31 - 1))
        siteFeatC.append(getSiteClusterFeatures(scan3M[:, :, uniqueSlicesV], slcMask3M,
                                                textureParamS, nCenters, siteSeed))
    siteClusterFeats = np.vstack(siteFeatC)

    return computeISTHFromClusterFeatures(siteClusterFeats)


def computeISTHFromClusterFeatures(siteClusterFeats):
    """ISTH features from the stacked sub-region features of all sites.

    Args:
        siteClusterFeats (np.ndarray): ``(nSites * nCenters, nFeatures)`` sub-region features.

    Returns:
        dict: ``{'cSE': float, 'cluVar': float, 'cluDiss': float}``. All are 0.0, with a
        warning, if the affinity matrix cannot be characterized (as in CERR's catch block).
    """
    diffM = siteClusterFeats[:, None, :] - siteClusterFeats[None, :, :]
    affmat = np.sum(diffM ** 2, axis=2)
    try:
        maxdist = max(float(np.max(affmat)), 0.0)
        mindist = 0.0
        if maxdist == mindist:
            raise ValueError('All sub-region features are identical')
        amat = np.minimum(1, (affmat - mindist) / (maxdist - mindist)) * 256
        cSE, cluVar, cluDiss, __, __ = computeAffMatChars(amat)
    except Exception as err:
        warnings.warn(f'Error in computing the affinity matrix: {err}')
        cSE, cluVar, cluDiss = 0.0, 0.0, 0.0
    return {'cSE': cSE, 'cluVar': cluVar, 'cluDiss': cluDiss}
