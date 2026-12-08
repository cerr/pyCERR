"""Numba kernel for patch-wise Haralick texture maps.

Used by :func:`cerr.radiomics.texture_filters.textureByPatchCombineCooccur`. Each voxel's
patch is processed independently, with rows in parallel. Its co-occurring gray-level pairs
are written as codes ``(i-1)*nL + (j-1)``, counted, and reduced cell by cell:

* dense mode (``nL * nL`` up to :data:`MAX_DENSE_CELLS`): counts go into a per-thread
  ``nL x nL`` array; only the touched cells are read and reset, so the cost per voxel is
  proportional to the number of voxel pairs in a patch;
* sort mode (more gray levels): the codes are sorted and counted run by run, which needs no
  memory proportional to ``nL**2``.

The kernel runs on numba's current thread count (``numba.set_num_threads``); the caller
sets it from its ``numThreads`` argument. ``denseHist`` needs one row per thread.
"""

import numba
import numpy as np
from numba import njit, prange

# Row of each feature in the kernel's output, in the order of HARALICK_PATCH_FEATURES
ENERGY, ENTROPY, SUM_AVG, CORR, INV_DIFF_MOM, CONTRAST, CLUST_SHADE, CLUST_PROMINENCE, \
    HARAL_CORR = range(9)

# Largest nL * nL co-occurrence array kept per thread (int32 counts: 16 MB, nL <= 2048)
MAX_DENSE_CELLS = 1 << 22


@njit(inline='always')
def _writeFeatures(uniqCodes, uniqCnts, nu, k, nL, margin, rowsTouched, nRows,
                   outIndex, out, r, c, s):
    """Haralick features of one voxel from its distinct cells and counts.

    Probabilities are counts / total, so they sum to 1. A patch without any valid voxel
    pair has all features 0; correlations are 0 where their variance is 0.
    """
    if k == 0:
        for m in range(nRows):
            margin[rowsTouched[m]] = 0
        return                            # out[...] is zero-initialized
    denom = float(k)
    energy = 0.0
    entropy = 0.0
    sumAvg = 0.0
    invDiffMom = 0.0
    contrast = 0.0
    sumIJ = 0.0
    mu = 0.0
    for m in range(nu):
        code = uniqCodes[m]
        p = uniqCnts[m] / denom
        i = code // nL + 1
        j = code % nL + 1
        d = i - j
        energy += p * p
        entropy -= p * np.log2(p)         # p > 0 for every stored cell
        sumAvg += (i + j) * p
        invDiffMom += p / (1.0 + d * d)
        contrast += d * d * p
        sumIJ += i * j * p
        mu += j * p

    sig = 0.0
    cov = 0.0
    shade = 0.0
    prominence = 0.0
    for m in range(nu):
        code = uniqCodes[m]
        p = uniqCnts[m] / denom
        di = code // nL + 1 - mu
        dj = code % nL + 1 - mu
        sig += dj * dj * p
        cov += di * dj * p
        t = di + dj
        t3 = t * t * t
        shade += t3 * p
        prominence += t3 * t * p

    # Marginal px(l) = sum_j p(l, j): sum of squares over the touched rows, then reset
    sumPx2 = 0.0
    for m in range(nRows):
        px = margin[rowsTouched[m]] / denom
        sumPx2 += px * px
        margin[rowsTouched[m]] = 0
    muX = 1.0 / nL
    sigX = (sumPx2 - 2.0 * muX + nL * muX * muX) / nL      # sum of p is 1

    if outIndex[ENERGY] >= 0:
        out[outIndex[ENERGY], r, c, s] = energy
    if outIndex[ENTROPY] >= 0:
        out[outIndex[ENTROPY], r, c, s] = entropy
    if outIndex[SUM_AVG] >= 0:
        out[outIndex[SUM_AVG], r, c, s] = sumAvg
    if outIndex[CORR] >= 0:
        out[outIndex[CORR], r, c, s] = cov / sig if sig > 0 else 0.0
    if outIndex[INV_DIFF_MOM] >= 0:
        out[outIndex[INV_DIFF_MOM], r, c, s] = invDiffMom
    if outIndex[CONTRAST] >= 0:
        out[outIndex[CONTRAST], r, c, s] = contrast
    if outIndex[CLUST_SHADE] >= 0:
        out[outIndex[CLUST_SHADE], r, c, s] = shade
    if outIndex[CLUST_PROMINENCE] >= 0:
        out[outIndex[CLUST_PROMINENCE], r, c, s] = prominence
    if outIndex[HARAL_CORR] >= 0:
        out[outIndex[HARAL_CORR], r, c, s] = (sumIJ - muX * muX) / sigX if sigX > 0 else 0.0


@njit(parallel=True, cache=True, nogil=True)
def patchCooccurFeatures(qPad, calcInd, pairShifts, nL, padV, outIndex, out, denseHist):
    """Fill ``out`` with patch-wise Haralick features.

    Args:
        qPad (np.ndarray(int32)): Gray levels 1..nL, 0 for no voxel, padded by ``padV``.
        calcInd (np.ndarray(bool)): (rows, cols, slices) voxels to compute.
        pairShifts (np.ndarray(int64)): (K, 6) patch positions of each voxel pair, relative
            to the patch centre: (ar, ac, as, br, bc, bs).
        nL (int): Number of gray levels.
        padV (np.ndarray(int64)): Padding of ``qPad`` per dimension.
        outIndex (np.ndarray(int64)): For each of the 9 features, its row in ``out`` or -1.
        out (np.ndarray(float)): (nOut, rows, cols, slices), zero-initialized.
        denseHist (np.ndarray(int32)): (numba.get_num_threads(), nL * nL) zeros for dense
            mode, or (numba.get_num_threads(), 0) for sort mode.
    """
    nR, nC, nS = calcInd.shape
    numPairs = pairShifts.shape[0]
    pr, pc, ps = padV[0], padV[1], padV[2]
    dense = denseHist.shape[1] > 0
    margins = np.zeros((denseHist.shape[0], nL), dtype=np.int32)

    for rowSlc in prange(nR * nS):
        s = rowSlc // nR
        r = rowSlc % nR
        tid = numba.get_thread_id()
        hist = denseHist[tid]
        margin = margins[tid]
        codes = np.empty(2 * numPairs, dtype=np.int64)
        uniqCodes = np.empty(2 * numPairs, dtype=np.int64)
        uniqCnts = np.empty(2 * numPairs, dtype=np.int64)
        rowsTouched = np.empty(2 * numPairs, dtype=np.int64)
        for c in range(nC):
            if not calcInd[r, c, s]:
                continue

            # Symmetric pair codes of this voxel's patch; margins count pairs per row level
            k = 0
            nRows = 0
            for n in range(numPairs):
                q1 = qPad[r + pr + pairShifts[n, 0], c + pc + pairShifts[n, 1], s + ps + pairShifts[n, 2]]
                if q1 <= 0:
                    continue
                q2 = qPad[r + pr + pairShifts[n, 3], c + pc + pairShifts[n, 4], s + ps + pairShifts[n, 5]]
                if q2 <= 0:
                    continue
                codes[k] = (q1 - 1) * nL + (q2 - 1)
                codes[k + 1] = (q2 - 1) * nL + (q1 - 1)
                k += 2
                for lev in (q1 - 1, q2 - 1):
                    if margin[lev] == 0:
                        rowsTouched[nRows] = lev
                        nRows += 1
                    margin[lev] += 1

            nu = 0
            if dense:
                for m in range(k):
                    code = codes[m]
                    if hist[code] == 0:
                        uniqCodes[nu] = code
                        nu += 1
                    hist[code] += 1
                for m in range(nu):
                    uniqCnts[m] = hist[uniqCodes[m]]
                    hist[uniqCodes[m]] = 0
            else:
                buf = codes[:k]
                buf.sort()
                m = 0
                while m < k:
                    code = buf[m]
                    cnt = 1
                    while m + cnt < k and buf[m + cnt] == code:
                        cnt += 1
                    uniqCodes[nu] = code
                    uniqCnts[nu] = cnt
                    nu += 1
                    m += cnt

            _writeFeatures(uniqCodes, uniqCnts, nu, k, nL, margin, rowsTouched, nRows,
                           outIndex, out, r, c, s)
