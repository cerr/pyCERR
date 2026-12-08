"""Fast bilinear and trilinear interpolation (Python ports of CERR's ``finterp2`` and
``finterp3``).
"""
import numpy as np
from scipy.interpolate import interp2d

def finterp3(xInterpV, yInterpV, zInterpV, field3M, xFieldV, yFieldV, zFieldV, OOBV=None):
    """Perform fast trilinear interpolation of a 3D scalar field.

    Interpolates ``field3M`` at the query coordinates ``(xInterpV, yInterpV,
    zInterpV)`` using trilinear interpolation. Points that fall outside the
    field grid are assigned ``OOBV``.

    Args:
        xInterpV (np.ndarray): 1-D array of x (column-direction) query
            coordinates.
        yInterpV (np.ndarray): 1-D array of y (row-direction) query
            coordinates.
        zInterpV (np.ndarray): 1-D array of z (slice-direction) query
            coordinates.
        field3M (np.ndarray): 3D array of scalar field values with shape
            ``[nRows, nCols, nSlices]``.
        xFieldV (np.ndarray): x grid of ``field3M`` as ``[xStart, xDelta, xEnd]``
            (3 elements, the uniformly spaced column coordinates), not the full
            coordinate vector.
        yFieldV (np.ndarray): y grid as ``[yStart, yDelta, yEnd]``. In pyCERR, y
            decreases with row index, so ``yDelta`` is negative.
        zFieldV (np.ndarray): the full 1-D vector of z (slice) coordinates; may
            be non-uniformly spaced.
        OOBV (float, optional): Value assigned to out-of-bounds query
            points. Defaults to ``np.nan``.

    Note:
        pyCERR's callers (e.g. ``Dose.getDoseAt``) build the x/y arguments from
        the grid vectors and nudge the end points outward so samples on the grid
        boundary are not rejected as out-of-bounds::

            xV, yV, zV = planC.dose[0].getDoseXYZVals()
            xFieldV = np.array([xV[0] - 1e-8, xV[1] - xV[0], xV[-1] + 1e-8])
            yFieldV = np.array([yV[0] + 1e-8, yV[1] - yV[0], yV[-1] - 1e-8])
            doseV = finterp3(xQ, yQ, zQ, planC.dose[0].doseArray, xFieldV, yFieldV, zV)

    Returns:
        np.ndarray: 1-D array of interpolated values with the same length as
        ``xInterpV``. Out-of-bounds entries are set to ``OOBV``.
    """
    siz = field3M.shape

    if OOBV is None:
        OOBV = np.nan

    # Passing the full x/y coordinate vectors used to fail silently (every point
    # out of bounds -> OOBV), because element [1] is read as the grid spacing.
    if np.size(xFieldV) != 3 or np.size(yFieldV) != 3:
        raise ValueError(
            "finterp3: xFieldV and yFieldV must be [start, delta, end] (3 elements), "
            "got %d and %d elements. Build them from the grid vectors, e.g. "
            "[xV[0], xV[1] - xV[0], xV[-1]]; zFieldV is the full z vector."
            % (np.size(xFieldV), np.size(yFieldV)))

    xDelta = xFieldV[1]
    yDelta = yFieldV[1]

    # Check for row/column vector
    xInterpV = xInterpV.flatten()
    yInterpV = yInterpV.flatten()
    zInterpV = zInterpV.flatten()
    xFieldV = xFieldV.flatten()
    yFieldV = yFieldV.flatten()
    zFieldV = zFieldV.flatten()

    # Get r,c,s indices.
    cols = (xInterpV - (xFieldV[0] - xDelta)) / xDelta - 1
    rows = (yInterpV - (yFieldV[0] - yDelta)) / yDelta - 1
    if len(zFieldV) > 1:
        zInterpV[zInterpV < min(zFieldV)] = min(zFieldV)  # Assign DUMMY value
        zInterpV[zInterpV > max(zFieldV)] = max(zFieldV)  # Assign DUMMY value
        #binIndex = np.searchsorted(zFieldV, zInterpV)
        binIndex = np.digitize(zInterpV,zFieldV)
        yV = np.arange(0, len(zFieldV))
        dxV = np.diff(zFieldV)
        dxV = np.append(dxV, 1)  # DUMMY 1
        slopeV = 1.0 / dxV
        #slopeV[binIndex == len(zFieldV)-1] = 0
        slcs = yV[binIndex-1] + slopeV[binIndex-1] * (zInterpV - zFieldV[binIndex - 1])
        slcs[np.isnan(slcs)] = np.nan
    else:
        slcs = np.ones_like(cols)  # This effectively negates Z.  All values are in plane.  Bad idea?

    #slcs = slcs - 1

    # Find indices out of bounds.
    colNaN = (cols > (siz[1]-1)) | (cols < 0)
    # colLast = (cols - (siz[1]-1)) ** 2 < 1e-3
    # yInterpColLastV = yInterpV[colLast]
    # zInterpColLastV = zInterpV[colLast]

    rowNaN = (rows > (siz[0]-1)) | (rows < 0)
    # rowLast = (rows - (siz[0]-1)) ** 2 < 1e-3
    # xInterpRowLastV = xInterpV[rowLast]
    # zInterpRowLastV = zInterpV[rowLast]

    slcNaN = np.isnan(slcs) | (slcs < 0) | (slcs > (siz[2]-1))
    # slcLast = (slcs - (siz[2]-1)) ** 2 < 1e-3
    # xInterpLastV = xInterpV[slcLast]
    # yInterpLastV = yInterpV[slcLast]

    # Set those to a proxy 0.
    rows[rowNaN] = 0
    cols[colNaN] = 0
    slcs[slcNaN] = 0

    colFloor = np.floor(cols)
    colCeil = np.ceil(cols)
    colMod = cols - colFloor
    oneMinusColMod = (1 - colMod)

    rowFloor = np.floor(rows)
    rowCeil = np.ceil(rows)
    rowMod = rows - rowFloor
    oneMinusRowMod = (1 - rowMod)

    slcFloor = np.floor(slcs)
    slcCeil = np.ceil(slcs)
    slcMod = slcs - slcFloor
    oneMinusSlcMod = (1 - slcMod)

    rowFloor = np.asarray(rowFloor,dtype=int)
    colFloor = np.asarray(colFloor,dtype=int)
    slcFloor = np.asarray(slcFloor,dtype=int)
    rowCeil = np.asarray(rowCeil,dtype=int)
    colCeil = np.asarray(colCeil,dtype=int)
    slcCeil = np.asarray(slcCeil,dtype=int)

    # Accumulate contribution from each voxel surrounding x,y,z point.
    interpV = field3M[rowFloor,colFloor,slcFloor] * oneMinusRowMod * oneMinusColMod * oneMinusSlcMod
    interpV += field3M[rowCeil,colFloor,slcFloor] * rowMod * oneMinusColMod * oneMinusSlcMod
    interpV += field3M[rowFloor,colCeil,slcFloor] * oneMinusRowMod * colMod * oneMinusSlcMod
    interpV += field3M[rowCeil,colCeil,slcFloor] * rowMod * colMod * oneMinusSlcMod
    interpV += field3M[rowFloor,colFloor,slcCeil] * oneMinusRowMod * oneMinusColMod * slcMod
    interpV += field3M[rowCeil,colFloor,slcCeil] * rowMod * oneMinusColMod * slcMod
    interpV += field3M[rowFloor,colCeil,slcCeil] * oneMinusRowMod * colMod * slcMod
    interpV += field3M[rowCeil,colCeil,slcCeil] * rowMod * colMod * slcMod


    # # Linear indices of lower bound contributing points.
    # INDEXLIST = (rowFloor + (colFloor - 1) * siz[0] + (slcFloor - 1) * siz[0] * siz[1]).astype(int)
    #
    # # Linear offsets when moving in 3D matrix.
    # oneRow = 1
    # oneCol = siz[0]
    # oneSlc = siz[0] * siz[1]
    #
    # # Accumulate contribution from each voxel surrounding x,y,z point.
    # interpV = field3M.flat[INDEXLIST] * oneMinusRowMod * oneMinusColMod * oneMinusSlcMod
    # interpV += field3M.flat[INDEXLIST + oneRow] * rowMod * oneMinusColMod * oneMinusSlcMod
    # interpV += field3M.flat[INDEXLIST + oneCol] * oneMinusRowMod * colMod * oneMinusSlcMod
    # interpV += field3M.flat[INDEXLIST + oneCol + oneRow] * rowMod * colMod * oneMinusSlcMod
    # interpV += field3M.flat[INDEXLIST + oneSlc] * oneMinusRowMod * oneMinusColMod * slcMod
    # interpV += field3M.flat[INDEXLIST + oneSlc + oneRow] * rowMod * oneMinusColMod * slcMod
    # interpV += field3M.flat[INDEXLIST + oneSlc + oneCol] * oneMinusRowMod * colMod * slcMod
    # interpV += field3M.flat[INDEXLIST + oneSlc + oneCol + oneRow] * rowMod * colMod * slcMod

    # Replace proxy 1s with out of bounds vals.
    interpV[rowNaN | colNaN | slcNaN] = OOBV

    # # 2D interpolate last slice
    # if any(slcLast):
    #     interpV[slcLast] = interp2d(xFieldV, yFieldV, field3M[:, :, -1])(xInterpLastV, yInterpLastV)
    #
    # if any(colLast):
    #     if len(zFieldV) > 1:
    #         interpV[colLast] = interp2d(yFieldV, zFieldV, np.squeeze(field3M[:, -1, :].T))(yInterpColLastV, zInterpColLastV)
    #
    # if any(rowLast):
    #     if len(zFieldV) > 1:
    #         interpV[rowLast] = interp2d(xFieldV, zFieldV, np.squeeze(field3M[-1, :, :].T))(xInterpRowLastV, zInterpRowLastV)

    return interpV



def finterp2(x, y, z, xi, yi, uniformFlag=0, outOfRangeVal=np.nan):
    """Bilinear interpolation of a 2D field (Python port of CERR's finterp2).

    Args:
        x (np.ndarray): Column coordinates of ``z`` (length nCols).
        y (np.ndarray): Row coordinates of ``z`` (length nRows).
        z (np.ndarray): (nRows x nCols) field.
        xi (np.ndarray): Query column coordinates.
        yi (np.ndarray): Query row coordinates.
        uniformFlag (int): 1: ``xi`` and ``yi`` define a grid; positions are found with
            ``np.interp`` (``x``, ``y`` increasing) and the result is (len(yi) x len(xi)).
            0 (default): ``x`` and ``y`` must be evenly spaced; ``(xi[k], yi[k])`` are
            point pairs and the result has one value per pair.
        outOfRangeVal (float): Value for queries outside ``z`` when ``uniformFlag`` is 1
            (default NaN). With ``uniformFlag`` 0, out-of-range queries are always NaN.

    Returns:
        np.ndarray: Interpolated values.
    """

    if uniformFlag == 1:
        cols = np.interp(xi, x, np.arange(1, len(x) + 1))
        rows = np.interp(yi, y, np.arange(1, len(y) + 1))

        colFloor = np.floor(cols)
        colMod = cols - colFloor
        colValues = z[:, colFloor.astype(int) - 1] * (1 - colMod) + z[:, colFloor.astype(int)] * colMod

        rowFloor = np.floor(rows)
        rowMod = rows - rowFloor
        rowModMinusOne = 1 - rowMod

        part1 = colValues[rowFloor.astype(int) - 1, :] * rowModMinusOne
        part2 = colValues[rowFloor.astype(int), :] * rowMod

        zi = np.full((len(yi), len(xi)), outOfRangeVal)
        zi[~np.isnan(rowFloor) & ~np.isnan(colFloor)] = part1 + part2
    else:
        siz = z.shape

        xDelta = x[1] - x[0]
        yDelta = y[1] - y[0]

        cols = (xi - (x[0] - xDelta)) / xDelta
        rows = (yi - (y[0] - yDelta)) / yDelta
        colNaN = np.logical_or(cols >= siz[1], cols < 0)
        rowNaN = np.logical_or(rows >= siz[0], rows < 0)

        rows[rowNaN] = 0
        cols[colNaN] = 0

        colFloor = np.floor(cols).astype(int)
        colMod = cols - colFloor
        oneMinusColMod = 1 - colMod

        rowFloor = np.floor(rows).astype(int)
        rowMod = rows - rowFloor
        oneMinusRowMod = 1 - rowMod

        INDEXLIST = rowFloor + colFloor * siz[0]
        v1 = z.flat[INDEXLIST] * oneMinusRowMod * oneMinusColMod
        v2 = z.flat[INDEXLIST + 1] * rowMod * oneMinusColMod
        v3 = z.flat[INDEXLIST + siz[0]] * oneMinusRowMod * colMod
        v4 = z.flat[INDEXLIST + siz[0] + 1] * rowMod * colMod

        zi = v1 + v2 + v3 + v4
        zi[rowNaN | colNaN] = np.nan

    return zi
