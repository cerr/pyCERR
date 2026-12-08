"""

This module contains routines for processing image and segmentation mask for radiomics calculation.

"""

import numpy as np
import cerr.contour.rasterseg as rs
from cerr.utils.mask import computeBoundingBox
import SimpleITK as sitk
import warnings
from scipy import stats
from sklearn.feature_extraction.image import extract_patches_2d


# from scipy.interpolate import interpn
# from scipy.ndimage import zoom
# from scipy.ndimage import label
# from scipy.ndimage import generate_binary_structure
# from scipy.interpolate import RegularGridInterpolator

def imquantize(x, num_level=None, xmin=None, xmax=None, binwidth=None):
    """

    Function to quantize an image based on the number of bins (num_level) or the bin width (binwidth).
    The min and max are computed from the input image image when they are not provided.

    Args:
        x (np.ndarray): Input image matrix.
        num_level (int): [optional, default: Use fixed binwidth] Number of quantization levels.
        xmin (int): [optional, default: Use min intensity in x] Minimum value for quantization.
        xmax (int): [optional, default: Use max intensity in x] Maximum value for quantization.
        binwidth (float): [optional, default: Use fixed num_level] Bin width for quantization.

    Returns:
        np.ndarray(dtype=int): Quantized image.
    """

    if xmin is not None:
        x[x < xmin] = xmin
    else:
        xmin = np.nanmin(x)

    if xmax is not None:
        x[x > xmax] = xmax
    else:
        xmax = np.nanmax(x)

    if num_level is not None:
        q = np.floor(num_level*(x-xmin)/(xmax-xmin)) + 1
        q[x==xmax] = num_level
        q[np.isnan(q)] = 0
        q = q.astype(int)
    elif binwidth is not None:
        q = (x - xmin) / binwidth
        q[np.isnan(q)] = -1
        q = q.astype(int) + 1
    else:
        # No quantization
        print('Returning input image. Specify the number of bins or the bin_width to quantize.')
        q = x

    return q


def calcRobustZscore(imgM):
    """Compute element-wise robust z-scores using median and median absolute deviation (MAD).

    The robust z-score is defined as ``0.6745 * (x - median) / MAD``, where the
    constant ``0.6745`` makes the estimator consistent with the standard deviation
    for normally distributed data.

    Args:
        imgM (numpy.ndarray): Input image array of any shape.

    Returns:
        numpy.ndarray: Array of the same shape as *imgM* containing the robust
            z-score for each element.
    """
    medianVal = np.median(imgM, axis=None)
    madVal = stats.median_abs_deviation(imgM, axis=None)
    robustZscoreM = 0.6745 * (imgM.copy() - medianVal) / madVal
    return robustZscoreM

def extract_patches_3d_slice_wise(data_3d, patch_size):
    """Extract 2-D patches from each axial slice of a 3-D volume.

    For every slice along the third axis of *data_3d*, ``sklearn``'s
    :func:`sklearn.feature_extraction.image.extract_patches_2d` is called with
    *patch_size* and the resulting patches are stacked into a 4-D array.

    Args:
        data_3d (numpy.ndarray): 3-D input array of shape ``(rows, cols, slices)``.
        patch_size (tuple): 2-element tuple ``(patch_rows, patch_cols)`` specifying
            the spatial size of each extracted patch.

    Returns:
        numpy.ndarray: 4-D array of shape
            ``(n_patches_per_slice, patch_rows, patch_cols, slices)`` containing
            all extracted patches.

    Example::

        data_3d = np.random.rand(30, 30, 30)
        patch_size = (5, 5)
        patches_3d = extract_patches_3d_slice_wise(data_3d, patch_size)
    """
    # # Example usage:
    # data_3d = np.random.rand(30, 30, 30)
    # patch_size = (5, 5)
    # patches_3d = extract_patches_3d_slice_wise(data_3d, patch_size)
    patchesArray = []
    for i in range(data_3d.shape[2]):
        slice_2d = data_3d[:, :, i]
        patches_2d = extract_patches_2d(slice_2d, patch_size)
        if isinstance(patchesArray, np.ndarray):
            patchesArray = np.concatenate([patchesArray,patches_2d[:,:,:,None]],axis=3)
        else:
            patchesArray = np.array(patches_2d)
            patchesArray = patchesArray[:,:,:,None]
    return patchesArray


def getResampledGrid(resampResolutionV, xValsV, yValsV, zValsV, gridAlignMethod='center', *args):
    """Create an x, y, z grid by resampling the input grid at the required resolution.

    Args:
        resampResolutionV (np.ndarray): Voxel size of the new grid, ``[dx, dy, dz]`` in cm.
            A ``dz`` of 0 or NaN keeps the original slices.
        xValsV (np.array): x-coordinates of the image grid.
        yValsV (np.array): y-coordinates of the image grid.
        zValsV (np.array): z-coordinates of the image grid.
        gridAlignMethod (str): [optional, default='center'] Alignment of the new grid with
            the input; currently only ``'center'`` is supported.
        *args: Optional ``[dx, dy, dz]`` shift of the new grid (cm).

    Returns:
        tuple: ``(xResampleV, yResampleV, zResampleV)``, the resampled grid coordinates.
    """

    if not gridAlignMethod:
        gridAlignMethod = 'center'

    if args:
        # currently, perturbation of grid is not supported
        perturbV = args[0]
        perturbX, perturbY, perturbZ = perturbV[0], perturbV[1], perturbV[2]
    else:
        perturbX, perturbY, perturbZ = 0, 0, 0

    #Ensure ascending vals for interpolation
    flipY = 0
    if yValsV[0] > yValsV[1]:
       flipY = 1
       yValsV = np.flip(yValsV)

    # Input origin and resolution
    originV = [xValsV[0], yValsV[0], zValsV[-1]]
    dx = abs(np.median(np.diff(xValsV)))
    dy = abs(np.median(np.diff(yValsV)))
    dz = abs(np.median(np.diff(zValsV)))
    origResolutionV = [dx, dy, dz]

    # Correction to match DICOM convention
    origResolutionV[2] = -origResolutionV[2]
    resampResolutionV = resampResolutionV.copy()
    resampResolutionV[2] = -resampResolutionV[2]

    origSizeV = [len(xValsV), len(yValsV), len(zValsV)]
    if len(resampResolutionV) == 3 and resampResolutionV[2]!=0 and not np.isnan(resampResolutionV[2]):
        resamp3dFlag = True
        resampSizeV = np.ceil(np.array(origSizeV) * np.array(origResolutionV) / np.array(resampResolutionV)).astype(int)
    else:
        resamp3dFlag = False
        resampSizeV = np.zeros(3)
        resampSizeV[:2] = np.ceil(np.array(origSizeV[:2]) * np.array(origResolutionV[:2]) / np.array(resampResolutionV[:2])).astype(int)

    if gridAlignMethod == 'center':
        resampOriginV = originV + (np.array(origResolutionV) * (np.array(origSizeV) - 1) \
                                   - np.array(resampResolutionV) * (np.array(resampSizeV) - 1)) / 2

        xResampleV = resampOriginV[0] + np.arange(0,resampSizeV[0],1)*resampResolutionV[0]

        yResampleV = resampOriginV[1] + np.arange(0,resampSizeV[1],1)*resampResolutionV[1]

        if resamp3dFlag:
            zResampleV = resampOriginV[2] + np.arange(0,resampSizeV[2],1)*resampResolutionV[2]
            zResampleV = np.flip(zResampleV)
        else:
            zResampleV = zValsV
    else:
        raise ValueError(f'Unsupported grid alignment method {gridAlignMethod}')

    if flipY:
        yResampleV = np.flip(yResampleV)

    return xResampleV, yResampleV, zResampleV


def imgResample3D(img3M, xValsV, yValsV, zValsV, xResampleV, yResampleV, zResampleV,
                  method, extrapVal=None, inPlane=False):
    """

    Args:
        img3M (np.ndarray): 3D scan array e.g. planC.scan[scanNum].getScanArray()
        xValsV (np.array): x-coordinates i.e. along columns of img3M. Must be monotonically increasing order as per CERR coordinate system.
        yValsV (np.array): y-coordinates i.e. along rows of img3M. Must be monotonically decreasing order as per CERR coordinate system.
        zValsV (np.array): z-coordinates i.e. along slices of img3M. Must be monotonically increasing order as per CERR coordinate system.
        xResampleV (np.array): new x-coordinates i.e. along columns of resampled image
        yResampleV (np.array): new y-coordinates i.e. along rows of resampled image
        zResampleV (np.array): new z-coordinates i.e. along slices of resampled image
        method (string): Resampling methods supported by SimpleITK, viz.
                'sitkNearestNeighbor', 'sitkLinear',
                'sitkBSpline', 'sitkGaussian', 'sitkLabelGaussian','sitkHammingWindowedSinc','sitkCosineWindowedSinc',
                'sitkWelchWindowedSinc','sitkLanczosWindowedSinc', 'sitkBlackmanWindowedSinc'
        extrapVal (float): Value of extrapolated pixels. When not specified, the value of an extrapolated pixel
                   is assigned from the nearest neighbor.
        inPlane (bool): [optional, default=False] Specify whether to restrict the interpolation to in-plane. (e.g. bi-linear).
                        The default is 3D interpolation.

    Returns:
        (np.ndarray) 3D array resampled at xResampleV, yResampleV, zResampleV
    """

    sitkMethods = {'sitkNearestNeighbor', 'sitkLinear', 'sitkBSpline', 'sitkGaussian', 'sitkLabelGaussian',
                    'sitkHammingWindowedSinc', 'sitkCosineWindowedSinc', 'sitkWelchWindowedSinc',
                    'sitkLanczosWindowedSinc', 'sitkBlackmanWindowedSinc'}
    scipyMethods = {'linear','cubic','nearest','slinear'}

    inputImgSizeV = img3M.shape

    if method in sitkMethods:
        # SimpleITK based interpolation

        # Ensure yVals match CERR co-ordinate system (monotonically decreasing)
        if yValsV[0] < yValsV[1]:
            yValsV = np.flip(yValsV)
        if yResampleV[0] < yResampleV[1]:
            yResampleV = np.flip(yResampleV)

        if not inPlane:

            # Flip along slices as CERR z slices increase from head to toe (opposite to DICOM)
            sitk_img = sitk.GetImageFromArray(np.flip(np.transpose(img3M, (2, 0, 1)), axis=0))  # z,y,x order

            # Set origin, direction, and spacing
            sitk_img.SetDirection((1, 0, 0, 0, 1, 0, 0, 0, 1))
            originV = xValsV[0], -yValsV[0], -zValsV[-1]
            spacing_v = xValsV[1]-xValsV[0],  yValsV[0]-yValsV[1], zValsV[1]-zValsV[0]
            sitk_img.SetOrigin(originV)
            sitk_img.SetSpacing(spacing_v)

            # Resample image
            resample_img_spacing_v = xResampleV[1]-xResampleV[0], \
                                     yResampleV[0]-yResampleV[1], \
                                     zResampleV[1]-zResampleV[0]
            resampledImgSizeV = len(xResampleV),len(yResampleV),len(zResampleV)
            resample_orig_v = xResampleV[0], -yResampleV[0], -zResampleV[-1]

            resample = sitk.ResampleImageFilter()
            resample.SetOutputSpacing(resample_img_spacing_v)
            resample.SetOutputDirection((1,0,0,0,1,0,0,0,1))
            resample.SetSize(resampledImgSizeV)
            resample.SetOutputDirection(sitk_img.GetDirection())
            resample.SetOutputOrigin(resample_orig_v)
            resample.SetTransform(sitk.Transform())
            resample.SetInterpolator(getattr(sitk,method))
            if extrapVal is None:
                resample.SetDefaultPixelValue(sitk_img.GetPixelIDValue())
                resample.SetUseNearestNeighborExtrapolator(True)
            elif isinstance(extrapVal,(int,float)):
                resample.SetDefaultPixelValue(extrapVal)

            # Convert to array
            sitk_resamp_img = resample.Execute(sitk_img)
            img_from_sitk_3m = sitk.GetArrayFromImage(sitk_resamp_img)
            img_from_sitk_3m = np.transpose(img_from_sitk_3m, (1, 2, 0))

            # flip slices in CERR z-slice order which increases from head to toe
            resampledImg3M = np.flip(img_from_sitk_3m, axis=2)
        else:
            resampledImgSizeV = len(yResampleV),len(xResampleV),len(zResampleV)
            resampledImg3M = np.zeros(resampledImgSizeV)
            for slc in range(inputImgSizeV[2]):
                sitk_img = sitk.GetImageFromArray(img3M[:,:,slc], (2, 0, 1))  # y,x order

                # Set origin, direction, and spacing
                sitk_img.SetDirection((1, 0, 0, 1))
                originV = xValsV[0], -yValsV[0]
                spacing_v = xValsV[1]-xValsV[0],  yValsV[0]-yValsV[1]
                sitk_img.SetOrigin(originV)
                sitk_img.SetSpacing(spacing_v)

                resample_img_spacing_v = xResampleV[1]-xResampleV[0], \
                                         yResampleV[0]-yResampleV[1]
                resampledImgSizeV = len(xResampleV),len(yResampleV)
                resample_orig_v = xResampleV[0], -yResampleV[0]
                resample = sitk.ResampleImageFilter()
                resample.SetOutputSpacing(resample_img_spacing_v)
                resample.SetOutputDirection((1,0,0,1))
                resample.SetSize(resampledImgSizeV)
                resample.SetOutputDirection(sitk_img.GetDirection())
                resample.SetOutputOrigin(resample_orig_v)
                resample.SetTransform(sitk.Transform())
                resample.SetInterpolator(getattr(sitk,method))
                if extrapVal is None:
                    resample.SetDefaultPixelValue(sitk_img.GetPixelIDValue())
                    resample.SetUseNearestNeighborExtrapolator(True)
                elif isinstance(extrapVal,(int,float)):
                    resample.SetDefaultPixelValue(extrapVal)

                # Convert to array
                sitk_resamp_img = resample.Execute(sitk_img)
                resampledImg3M[:,:,slc] = sitk.GetArrayFromImage(sitk_resamp_img)
    else:
        raise ValueError("imgResample3D: Invalid resampling method '" + method + "'." )

    return resampledImg3M

    # else:
    #     if method in scipyMethods:    #
    #         resampledImgSizeV = len(yResampleV),len(xResampleV),len(zResampleV)
    #         resampledImg3M = np.zeros(resampledImgSizeV)
    #         for slc in range(inputImgSizeV[2]):
    #             interpolator = RegularGridInterpolator((yValsV,xValsV),img3M[:,:,slc],method=method,\
    #                                                       bounds_error=False, fill_value=None)
    #             resamplingPtsM = np.meshgrid(yResampleV, xResampleV, indexing='ij')
    #             resampledImg3M[:,:,slc] = interpolator((resamplingPtsM[0], resamplingPtsM[1]))
    #     else:
    #         raise ValueError("imgResample3D: Invalid resampling method '" + method + "'." )


    # if method in {'linear', 'cubic', 'nearest', 'quintic', 'slinear', 'pchip'}:
    #     numRowsResamp = len(yResampleV)
    #     numColsResamp = len(xResampleV)
    #     numSlcsResamp = len(zResampleV)
    #     resamplingPtsM = np.meshgrid(yResampleV,xResampleV,zResampleV, indexing='ij')
    #     resamplingPtsM = np.array((resamplingPtsM[0].flatten(),\
    #                                resamplingPtsM[1].flatten(),\
    #                                resamplingPtsM[2].flatten()),dtype=float).T
    #     bounds_error = False
    #     resampimg3M = interpn((yValsV, xValsV, zValsV), img3M, resamplingPtsM, method, bounds_error, extrapVal)
    #     resampimg3M = np.reshape(resampimg3M,[numRowsResamp,numColsResamp,numSlcsResamp])

def padScan(scan3M, mask3M, method, marginV, cropFlag=True):
    """

    Function to pad the input image using specified method and padding size.

    Args:
        scan3M (np.ndarray) : 3D scan.
        mask3M (np.ndarray): 3D mask.
        method (string): Padding method:

            * ``'expand'``: the image is cropped around the mask and expanded by the margin.
            * ``'padzeros'``: padded with zeros.
            * ``'periodic'``: padded with periodic expansion.
            * ``'nearest'``: padded with the values of the nearest neighbours.
            * ``'mirror'``: padded by mirroring the boundary region.

        marginV (np.array, 1D): Amount of padding to be applied [nRows, nCols, nSlices] in voxels.
        cropFlag (bool): [optional, default:True] Crop around the mask bounding box when True.

    Returns:
        tuple: ``(outScan3M, outMask3M, outLimitsV)``:

        * ``outScan3M`` (np.ndarray): padded (and, if ``cropFlag``, cropped) scan.
        * ``outMask3M`` (np.ndarray(dtype=bool)): mask on the same grid as ``outScan3M``.
        * ``outLimitsV`` (list): ``[minRow, maxRow, minCol, maxCol, minSlc, maxSlc]`` in
          input-voxel indices of the region ``outScan3M`` covers, including the margin (indices
          can fall outside the input for the padding methods).

    """

    if method.lower() == 'none':
        marginV = [0, 0, 0]

    if len(marginV) == 2:
        marginV = np.append(marginV,[0])

    marginV = np.asarray(marginV, dtype = int)

    mask3M = mask3M.copy()

    if cropFlag:
        minr, maxr, minc, maxc, mins, maxs, __ = computeBoundingBox(mask3M)
        croppedScan3M = scan3M[minr:maxr+1, minc:maxc+1, mins:maxs+1]
        croppedMask3M = mask3M[minr:maxr+1, minc:maxc+1, mins:maxs+1]
        minr = minr - marginV[0]
        maxr = maxr + marginV[0]
        minc = minc - marginV[1]
        maxc = maxc + marginV[1]
        mins = mins - marginV[2]
        maxs = maxs + marginV[2]
    else:
        inputSizeV = scan3M.shape
        minr, minc, mins = 0, 0, 0
        maxr = inputSizeV[0]
        maxc = inputSizeV[1]
        maxs = inputSizeV[2]
        minr = minr - marginV[0]
        maxr = maxr + marginV[0]
        minc = minc - marginV[1]
        maxc = maxc + marginV[1]
        mins = mins - marginV[2]
        maxs = maxs + marginV[2]
        croppedScan3M = scan3M
        croppedMask3M = mask3M

    outLimitsV = [minr, maxr, minc, maxc, mins, maxs]

    if method.lower() == 'expand':
        if not cropFlag:
            raise ValueError("Set crop_flag=True to use method 'expand'")
        minr = max(minr, 0)
        maxr = min(maxr, mask3M.shape[0] - 1)
        minc = max(minc, 0)
        maxc = min(maxc, mask3M.shape[1] - 1)
        mins = max(mins, 0)
        maxs = min(maxs, mask3M.shape[2] - 1)
        outLimitsV = [minr, maxr, minc, maxc, mins, maxs]
        outScan3M = scan3M[minr:maxr+1, minc:maxc+1, mins:maxs+1]
        outMask3M = mask3M[minr:maxr+1, minc:maxc+1, mins:maxs+1]
    elif method.lower() == 'padzeros':
        outScan3M = np.pad(croppedScan3M, ((marginV[0],marginV[0]),(marginV[1],marginV[1]),
                                               (marginV[2],marginV[2])), mode='constant')
        outMask3M = np.pad(croppedMask3M, ((marginV[0],marginV[0]),(marginV[1],marginV[1]),
                                               (marginV[2],marginV[2])), mode='constant')
    elif method.lower() in ['periodic', 'nearest', 'mirror']:
        mode = {'periodic': 'wrap', 'nearest': 'edge', 'mirror': 'symmetric'}[method.lower()]
        outScan3M = np.pad(croppedScan3M, ((marginV[0],marginV[0]),(marginV[1],marginV[1]),
                                               (marginV[2],marginV[2])), mode=mode)
        outMask3M = np.pad(croppedMask3M, ((marginV[0],marginV[0]),(marginV[1],marginV[1]),
                                               (marginV[2],marginV[2])), mode='constant')
    elif method.lower() == 'none':
        outScan3M = croppedScan3M
        outMask3M = croppedMask3M
    else:
        raise ValueError(f"Invalid method '{method}'. Supported methods include 'expand',"
                          f" 'padzeros', 'periodic', 'nearest', 'mirror', and 'none'.")

    return outScan3M, outMask3M, outLimitsV


def unpadScan(padScan3M, marginV):
    """
    This function return the image array after stripping off specified padding margin

    Args:
        padScan3M (np.ndarray): image to be unpadded
        marginV (list): padding margin for row, col, slc

    Returns:
        np.ndarray: unpadded image

    """

    if len(marginV) == 2:
        marginV = np.append(marginV,[0])

    padScanSizeV = np.shape(padScan3M)

    scan3M = padScan3M[marginV[0] : padScanSizeV[0]-marginV[0],
                          marginV[1] : padScanSizeV[1]-marginV[1],
                          marginV[2] : padScanSizeV[2]-marginV[2]]
    return scan3M


def getPerIndices(length, lf):
    """Compute 0-based periodic (wrap-around) index array for wavelet extension.

    Constructs the index sequence
    ``[length-lf, ..., length-1, 0, ..., length-1, 0, ..., lf-1]``
    (1-based math mapped to 0-based) used to periodically extend an array of
    *length* elements by *lf* elements on each side.

    Args:
        length (int): Length of the original array to be extended.
        lf (int): Number of extension elements (half the filter length).

    Returns:
        numpy.ndarray: 1-D integer array of 0-based indices into the original array,
            of length ``length + 2 * lf`` (approximately).

    Note:
        Replicate periodic indices: ``[length-lf+1 : length, 1:length, 1:lf]``
    """

    I = np.concatenate((np.arange(length - lf + 1, length + 1),
                               np.arange(1, length + 1),
                               np.arange(1, lf+1)))

    if length < lf:
        I = np.mod(I, length)
        I[I == 0] = length

    return I - 1

def wextend(x, padV):
    """Periodically extend a 1-D or 2-D array for wavelet decomposition.

    Ensures an even number of elements along each axis (repeating the last
    element if needed) and then applies periodic (wrap-around) extension using
    :func:`getPerIndices`.

    Args:
        x (numpy.ndarray): Input 1-D or 2-D array to extend.
        padV (array-like): Sequence of padding amounts.  For a 1-D array, only
            ``padV[0]`` (row padding) is used.  For a 2-D array, ``padV[0]``
            applies to rows and ``padV[1]`` applies to columns.

    Returns:
        numpy.ndarray: Periodically extended copy of *x* with the same number
            of dimensions.
    """
    y = x.copy()

    if y.ndim == 1:
        sx = len(y)
        if sx % 2 == 1:
             y[sx] = y[sx-1]
             sx = sx+1
        indices = getPerIndices(sx, padV[0])
        y = y[indices]

    elif y.ndim == 2:
        rx, cx = y.shape
        # Extend columns
        if cx % 2 == 1:  # Ensure even number of columns
            y = np.hstack((y, y[:, [-1]]))  # Repeat last column
            cx += 1
        colIndices = getPerIndices(cx, padV[1])
        y = y[:, colIndices]

        # Extend rows
        if rx % 2 == 1:  # Ensure even number of rows
            y = np.vstack((y, y[[-1], :]))  # Repeat last row
            rx += 1
        rowIndices = getPerIndices(rx, padV[0])
        y = y[rowIndices, :]

    return y


def dyadUp(filter1d, evenOdd=1):
    """Upsample a 1-D filter by interleaving zeros (dyadic upsampling).

    Inserts a zero between every pair of consecutive filter coefficients,
    doubling the length of the array.  This is the standard upsampling step
    in the synthesis bank of a wavelet filter.

    Args:
        filter1d (array-like): 1-D filter coefficient array to upsample.
        evenOdd (int): Controls the zero-insertion pattern.

            - Odd value (default ``1``): zeros at *odd* indices
              (i.e. original values occupy even-indexed positions ``0, 2, 4, …``).
            - Even value: zeros at *even* indices
              (i.e. original values occupy odd-indexed positions ``1, 3, 5, …``).

    Returns:
        numpy.ndarray: 1-D array of length ``2 * len(filter1d)`` with zeros
            interleaved according to *evenOdd*.
    """
    filter1d = np.asarray(filter1d).flatten()
    up = np.zeros((2 * len(filter1d),), dtype=filter1d.dtype)
    if evenOdd % 2 == 0:
        up[1::2] = filter1d  # zeros at even indices
    else:
        up[::2] = filter1d  # zeros at odd indices
    return up


def preProcessForRadiomics(scanNum, structNum, paramS, planC):
    """
    This function applies pre-processing to scanNum as per settings specified in paramS dictionary.

    Args:
        scanNum (int):
        structNum (int):
        paramS (dict):
        planC (plan_container.planC):

    Returns:
        np.ndarray(dtype=float): unpadded image
        np.ndarray(dtype=int): maskBoundingBox3M
        np.ndarray(dtype=int):
        tuple: (x,y,z) grid corresponding to the processed image
        paramS (dictionary): Parameters for pre-processing.
        diagS (dictionary): Diagnostic features from the region of interest
    """

    diagS = {}
    scanArray3M = np.double(planC.scan[scanNum].getScanArray())

    if isinstance(structNum, (int, float)):
        # Get structure mask
        mask3M = rs.getStrMask(structNum,planC)
    else:
        #Input is structure mask
        mask3M = structNum
    xValsV, yValsV, zValsV = planC.scan[scanNum].getScanXYZVals()

    if np.sum(mask3M) == 0:
        warnings.warn('Empty mask. Cannot calculate radiomics features.')
        return [],[],[],{},{},{}

    # Get pixelSpacing of the new grid
    if 'resample' in paramS["settings"] and len(paramS["settings"]['resample']) > 0:
        pixelSpacingX, pixelSpacingY, pixelSpacingZ = \
            paramS["settings"]['resample']['resolutionXCm'], \
            paramS["settings"]['resample']['resolutionYCm'], \
            paramS["settings"]['resample']['resolutionZCm']
        if pixelSpacingX == 0:
            pixelSpacingX = np.absolute(np.median(np.diff(xValsV)))
        if pixelSpacingY == 0:
            pixelSpacingY = np.absolute(np.median(np.diff(yValsV)))
        # In-plane resampling leaves the slices as they are, so the output
        # grid keeps the scan's slice spacing whatever resolutionZCm says.
        inPlaneResamp = str(paramS["settings"]['resample'].get('inPlane', 'no')).lower() == "yes"
        if pixelSpacingZ == 0 or inPlaneResamp:
            pixelSpacingZ = np.absolute(np.median(np.diff(zValsV)))
        roiInterpMethod = 'sitkLinear' # always linear interp for mask
        scanInterpMethod = paramS["settings"]['resample']['interpMethod'] #'sitkLinear' #whichFeatS.resample.interpMethod
        if scanInterpMethod == "linear":
            scanInterpMethod = 'sitkLinear'
        if scanInterpMethod == "bspline":
            scanInterpMethod = 'sitkBSpline'
        if scanInterpMethod == "sinc":
            scanInterpMethod = 'sitkLanczosWindowedSinc'
        grid_resample_method = 'center'
        maskInterpTol = 1e-8 # err on the side of including a voxel within this value from 0.5.
    else:
        pixelSpacingX = np.absolute(np.median(np.diff(xValsV)))
        pixelSpacingY = np.absolute(np.median(np.diff(yValsV)))
        pixelSpacingZ = np.absolute(np.median(np.diff(zValsV)))

    outputResV = np.array([pixelSpacingX, pixelSpacingY, pixelSpacingZ])

    #Get padding settings
    padMethod = 'none'     #Default:Pad by 5 voxels (from original image) before resampling
    padSizeV = []
    cropForResamplingFlag = False
    if 'cropToMask' in paramS["settings"]:
        cropForResamplingFlag = True
        padMethod = paramS["settings"]['cropToMask']['method']
        padSizeV = paramS["settings"]['cropToMask']['size']

    #Crop to ROI and pad
    (padScanBoundsForResamp3M,padMaskBoundsForResamp3M,outLimitsV) = \
            padScan(scanArray3M, mask3M, padMethod, padSizeV, cropForResamplingFlag)
    xValsV = xValsV[outLimitsV[2]:outLimitsV[3]+1]
    yValsV = yValsV[outLimitsV[0]:outLimitsV[1]+1]
    zValsV = zValsV[outLimitsV[4]:outLimitsV[5]+1]

    # Interpolate image as defined in settings file
    if 'resample' in paramS["settings"] and len(paramS["settings"]['resample']) > 0:

        #Get resampling grid
        [xResampleV,yResampleV,zResampleV] = getResampledGrid(outputResV,\
                                                 xValsV, yValsV, zValsV, grid_resample_method)
        #Resample scan
        extrapScanVal = None
        inPlaneFlag = False
        if 'inPlane' in paramS["settings"]['resample'] and paramS["settings"]['resample']['inPlane'].lower() == "yes":
            inPlaneFlag = True
        resampScanBounds3M = imgResample3D(padScanBoundsForResamp3M, xValsV, yValsV, zValsV,\
                                xResampleV, yResampleV, zResampleV, scanInterpMethod,
                                extrapScanVal, inPlaneFlag)
        # Round image intensities
        if 'intensityRounding' in paramS["settings"]['resample'] and \
                paramS["settings"]['resample']['intensityRounding'].lower() =='on':
            resampScanBounds3M = np.round(resampScanBounds3M)

        #Resample mask
        extrapVal = 0
        resampMaskBounds3M = imgResample3D(padMaskBoundsForResamp3M.astype(float),xValsV,yValsV,zValsV,\
            xResampleV,yResampleV,zResampleV,roiInterpMethod,extrapVal,inPlaneFlag) >= (0.5 - maskInterpTol)
        #maskBoundingBox3M = maskBoundingBox3M.astype(bool)

    else:
        xResampleV = xValsV
        yResampleV = yValsV
        zResampleV = zValsV
        resampScanBounds3M = padScanBoundsForResamp3M
        resampMaskBounds3M = padMaskBoundsForResamp3M


    # Pad scan as required for convolutional filtering
    # Padding for filters; a missing block or "method": "none" means no padding
    padSettingS = paramS['settings'].get('padding', {})
    filtPadMethod = str(padSettingS.get('method', 'none'))
    if filtPadMethod.lower() != 'none':
        filtPadSizeV = list(padSettingS['size'])
        if len(filtPadSizeV) == 2:          # [rows, cols]: no padding across slices
            filtPadSizeV = filtPadSizeV + [0]
        cropFlag = str(padSettingS.get('cropToMask', 'no')).lower() == 'yes'

        #cropFlag = False
        [volToEval,maskBoundingBox3M,outLimitsV] = padScan(resampScanBounds3M,\
        resampMaskBounds3M,filtPadMethod,filtPadSizeV,cropFlag)

        # Extend resampling grid if padding original image (cropFlag: False)
        if outLimitsV[0]<0:
            numPad = -outLimitsV[0]
            padCountV = np.arange(numPad,0,-1)
            yExtendV = yResampleV[0]+padCountV*outputResV[1]
            yResampleV = np.concatenate((yExtendV,yResampleV))
            outLimitsV[0] = outLimitsV[0] + numPad
            outLimitsV[1] = outLimitsV[1] + numPad

        if outLimitsV[2]<0:
            numPad = -outLimitsV[2]
            padCountV = np.arange(numPad,0,-1)
            xExtendV = xResampleV[0]-padCountV*outputResV[0]
            xResampleV = np.concatenate((xExtendV,xResampleV))
            outLimitsV[2] = outLimitsV[2] + numPad
            outLimitsV[3] = outLimitsV[3] + numPad

        if outLimitsV[4]<0:
            numPad = -outLimitsV[4]
            padCountV = np.arange(numPad,0,-1)
            zExtendV = zResampleV[0]-padCountV*outputResV[2]
            zResampleV = np.concatenate((zExtendV,zResampleV))
            outLimitsV[4] = outLimitsV[4] + numPad
            outLimitsV[5] = outLimitsV[5] + numPad

        if outLimitsV[1]>len(yResampleV)-1:
            numPad = outLimitsV[1] - len(yResampleV) + 1
            padCountV = np.arange(1,numPad+1,1)
            yExtendV = yResampleV[-1] - padCountV*outputResV[1]
            yResampleV = np.concatenate((yResampleV,yExtendV))

        if outLimitsV[3]>len(xResampleV)-1:
            numPad = outLimitsV[3] - len(xResampleV) + 1
            padCountV = np.arange(1,numPad+1,1)
            xExtendV = xResampleV[-1] + padCountV*outputResV[0]
            xResampleV = np.concatenate((xResampleV,xExtendV))

        if outLimitsV[5]>len(zResampleV):
            numPad = outLimitsV[5] - len(zResampleV) + 1
            padCountV = np.arange(1,numPad+1,1)
            zExtendV = zResampleV[-1] + padCountV*outputResV[2]
            zResampleV = np.concatenate((zResampleV,zExtendV))

        xResampleV = xResampleV[outLimitsV[2]:outLimitsV[3]+1]
        yResampleV = yResampleV[outLimitsV[0]:outLimitsV[1]+1]
        zResampleV = zResampleV[outLimitsV[4]:outLimitsV[5]+1]

    else:
        volToEval = resampScanBounds3M
        maskBoundingBox3M = resampMaskBounds3M

    # mask to compute shape features without resegmentation
    morphmask3M = maskBoundingBox3M.copy()

    # Ignore voxels below and above cutoffs, if defined ----
    minSegThreshold = []
    maxSegThreshold = []
    if 'texture' in paramS['settings']:
        if 'minSegThreshold' in paramS['settings']['texture']:
            minSegThreshold = paramS['settings']['texture']['minSegThreshold']
        if 'maxSegThreshold' in paramS['settings']['texture']:
            maxSegThreshold = paramS['settings']['texture']['maxSegThreshold']
        if isinstance(minSegThreshold,int) or isinstance(minSegThreshold,float):
            maskBoundingBox3M[volToEval < minSegThreshold] = 0
        if isinstance(maxSegThreshold,int) or isinstance(maxSegThreshold,float):
            maskBoundingBox3M[volToEval > maxSegThreshold] = 0

    # Record diagnostic stats
    scanV = volToEval[maskBoundingBox3M]
    diagS['numVoxelsOrig'] = mask3M.sum()
    diagS['numVoxelsInterpReseg'] = maskBoundingBox3M.sum()
    diagS['meanIntensityInterpReseg'] = np.nanmean(scanV)
    diagS['maxIntensityInterpReseg'] = np.nanmax(scanV)
    diagS['minIntensityInterpReseg'] = np.nanmin(scanV)

    # Return output image grid
    gridS = {'xValsV': xResampleV,
             'yValsV': yResampleV,
             'zValsV': zResampleV,
             'PixelSpacingV': outputResV}

    return volToEval, maskBoundingBox3M, morphmask3M, gridS, paramS, diagS
