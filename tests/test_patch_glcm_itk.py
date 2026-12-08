"""Patch-wise Haralick maps against ITK's CoocurrenceTextureFeaturesImageFilter.

Runs only when ITK's TextureFeatures module is installed (``pip install itk-texturefeatures``);
skipped otherwise. ITK is set up to count the same voxel pairs and grey levels:

* every offset is given in both signs, since ITK counts each pair in one direction;
* the image is padded by the patch radius plus one with voxels outside ITK's mask, so ITK
  neither reads outside voxels through its boundary condition nor stops an offset early;
* ITK's histogram minimum is the image minimum and its maximum the minimum plus
  nBins * binWidth, so its bins equal ``binWidth`` levels.

Correlation and Haralick correlation are left out: ITK defines them differently (variance
squared; grey levels counted from 0).
"""
import numpy as np
import pytest

itk = pytest.importorskip('itk')
if not hasattr(itk, 'CoocurrenceTextureFeaturesImageFilter'):
    pytest.skip('itk-texturefeatures is not installed', allow_module_level=True)

from cerr.radiomics.ibsi1 import getDirectionOffsets  # noqa: E402
from cerr.radiomics.texture_filters import (quantizeForPatchCooccur,  # noqa: E402
                                            textureByPatchCombineCooccur)

ITK_NAMES = ['Energy', 'Entropy', 'Correlation', 'InverseDifferenceMoment', 'Inertia',
             'ClusterShade', 'ClusterProminence', 'HaralickCorrelation']
OURS_FOR_ITK = {'Energy': 'Energy', 'Entropy': 'Entropy', 'InverseDifferenceMoment': 'InvDiffMom',
                'Inertia': 'Contrast', 'ClusterShade': 'ClustShade',
                'ClusterProminence': 'ClustProminence'}


def _itkMaps(vol3M, nBins, histMin, histMax, patchSizeV, offsetsM):
    pr, pc, ps = patchSizeV
    padV = (pr + 1, pc + 1, ps + 1)
    padVol = np.pad(vol3M, [(p, p) for p in padV]).astype(np.float32)
    padMask = np.pad(np.ones(vol3M.shape, np.uint8), [(p, p) for p in padV])
    # numpy (slice, row, col) -> ITK index (x = col, y = row, z = slice)
    img = itk.image_from_array(np.ascontiguousarray(padVol.transpose(2, 0, 1)))
    mask = itk.image_from_array(np.ascontiguousarray(padMask.transpose(2, 0, 1)))
    filt = itk.CoocurrenceTextureFeaturesImageFilter.New(img)
    filt.SetMaskImage(mask)
    filt.SetInsidePixelValue(1)
    filt.SetNumberOfBinsPerAxis(int(nBins))
    filt.SetHistogramMinimum(float(histMin))
    filt.SetHistogramMaximum(float(histMax))
    filt.SetNeighborhoodRadius([int(pc), int(pr), int(ps)])
    # pyCERR's neighbour for offset (dr, dc, ds) is (-dr, -dc, +ds); give both signs
    offsetC = type(filt.GetOffsets()).New()
    itkOffsets = [[sign * -dc, sign * -dr, sign * ds] for dr, dc, ds in offsetsM for sign in (1, -1)]
    offsetC.Reserve(len(itkOffsets))
    for k, offset in enumerate(itkOffsets):
        offsetC.SetElement(k, [int(v) for v in offset])
    filt.SetOffsets(offsetC)
    filt.Update()
    out = itk.array_from_image(filt.GetOutput()).transpose(1, 2, 0, 3)
    out = out[padV[0]:padV[0] + vol3M.shape[0], padV[1]:padV[1] + vol3M.shape[1],
              padV[2]:padV[2] + vol3M.shape[2]]
    return {name: out[..., k].astype(float) for k, name in enumerate(ITK_NAMES)}


@pytest.mark.parametrize('patchSizeV, direction, binWidth', [
    ([2, 2, 0], 2, 10), ([1, 1, 1], 1, 20), ([1, 2, 0], 2, 10)])
def test_patch_maps_match_itk(patchSizeV, direction, binWidth):
    vol3M = np.round(np.random.default_rng(3).normal(0, 40, size=(20, 24, 6)))
    offsetsM = getDirectionOffsets(direction)
    nBins = int(np.nanmax(quantizeForPatchCooccur(vol3M, binWidth=binWidth)))
    oursS = textureByPatchCombineCooccur(vol3M, None, patchSizeV, offsetsM, binWidth=binWidth,
                                         dtype=np.float64)
    itkS = _itkMaps(vol3M, nBins, vol3M.min(), vol3M.min() + nBins * binWidth, patchSizeV, offsetsM)
    for itkName, ourName in OURS_FOR_ITK.items():
        ours, ref = oursS[ourName], itkS[itkName]
        if itkName == 'ClusterShade':      # crosses zero: compare with the map's range
            assert np.abs(ours - ref).max() <= 1e-5 * np.ptp(ref), itkName
        else:
            np.testing.assert_allclose(ours, ref, rtol=1e-5, atol=1e-7, err_msg=itkName)
