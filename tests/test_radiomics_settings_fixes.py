"""Regression tests for radiomics settings and filter fixes.

Each test covers one issue found while documenting the settings:
padding "none" still padded, two-value padding sizes crashed, the mean filter failed for
[r, c, 0] kernels, Laws kernel sets were empty or crashed (and names went through eval),
Gabor failed without OrientationAggregation or Padding, Gabor Radius_mm was used as voxels,
a missing settings.firstOrder block raised KeyError, _StdDev held the feature value with
avgType "texture", and shape features read the orientation of scan 0.
"""
import copy
import json
import os

import numpy as np
import pytest

from cerr import datasets
from cerr import plan_container as pc
from cerr.radiomics import ibsi1, preprocess, texture_filters, texture_utils

phantomDir = os.path.join(os.path.dirname(datasets.__file__), 'radiomics_phantom_dicom', 'pat_1')

BASE_SETTINGS = {
    "imageType": {"Original": {}},
    "settings": {
        "cropToMask": {"method": "expand", "size": [2, 2, 2]},
        "firstOrder": {"offsetForEnergy": 1000, "binWidthEntropy": 25},
        "texture": {"minSegThreshold": -1000, "maxSegThreshold": 400, "binwidth": 25,
                    "directionality": "3D", "avgType": "feature", "voxelOffset": 1,
                    "patchRadiusVox": [1, 1, 1], "imgDiffThresh": 0}
    },
    "featureClass": {"shape": {"featureList": ["all"]}, "firstOrder": {"featureList": ["all"]},
                     "glcm": {"featureList": ["all"]}}
}


@pytest.fixture(scope='module')
def planC():
    return pc.loadDcmDir(phantomDir)


def _features(planC, settingS, tmp_path, scanNum=0, structNum=0):
    settingsFile = tmp_path / 'settings.json'
    settingsFile.write_text(json.dumps(settingS))
    return ibsi1.computeScalarFeatures(scanNum, structNum, str(settingsFile), planC)[0]


def _preprocessedShape(planC, settingS):
    vol3M = preprocess.preProcessForRadiomics(0, 0, copy.deepcopy(settingS), planC)[0]
    return vol3M.shape


def test_padding_none_means_no_padding(planC):
    noBlockS = copy.deepcopy(BASE_SETTINGS)
    noneS = copy.deepcopy(BASE_SETTINGS)
    noneS['settings']['padding'] = {'method': 'none', 'size': [6, 6, 6]}
    mirrorS = copy.deepcopy(BASE_SETTINGS)
    mirrorS['settings']['padding'] = {'method': 'mirror', 'size': [6, 6, 6]}
    shapeNoBlock = _preprocessedShape(planC, noBlockS)
    assert _preprocessedShape(planC, noneS) == shapeNoBlock
    assert _preprocessedShape(planC, mirrorS) == tuple(n + 12 for n in shapeNoBlock)


def test_padding_two_values_pads_rows_and_cols_only(planC):
    twoS = copy.deepcopy(BASE_SETTINGS)
    twoS['settings']['padding'] = {'method': 'mirror', 'size': [4, 5]}
    threeS = copy.deepcopy(BASE_SETTINGS)
    threeS['settings']['padding'] = {'method': 'mirror', 'size': [4, 5, 0]}
    assert _preprocessedShape(planC, twoS) == _preprocessedShape(planC, threeS)


def test_mean_filter_2d_kernel_with_zero_slices():
    scan3M = np.random.default_rng(0).normal(size=(12, 13, 4))
    np.testing.assert_array_equal(texture_filters.meanFilter(scan3M, [5, 5, 0]),
                                  texture_filters.meanFilter(scan3M, [5, 5]))


@pytest.mark.parametrize('direction, filterType, numKernels', [
    ('2d', '3', 8), ('2d', '5', 25), ('2d', 'all', 33),
    ('3d', '3', 27), ('3d', '5', 125), ('3d', 'all', 152), ('all', 'all', 185)])
def test_laws_kernel_sets(direction, filterType, numKernels):
    assert len(texture_filters.getLawsMasks(direction, filterType)) == numKernels


def test_laws_named_kernel_without_eval():
    masks = texture_filters.getLawsMasks('3d', 'e5l5s5', normFlag=True)
    assert list(masks) == ['E5L5S5'] and masks['E5L5S5'].shape == (5, 5, 5)
    for bad in ['AB12', '__im', 'E5L5S', 'X5L5S5']:
        with pytest.raises(ValueError, match='Laws kernel'):
            texture_filters.getLawsMasks('3d', bad)


GABOR_PARAMS = {'Sigma_mm': 2.1, 'Wavlength_mm': 1.4, 'SpatialAspectRatio': 1.5,
                'Orientation': [60, 120, 180], 'VoxelSize_mm': np.array([1.0, 1.0, 1.0])}


def test_gabor_without_aggregation_or_padding():
    scan3M = np.random.default_rng(1).normal(size=(30, 31, 3))
    mask3M = np.ones(scan3M.shape, dtype=bool)
    outS = texture_utils.processImage('Gabor', scan3M, mask3M, dict(GABOR_PARAMS))
    assert sorted(outS) == ['gabor_120', 'gabor_180', 'gabor_60']
    # Same as with an explicit zero padding entry, and with aggregation on top
    padded = dict(GABOR_PARAMS, Padding={'Size': [0, 0, 0], 'Method': 'none', 'Flag': False})
    padS = texture_utils.processImage('Gabor', scan3M, mask3M, padded)
    for key in outS:
        np.testing.assert_array_equal(outS[key], padS[key])
    aggS = texture_utils.processImage('Gabor', scan3M, mask3M,
                                      dict(GABOR_PARAMS, OrientationAggregation='average'))
    np.testing.assert_allclose(aggS['gabor_60_120_180_average'],
                               np.mean([outS[k] for k in outS], axis=0))


def test_gabor_radius_in_mm():
    """Radius_mm 4 on 2 mm voxels is a kernel half-size of 2 voxels."""
    scan3M = np.random.default_rng(2).normal(size=(30, 31, 2))
    mask3M = np.ones(scan3M.shape, dtype=bool)
    paramS = dict(GABOR_PARAMS, Orientation=[60], Radius_mm=4, VoxelSize_mm=np.array([2.0, 2.0, 2.0]))
    outS = texture_utils.processImage('Gabor', scan3M, mask3M, paramS)
    refS, hS = texture_filters.gaborFilter(scan3M, 2.1 / 2, 1.4 / 2, 1.5, np.array([60]), {},
                                           np.array([2, 2]))
    np.testing.assert_array_equal(outS['gabor_60'], refS['gabor_60'])
    assert hS['even']['gabor_60'].shape == (5, 5)


def test_first_order_block_optional(planC, tmp_path):
    withS = copy.deepcopy(BASE_SETTINGS)
    withS['settings']['firstOrder'] = {}
    withoutS = copy.deepcopy(BASE_SETTINGS)
    del withoutS['settings']['firstOrder']
    withF = _features(planC, withS, tmp_path)
    withoutF = _features(planC, withoutS, tmp_path)
    assert withoutF.keys() == withF.keys()
    assert withoutF['original_firstOrder_energy'] == withF['original_firstOrder_energy']


def test_merged_texture_std_dev_is_zero(planC, tmp_path):
    settingS = copy.deepcopy(BASE_SETTINGS)
    settingS['settings']['texture']['avgType'] = 'texture'
    featS = _features(planC, settingS, tmp_path)
    stdKeys = [k for k in featS if '_glcm_' in k and k.endswith('_StdDev')]
    assert stdKeys and all(featS[k] == 0 for k in stdKeys)
    assert featS['original_glcm_energy_3D_comb'] > 0


def test_shape_uses_orientation_of_requested_scan(planC, tmp_path):
    """With another scan at index 0, shape features still use scanNum's orientation."""
    class OtherScan:
        scanUID = 'another-scan'

        def getScanOrientation(self):
            raise AssertionError('orientation read from planC.scan[0]')

    settingS = copy.deepcopy(BASE_SETTINGS)
    settingS['featureClass'] = {'shape': {'featureList': ['all']}}
    expected = _features(planC, settingS, tmp_path)
    planC.scan.insert(0, OtherScan())
    try:
        got = _features(planC, settingS, tmp_path, scanNum=1)
    finally:
        planC.scan.pop(0)
    assert got['original_shape_volume'] == expected['original_shape_volume']


@pytest.mark.parametrize('kernelSize, expected', [([5, 5, 5], 'mean_kernel_size5x5x5'),
                                                  ([3, 3], 'mean_kernel_size3x3'),
                                                  ([5, 5, 0], 'mean_kernel_size5x5')])
def test_mean_feature_key(kernelSize, expected):
    assert ibsi1.createFieldNameFromParameters('Mean', {'KernelSize': kernelSize}) == expected
