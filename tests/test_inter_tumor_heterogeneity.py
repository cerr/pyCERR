"""Tests for the inter-site tumor heterogeneity features (cSE, cluVar, cluDiss).

The patch-wise Haralick filter is checked against a brute-force per-voxel co-occurrence
matrix, computeAffMatChars against a hand-worked affinity matrix, and the whole pipeline on
the shipped radiomics phantom with its GTV split into three sites.
"""
import json
import os

import numpy as np
import pytest

from cerr import datasets
from cerr import plan_container as pc
from cerr.contour import rasterseg as rs
from cerr.radiomics import ibsi1, texture_utils
from cerr.radiomics import inter_tumor_heterogeneity as isth
from cerr.radiomics.texture_filters import (HARALICK_PATCH_FEATURES, quantizeForPatchCooccur,
                                            textureByPatchCombineCooccur)


def _bruteForcePatchFeatures(q, patchSizeV, offsetsM):
    """Haralick features per voxel from an explicit nL x nL co-occurrence matrix."""
    nL = int(np.nanmax(q))
    nR, nC, nS = q.shape
    pr, pc_, ps = patchSizeV
    outS = {name: np.zeros(q.shape) for name in HARALICK_PATCH_FEATURES}
    lev = np.arange(1, nL + 1, dtype=float)
    iM, jM = np.meshgrid(lev, lev, indexing='ij')
    for r in range(nR):
        for c in range(nC):
            for s in range(nS):
                if np.isnan(q[r, c, s]):
                    continue
                P = np.zeros((nL, nL))
                for dr, dc, ds in offsetsM:
                    for ar in range(r - pr, r + pr + 1):
                        for ac in range(c - pc_, c + pc_ + 1):
                            for asl in range(s - ps, s + ps + 1):
                                br, bc, bs = ar - dr, ac - dc, asl + ds
                                if not (abs(br - r) <= pr and abs(bc - c) <= pc_ and abs(bs - s) <= ps):
                                    continue
                                if min(ar, ac, asl, br, bc, bs) < 0 or ar >= nR or br >= nR \
                                        or ac >= nC or bc >= nC or asl >= nS or bs >= nS:
                                    continue
                                q1, q2 = q[ar, ac, asl], q[br, bc, bs]
                                if np.isnan(q1) or np.isnan(q2):
                                    continue
                                P[int(q1) - 1, int(q2) - 1] += 1
                P = P + P.T
                if P.sum() == 0:            # no valid pair in the patch: all features 0
                    continue
                P = P / P.sum()
                px = P.sum(axis=0)
                mu = np.sum(lev * px)
                sig = np.sum((lev - mu) ** 2 * px)
                muX = 1 / nL
                sigX = np.sum((px - muX) ** 2) / nL
                nz = P > 0
                valS = {'Energy': np.sum(P ** 2),
                        'Entropy': -np.sum(P[nz] * np.log2(P[nz])),
                        'SumAvg': np.sum((iM + jM) * P),
                        'Corr': np.sum((iM - mu) * (jM - mu) * P) / sig if sig > 0 else 0.0,
                        'InvDiffMom': np.sum(P / (1 + (iM - jM) ** 2)),
                        'Contrast': np.sum((iM - jM) ** 2 * P),
                        'ClustShade': np.sum((iM + jM - 2 * mu) ** 3 * P),
                        'ClustProminence': np.sum((iM + jM - 2 * mu) ** 4 * P),
                        'HaralCorr': (np.sum(iM * jM * P) - muX ** 2) / sigX if sigX > 0 else 0.0}
                for name, val in valS.items():
                    outS[name][r, c, s] = val
    return outS


@pytest.mark.parametrize('direction, patchSizeV', [(2, [2, 2, 0]), (2, [1, 2, 0]), (1, [1, 1, 1])])
def test_patch_cooccur_matches_brute_force(direction, patchSizeV):
    rng = np.random.default_rng(7)
    scan3M = rng.normal(size=(7, 8, 4))
    scan3M[3, 2, 1] = np.nan
    scan3M[0, 7, 3] = np.nan
    numLevels = 5
    offsetsM = ibsi1.getDirectionOffsets(direction)

    outS = textureByPatchCombineCooccur(scan3M, numLevels, patchSizeV, offsetsM, dtype=np.float64)
    q = quantizeForPatchCooccur(scan3M, numLevels)
    refS = _bruteForcePatchFeatures(q, patchSizeV, offsetsM)

    assert set(outS) == set(HARALICK_PATCH_FEATURES)
    for name in HARALICK_PATCH_FEATURES:
        np.testing.assert_allclose(outS[name], refS[name], rtol=1e-9, atol=1e-9, err_msg=name)


def test_quantize_rounds_half_away_from_zero():
    # slope 0.5: 3 -> 2.5 rounds to 3 like MATLAB round(), not to 2
    np.testing.assert_array_equal(quantizeForPatchCooccur(np.array([0., 3., 4.]), 3), [1, 3, 3])
    np.testing.assert_array_equal(quantizeForPatchCooccur(np.array([0., 1., 2., 3.]), 3), [1, 2, 2, 3])
    np.testing.assert_array_equal(quantizeForPatchCooccur(np.array([0., 0.12, 0.2]), binWidth=0.05),
                                  [1, 3, 5])


def test_process_image_selects_haralick_types():
    rng = np.random.default_rng(1)
    scan3M = rng.normal(size=(12, 12, 3))
    mask3M = np.zeros(scan3M.shape, dtype=bool)
    mask3M[3:9, 4:10, 1] = True
    paramS = {'Type': ['Energy', 'Homogeneity'], 'Directionality': 2, 'NumLevels': 8,
              'PatchSize': [1, 1, 0]}
    outS = texture_utils.processImage('HaralickCooccurance', scan3M, mask3M, paramS)
    assert sorted(outS) == ['Energy', 'InvDiffMom']
    assert outS['Energy'].shape == scan3M.shape
    # Maps cover the mask's bounding box (here the mask itself) and are 0 elsewhere
    assert not outS['Energy'][~mask3M].any()
    assert outS['Energy'][mask3M].min() > 0


def test_haralick_field_name_uses_matlab_directionality():
    settingS = {'Type': 'Energy', 'Directionality': 2, 'NumLevels': 32, 'PatchSize': [2, 2, 0]}
    assert '_2d_' in ibsi1.createFieldNameFromParameters('HaralickCooccurance', settingS)
    settingS['Directionality'] = 1
    assert '_3d_' in ibsi1.createFieldNameFromParameters('HaralickCooccurance', settingS)


def test_aff_mat_chars_hand_worked():
    # Off-diagonal 256s form one 8-connected region of 8 entries (level 10); the anti-diagonal
    # 10s form one region of 4 entries (level 1); the zero diagonal is left out.
    amat = np.array([[0, 256, 256, 10],
                     [256, 0, 10, 256],
                     [256, 10, 0, 256],
                     [10, 256, 256, 0]], dtype=float)
    cvar, ckurt, cskew, aseg, levelSizeMat = isth.computeAffMatChars(amat)

    np.testing.assert_array_equal(np.diag(aseg), 0)
    assert aseg[0, 3] == 1 and aseg[0, 1] == 10
    # minA = 4, maxA = 8 -> size bins 5:0.4:8 (8 bins); area 4 -> first bin, area 8 -> last bin
    expected = np.zeros((10, 8))
    expected[0, 0] = 1
    expected[9, 7] = 1
    np.testing.assert_array_equal(levelSizeMat, expected)

    colStd = np.sqrt(0.1)  # one 1 among 10 rows, ddof=1
    assert cvar == pytest.approx(np.std([colStd, 0, 0, 0, 0, 0, 0, colStd], ddof=1))
    shift = 0.1 + 1 / 8   # mean normalized level + mean normalized size
    assert ckurt == pytest.approx(((2 - shift) ** 3 + (18 - shift) ** 3) / 80)
    assert cskew == pytest.approx(((2 - shift) ** 4 + (18 - shift) ** 4) / 80)


def test_identical_clusters_give_zero_features():
    with pytest.warns(UserWarning):
        featS = isth.computeISTHFromClusterFeatures(np.ones((6, 6)))
    assert featS == {'cSE': 0.0, 'cluVar': 0.0, 'cluDiss': 0.0}


@pytest.fixture(scope='module')
def phantomPlanC():
    """Radiomics phantom with GTV-1 split by slices into three sites (structures 1-3)."""
    phantomDir = os.path.join(os.path.dirname(datasets.__file__), 'radiomics_phantom_dicom', 'pat_1')
    planC = pc.loadDcmDir(phantomDir)
    mask3M = rs.getStrMask(0, planC)
    slicesV = np.unique(np.where(mask3M)[2])
    for k, slcV in enumerate(np.array_split(slicesV, 3)):
        siteMask3M = np.zeros_like(mask3M)
        siteMask3M[:, :, slcV] = mask3M[:, :, slcV]
        planC = pc.importStructureMask(siteMask3M, 0, f'site{k}', planC)
    return planC


def test_isth_features_on_phantom(phantomPlanC):
    paramS = isth.getDefaultTextureParams()
    assert paramS['binWidth'] == 5 and paramS['NumLevels'] is None   # 5 HU bins by default
    paramS['NumLevels'] = 32
    paramS['binWidth'] = None
    featS = isth.getInterTumorHeteroFeature([1, 2, 3], paramS, 5, phantomPlanC, randomState=0)
    assert set(featS) == {'cSE', 'cluVar', 'cluDiss'}
    assert all(np.isfinite(v) for v in featS.values())
    assert featS['cluDiss'] > 0
    # Seeded k-means makes the features reproducible
    again = isth.getInterTumorHeteroFeature([1, 2, 3], paramS, 5, phantomPlanC, randomState=0)
    assert again == featS


def test_patch_cooccur_sort_mode_matches_dense(monkeypatch):
    """Above MAX_DENSE_CELLS the kernel sorts pair codes instead of counting in an nL x nL array."""
    from cerr.radiomics import patch_cooccur_kernels
    rng = np.random.default_rng(5)
    scan3M = np.round(rng.normal(0, 30, size=(15, 18, 4)))
    scan3M[2, 3, 1] = np.nan
    offsetsM = ibsi1.getDirectionOffsets(1)
    denseS = textureByPatchCombineCooccur(scan3M, None, [1, 2, 1], offsetsM, binWidth=3)
    monkeypatch.setattr(patch_cooccur_kernels, 'MAX_DENSE_CELLS', 0)
    sortS = textureByPatchCombineCooccur(scan3M, None, [1, 2, 1], offsetsM, binWidth=3)
    for name in HARALICK_PATCH_FEATURES:
        np.testing.assert_allclose(sortS[name], denseS[name], rtol=1e-10, atol=1e-10, err_msg=name)


def test_patch_cooccur_float32_default_and_selection():
    rng = np.random.default_rng(2)
    scan3M = rng.normal(size=(10, 11, 2))
    flagV = [1, 0, 0, 0, 1, 0, 0, 0, 1]
    outS = textureByPatchCombineCooccur(scan3M, 16, [1, 1, 0], ibsi1.getDirectionOffsets(2), flagV)
    refS = textureByPatchCombineCooccur(scan3M, 16, [1, 1, 0], ibsi1.getDirectionOffsets(2),
                                        dtype=np.float64)
    assert sorted(outS) == ['Energy', 'HaralCorr', 'InvDiffMom']
    for name, map3M in outS.items():
        assert map3M.dtype == np.float32
        np.testing.assert_allclose(map3M, refS[name], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize('patchSizeV', [[2, 2, 0], [1, 1, 1], [3, 1, 2]])
def test_patch_cooccur_structure_mask(patchSizeV):
    """Gray levels span the structure's intensities; only structure voxels are computed."""
    rng = np.random.default_rng(4)
    scan3M = np.round(rng.normal(0, 30, size=(16, 17, 7)))
    structureMask3M = np.zeros(scan3M.shape, dtype=bool)
    structureMask3M[6:9, 7:9, 3] = True
    structureMask3M[10, 12, 4] = True
    offsetsM = ibsi1.getDirectionOffsets(1 if patchSizeV[2] else 2)
    strMin, strMax = scan3M[structureMask3M].min(), scan3M[structureMask3M].max()
    assert scan3M.min() < strMin and scan3M.max() > strMax    # structure range is narrower

    for quantS in ({'numLevels': 8}, {'numLevels': None, 'binWidth': 5}):
        numLevels = quantS.pop('numLevels')
        maskS = textureByPatchCombineCooccur(scan3M, numLevels, patchSizeV, offsetsM,
                                             structureMask3M=structureMask3M, **quantS)
        # Same as filtering the whole image with the same min/max (here the structure's range) ...
        refS = textureByPatchCombineCooccur(scan3M, numLevels, patchSizeV, offsetsM,
                                            minIntensity=strMin, maxIntensity=strMax, **quantS)
        # ... and not the same as levels over the whole image's range
        imageS = textureByPatchCombineCooccur(scan3M, numLevels, patchSizeV, offsetsM, **quantS)
        for name in HARALICK_PATCH_FEATURES:
            np.testing.assert_array_equal(maskS[name][structureMask3M], refS[name][structureMask3M],
                                          err_msg=name)
            assert not maskS[name][~structureMask3M].any(), name
        assert not np.allclose(maskS['Entropy'][structureMask3M], imageS['Entropy'][structureMask3M])


def test_patch_cooccur_structure_levels_span_structure():
    """numLevels levels span the structure: a structure of two intensities uses levels 1 and nL."""
    scan3M = np.zeros((9, 9, 1))
    scan3M[:, :, 0] = np.tile([100., 200.], 41)[:81].reshape(9, 9)   # checkerboard 100/200
    scan3M[0, :, 0] = -1000                                          # far outside the structure
    structureMask3M = np.zeros(scan3M.shape, dtype=bool)
    structureMask3M[3:6, 3:6, 0] = True
    outS = textureByPatchCombineCooccur(scan3M, 32, [1, 1, 0], ibsi1.getDirectionOffsets(2),
                                        flagV=[0, 0, 0, 0, 0, 1, 0, 0, 0], dtype=np.float64,
                                        structureMask3M=structureMask3M)
    # Neighbours differ by 31 levels (1 vs 32) horizontally and vertically, 0 diagonally
    contrastV = outS['Contrast'][structureMask3M]
    assert contrastV.max() > 31 ** 2 * 0.4


def test_patch_cooccur_num_threads():
    import numba
    rng = np.random.default_rng(6)
    scan3M = rng.normal(size=(12, 13, 3))
    before = numba.get_num_threads()
    oneS = textureByPatchCombineCooccur(scan3M, 16, [2, 2, 0], ibsi1.getDirectionOffsets(2), numThreads=1)
    allS = textureByPatchCombineCooccur(scan3M, 16, [2, 2, 0], ibsi1.getDirectionOffsets(2))
    assert numba.get_num_threads() == before            # restored after the call
    for name in HARALICK_PATCH_FEATURES:
        np.testing.assert_array_equal(oneS[name], allS[name])
    with pytest.raises(ValueError, match='numThreads'):
        textureByPatchCombineCooccur(scan3M, 16, [2, 2, 0], ibsi1.getDirectionOffsets(2),
                                     numThreads=numba.config.NUMBA_NUM_THREADS + 1)


def test_process_image_restrict_to_structure_mask():
    rng = np.random.default_rng(8)
    scan3M = np.round(rng.normal(0, 30, size=(20, 22, 4)))
    mask3M = np.zeros(scan3M.shape, dtype=bool)
    mask3M[8:12, 9:13, 1:3] = True
    paramS = {'Type': ['Entropy', 'Contrast'], 'Directionality': 2, 'binWidth': 5,
              'PatchSize': [2, 2, 0], 'RestrictToStructureMask': True, 'NumThreads': 1}
    outS = texture_utils.processImage('HaralickCooccurance', scan3M, mask3M, paramS)
    refS = textureByPatchCombineCooccur(scan3M, None, [2, 2, 0], ibsi1.getDirectionOffsets(2),
                                        binWidth=5, minIntensity=scan3M[mask3M].min(),
                                        maxIntensity=scan3M[mask3M].max())
    for name in ['Entropy', 'Contrast']:
        np.testing.assert_array_equal(outS[name][mask3M], refS[name][mask3M])
        assert not outS[name][~mask3M].any()      # nothing computed outside the structure


def test_patch_cooccur_uniform_and_isolated_voxels():
    """Probabilities sum to 1; zero variance gives correlation 0; no valid pairs gives all 0."""
    scan3M = np.full((9, 9, 1), 100.0)
    scan3M[0, 0, 0] = 0.0          # sets the bottom of the grey-level range
    scan3M[8, 8, 0] = 300.0        # top of the range
    scan3M[3:6, 3:6, 0] = 200.0    # a uniform 3 x 3 block
    scan3M[6:9, 0:3, 0] = np.nan
    scan3M[7, 1, 0] = 50.0         # isolated: all its neighbours are NaN
    outS = textureByPatchCombineCooccur(scan3M, 4, [1, 1, 0], ibsi1.getDirectionOffsets(2),
                                        dtype=np.float64)
    level = quantizeForPatchCooccur(scan3M, 4)[4, 4, 0]
    # Centre of the uniform block: one cell, p = 1
    assert outS['Energy'][4, 4, 0] == 1.0
    assert outS['Entropy'][4, 4, 0] == 0.0
    assert outS['SumAvg'][4, 4, 0] == 2 * level
    assert outS['Corr'][4, 4, 0] == 0.0
    # Isolated voxel: every feature 0
    for name in HARALICK_PATCH_FEATURES:
        assert outS[name][7, 1, 0] == 0.0, name


def _haralickSettings(hParamS):
    return {'imageType': {'HaralickCooccurance': hParamS},
            'settings': {'cropToMask': {'method': 'expand', 'size': [3, 3, 3]}},
            'featureClass': {'firstOrder': {'featureList': ['all']}}}


def test_haralick_feature_extraction_names(phantomPlanC, tmp_path):
    settingsFile = tmp_path / 'haralick.json'
    base = {'Directionality': 2, 'PatchSize': [2, 2, 0]}
    for hParamS, prefix in [({'Type': 'Entropy', 'NumLevels': 32},
                             'haralickcooccurance_Entropy_2d_32levels_patchsize220'),
                            ({'Type': ['Sum Avg'], 'binWidth': 25},
                             'haralickcooccurance_SumAvg_2d_binwidth25_patchsize220')]:
        settingsFile.write_text(json.dumps(_haralickSettings({**base, **hParamS})))
        featS, __ = ibsi1.computeScalarFeatures(0, 0, str(settingsFile), phantomPlanC)
        assert f'{prefix}_firstOrder_mean' in featS
    for badType in [['Entropy', 'Energy'], 'all']:
        settingsFile.write_text(json.dumps(_haralickSettings({**base, 'Type': badType, 'NumLevels': 32})))
        with pytest.raises(ValueError, match='single'):
            ibsi1.computeScalarFeatures(0, 0, str(settingsFile), phantomPlanC)


def test_texture_maps_labelled_per_map(phantomPlanC, tmp_path):
    settingsFile = tmp_path / 'maps.json'
    settingS = _haralickSettings({'Type': ['Entropy', 'Energy'], 'Directionality': 2,
                                  'NumLevels': 32, 'PatchSize': [2, 2, 0]})
    del settingS['featureClass']
    settingsFile.write_text(json.dumps(settingS))
    numScans = len(phantomPlanC.scan)
    texture_utils.generateTextureMapFromPlanC(phantomPlanC, 0, 0, str(settingsFile))
    labels = [phantomPlanC.scan[k].scanInfo[0].imageType for k in range(numScans, len(phantomPlanC.scan))]
    del phantomPlanC.scan[numScans:]
    assert labels == ['HaralickCooccurance_Energy', 'HaralickCooccurance_Entropy']
