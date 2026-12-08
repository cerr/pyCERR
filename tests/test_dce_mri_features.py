"""Unit tests for the semi-quantitative DCE-MRI features
(``cerr.mri_metrics.dce_mri.semiQuantFeatures``) on curves with known values.
"""
import numpy as np
import pytest

from cerr.mri_metrics.dce_mri import semiQuantFeatures

timeV = np.arange(11) * 0.5          # min from the start of uptake


def _curves():
    tt = timeV
    washout = 2.0 * (1 - np.exp(-3 * tt)) * np.exp(-0.2 * tt)   # peaks, then drops
    plateau = 1.5 * (1 - np.exp(-0.8 * tt))                     # still rising
    return np.vstack([washout, plateau])


@pytest.mark.parametrize('sigType', ['RSE', 'CC'])
def test_signal_enhancement_ratio_is_end_over_peak(sigType):
    # Curves are baseline-relative (RSE = S/S0 - 1, or concentration), so the
    # ratio (S2 - S0) / (S1 - S0) is the last value over the peak.
    sigM = _curves()
    baselineV = np.array([500.0, 800.0])      # baseline signal; must not matter
    featS, _ = semiQuantFeatures(sigM, timeV, baselineV, sigType=sigType)
    np.testing.assert_allclose(featS['SignalEnhancementRatio'],
                               sigM[:, -1] / sigM.max(axis=1), rtol=1e-9)
    assert featS['SignalEnhancementRatio'][0] < 1
    assert featS['SignalEnhancementRatio'][1] == pytest.approx(1.0)


def test_peak_and_time_to_peak():
    sigM = _curves()
    featS, _ = semiQuantFeatures(sigM, timeV, np.ones(2), sigType='RSE')
    np.testing.assert_allclose(featS['PeakEnhancement'], sigM.max(axis=1))
    np.testing.assert_allclose(featS['TimeToPeak'], timeV[sigM.argmax(axis=1)])
    assert np.isnan(featS['WashOutSlope'][1])          # peak at the last frame
    assert featS['WashOutSlope'][0] < 0
