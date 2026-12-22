DCE-MRI uptake features
=======================

In dynamic contrast-enhanced (DCE) MRI, a series of volumes is acquired as
contrast agent arrives in and washes out of tissue. The shape of each voxel's
uptake curve (how fast it rises, how high it peaks, whether it washes out) is
described by **semi-quantitative features** that need no pharmacokinetic
model. :mod:`cerr.mri_metrics.dce_mri` computes them from the series in
``planC``:

* for the ROI-average curve, with :func:`~cerr.mri_metrics.dce_mri.calcROImeanUptakeFeatures`;
* for every ROI voxel, with :func:`~cerr.mri_metrics.dce_mri.calcROIuptakeFeatures`,
  and as feature maps with :func:`~cerr.mri_metrics.dce_mri.createFeatureMaps`.

The signal is analysed either as **relative signal enhancement** (RSE,
S(t)/S0 - 1) or as **contrast-agent concentration** (CC, mM), converted with
the spoiled gradient-echo signal equation.

Prerequisites
-------------

* **One** ``planC`` **scan per time point, and no other scans.** The feature
  functions read every scan in ``planC`` as the time series. Load the DCE
  series on its own, and compute features before importing maps as scans
  (see `Feature maps`_).
* **An ROI structure** on the DCE grid.
* **Acquisition times.** By default they are read from each scan's DICOM
  header. Otherwise pass them in minutes with ``timeV=``.
* For CC: the pre-contrast T1 (``T10``) and the contrast agent's relaxivity
  (``r1``). The repetition time and flip angle are read from the header or
  given explicitly.

Minimal example
---------------

.. code-block:: python

   from cerr import plan_container as pc
   from cerr.mri_metrics import dce_mri as dce

   planC = pc.loadDcmDir(dceDir)    # the DCE series and its RTSTRUCT
   roiNum = 0

   featS, basePts = dce.calcROImeanUptakeFeatures(planC, roiNum, basePts=3)
   print(featS['PeakEnhancement'], featS['TimeToPeak'])

``basePts`` is the index of the first frame after contrast arrives: frames
``0`` to ``basePts - 1`` form the baseline, and times are measured from frame
``basePts``. Leave it out to pick it interactively: the ROI-mean curve is
plotted and you enter the frame.

Each feature is returned as a one-element array for the ROI-mean curve, and as
one value per voxel in the voxel-wise functions.

Trying it without data
----------------------

The example below builds a 16-frame series, 30 s apart, from a known
concentration curve, so the results can be checked. A tumour core enhances
quickly and washes out; the rim around it enhances slowly. Contrast arrives at
1.5 min (frame 3). The signal follows the spoiled gradient-echo equation, and
each frame gets a DICOM-style acquisition time.

.. code-block:: python

   import os, tempfile
   import numpy as np
   import nibabel as nib
   from cerr import plan_container as pc
   from cerr.mri_metrics import dce_mri as dce

   nR, nC, nS, nT = 40, 40, 6, 16
   timeMinV = np.arange(nT) * 0.5                 # minutes
   T10, r1, TR, FA = 1.5, 4.5, 0.005, 15.0        # s, 1/(mM s), s, degrees
   rr, cc = np.meshgrid(np.arange(nR), np.arange(nC), indexing='ij')
   dist = np.hypot(rr - 20, cc - 20)
   roi3M = np.repeat((dist < 12)[:, :, None], nS, axis=2)
   core3M = np.repeat((dist < 6)[:, :, None], nS, axis=2)

   def conc(t, amp, kIn, kOut, t0=1.5):          # concentration, mM
       tt = np.clip(t - t0, 0, None)
       return amp * (1 - np.exp(-kIn * tt)) * np.exp(-kOut * tt)

   def spgr(C):                                   # signal from concentration
       E1 = np.exp(-TR * (1 / T10 + r1 * C))
       a = np.deg2rad(FA)
       return 1000 * np.sin(a) * (1 - E1) / (1 - np.cos(a) * E1)

   planC = None
   for k, t in enumerate(timeMinV):
       C3M = np.where(core3M, conc(t, 1.0, 4.0, 0.3),
                      np.where(roi3M, conc(t, 0.5, 0.8, 0.0), 0.0))
       if planC is None:                          # the first frame sets the grid
           f = os.path.join(tempfile.mkdtemp(), 'dce_t0.nii.gz')
           nib.save(nib.Nifti1Image(spgr(C3M).astype(np.float32),
                                    np.diag([1., 1., 3., 1.])), f)
           planC = pc.loadNiiScan(f, imageType='MR SCAN')
           xV, yV, zV = planC.scan[0].getScanXYZVals()
       else:
           planC = pc.importScanArray(spgr(C3M), xV, yV, zV, 'MR', 0, planC)
       sec = 9 * 3600 + 30 * k                    # 09:00:00, then every 30 s
       for si in planC.scan[-1].scanInfo:
           si.acquisitionTime = '%02d%02d%02d' % (sec // 3600, sec // 60 % 60, sec % 60)
   planC = pc.importStructureMask(roi3M, 0, 'tumor', planC)

ROI-mean features as RSE and as concentration:

.. code-block:: python

   featS, basePts = dce.calcROImeanUptakeFeatures(planC, 0, basePts=3, sigType='RSE')
   concDict = dce.buildConcDict(planC, 0, T10=T10, r1=r1, TR=TR, FA=FA)
   featC, _ = dce.calcROImeanUptakeFeatures(planC, 0, basePts=3, sigType='CC',
                                            concDict=concDict)
   for key in ('PeakEnhancement', 'TimeToPeak', 'WashInSlope',
               'SignalEnhancementRatio'):
       print(key, round(float(featS[key][0]), 3), round(float(featC[key][0]), 3))

.. code-block:: text

   PeakEnhancement 2.159 0.442
   TimeToPeak 3.0 3.0
   WashInSlope 0.72 0.147
   SignalEnhancementRatio 0.928 0.911

The concentration peak, 0.442 mM, matches the true ROI-mean peak of the
synthetic curves (0.443 mM), 3 minutes after contrast arrives. As RSE, the
same peak is a 216 % rise over baseline.

For the ROI mean in CC, the mean *signal* is converted to concentration.
Because that conversion is nonlinear, this is close to, but not the same as,
the mean of the voxels' concentrations: here the last frame is 0.403 mM
instead of 0.413 mM, so the signal enhancement ratio is 0.911 rather than the
0.934 of the mean concentration curve. Voxel-wise features have no such
averaging.

Features
--------

Times are in minutes from the start of uptake (frame ``basePts``). "Signal"
is RSE or concentration, depending on ``sigType``.

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Feature
     - Definition
   * - ``PeakEnhancement``
     - Peak signal.
   * - ``TimeToPeak``
     - Time of the peak.
   * - ``SignalAtHalfPeak``, ``TimeToHalfPeak``
     - Signal and time at the sample closest to half the peak, before the
       peak.
   * - ``TimeToHalfWashout``
     - The sample time closest to halfway between the peak and the last frame.
       Undefined (NaN) when the peak is the last frame.
   * - ``WashInSlope``
     - ``PeakEnhancement / TimeToPeak``.
   * - ``WashOutSlope``
     - (last-frame signal - peak) / (last time - ``TimeToPeak``); negative when
       the signal washes out. NaN when the peak is the last frame.
   * - ``InitialGradient``
     - Slope of a straight-line fit to the rising curve between 10 % and 70 %
       of the peak.
   * - ``WashOutGradient``
     - Slope of a straight-line fit after the peak, between 10 % and 70 % of
       the drop from the peak to the last frame.
   * - ``SignalEnhancementRatio``
     - Last-frame enhancement relative to peak enhancement, (S2 - S0) / (S1 -
       S0), with S1 the peak and S2 the last frame.
   * - ``AUCatPeak``, ``AUCatHalfPeak``, ``AUCatHalfWashout``
     - Area under the curve from the start of uptake to ``TimeToPeak``,
       ``TimeToHalfPeak`` and ``TimeToHalfWashout`` (trapezoidal rule).

Voxel-wise features
-------------------

:func:`~cerr.mri_metrics.dce_mri.calcROIuptakeFeatures` computes the same
features for every ROI voxel. It returns one dictionary per ROI slice, each
holding one value per voxel of that slice:

.. code-block:: python

   featList, basePts = dce.calcROIuptakeFeatures(planC, 0, basePts=3, sigType='RSE')

Voxel-wise options, on top of those in `Options`_:

* ``enhThresh``: skip voxels whose peak is below ``enhThresh`` times their
  baseline, for example non-enhancing necrosis.

Feature maps
------------

:func:`~cerr.mri_metrics.dce_mri.createFeatureMaps` places the voxel values
back on the scan grid, one 3-D map per feature. With ``importFlag=True`` it
also adds each map to ``planC``, as a scan (``type='scan'``) or a dose
(``type='dose'``), named after the feature:

.. code-block:: python

   mapDict, planC = dce.createFeatureMaps(featList, 0, planC, importFlag=True,
                                          type='scan')
   ttp3M = mapDict['TimeToPeak']
   print(np.nanmedian(ttp3M[core3M]), np.nanmedian(ttp3M[roi3M & ~core3M]))

.. code-block:: text

   0.5 6.0

The core peaks half a minute after contrast arrives and then washes out. The
rim is still rising at the last frame, so its time to peak is the last frame,
6 minutes after arrival, and its wash-out slope is undefined.

Imported maps are scans, so run the feature functions before importing maps,
or on a ``planC`` holding only the DCE series.

Options
-------

Both feature functions take:

``sigType``
    ``'RSE'`` (default) or ``'CC'``. CC needs ``concDict``.
``concDict``
    Parameters of the signal-to-concentration conversion. Build it with
    :func:`~cerr.mri_metrics.dce_mri.buildConcDict`::

        concDict = dce.buildConcDict(planC, scanNum, T10=1.5, r1=4.5)

    ``TR`` (seconds) and ``FA`` (degrees) are read from the DICOM header when
    not given; the header's repetition time is in milliseconds and is
    converted. ``clip=[min, max]`` clips S(t)/S0 before conversion, which
    guards the conversion against noisy ratios.
``basePts``
    First uptake frame; ``None`` asks interactively.
``timeV``
    Acquisition times in minutes, in scan order, instead of the header times.
``imgSmoothDict``
    In-plane Gaussian smoothing of each frame before analysis:
    ``{'kernelSize': 3, 'sigma': 1.0}``.
``temporalSmoothFlag``
    Smooth each curve after its peak with cubic splines.
``resampFlag``
    Resample curves to 0.1-minute steps before measuring.

Timing
------

:func:`~cerr.mri_metrics.dce_mri.getAcqTime` returns the time of each scan in
minutes. With no ``timeKey`` it tries, in order:

1. ``temporalPositionIdentifier`` (0020,0100), for ordering;
2. ``acquisitionTime`` (0008,0032);
3. ``triggerTime`` (0018,1060), in milliseconds.

The times must differ between scans. Pass ``timeKey`` to force a field.
:func:`~cerr.mri_metrics.dce_mri.getScanOrder` returns the scan indices in time
order; the `urOMT <https://github.com/cerr/urOMT>`_ package uses it to order its frames.

Choosing the start of uptake for a cohort
-----------------------------------------

Picking ``basePts`` for many patients one call at a time is slow.
:func:`~cerr.mri_metrics.dce_mri.batchSelectStartOfUptake` loads each patient
folder under a root directory, saves its ROI-mean uptake curve as a PNG, then
shows the plots one after another and records the frame you enter for each in
``user_inputs.xlsx``:

.. code-block:: python

   dce.batchSelectStartOfUptake(cohortDir, saveDir, strName='GTV')

Building on these functions
---------------------------

Three functions are a stable interface for other packages. The
`urOMT <https://github.com/cerr/urOMT>`_ package uses them to prepare its input:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Function
     - What it does
   * - :func:`~cerr.mri_metrics.dce_mri.getScanOrder`
     - Scan indices in acquisition order, optionally with the field the order
       came from.
   * - :func:`~cerr.mri_metrics.dce_mri.buildConcDict`
     - The parameters for converting signal to concentration (T10, r1, TR and
       flip angle), reading TR and flip angle from ``scanInfo`` unless given.
   * - :func:`~cerr.mri_metrics.dce_mri.normalizeToBaseline`
     - The ROI's curves normalised to the baseline, as RSE or concentration,
       with the uptake times, baseline and start of uptake.

Their parameters and return values stay backward compatible between pyCERR
releases: new parameters are added only as optional keywords at the end. The
names are listed in ``dce_mri.PUBLIC_API``, and a test checks the signatures.

Importing :mod:`cerr.mri_metrics.dce_mri` does not import
``matplotlib.pyplot``; only the plotting functions do, when called. So the
features can be computed on a server without choosing a matplotlib backend.

API reference
-------------

:doc:`/cerr.mri_metrics`.

References
----------

* Lee SH, et al. Correlation between tumor metabolism and semiquantitative
  perfusion MRI metrics in non-small cell lung cancer. *Int J Radiat Oncol
  Biol Phys* 2017;99(2):S83-S84.
* Heilmann M, et al. Determination of pharmacokinetic parameters in DCE MRI:
  consequence of nonlinearity between contrast agent concentration and signal
  intensity. *Invest Radiol* 2006;41(6):536-543.
