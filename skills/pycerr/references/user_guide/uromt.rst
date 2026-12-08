Tracer transport from DCE-MRI (urOMT)
=====================================

A dynamic contrast-enhanced MRI series shows where contrast agent is at each
time point, not how it got there. ``cerr.uromt`` estimates that movement: given
the longitudinal scans and an ROI, it solves for a velocity field that carries
the tracer from one time point to the next, plus a source/sink field for tracer
that appears or disappears (leaks in from vessels, washes out). From these it
computes speed, Péclet and flux maps and traces transport pathlines.

The method is **unbalanced regularized optimal mass transport (urOMT)**
(Chen, Benveniste and Tannenbaum, see `References`_). Between two
concentration images :math:`\rho_0` and :math:`\rho_1` it finds a velocity
:math:`v` and a relative source :math:`r` that minimize

.. math::

   \int_0^T\!\!\int \rho\,\lVert v\rVert^2
   + \alpha\,\chi\,\rho\,r^2 \;dx\,dt
   \;+\; \beta\,\lVert \rho(T) - \rho_1 \rVert^2

subject to the advection-diffusion-source equation

.. math::

   \partial_t \rho + \nabla\cdot(\rho v) = \sigma\,\Delta\rho + \chi\,\rho\,r,
   \qquad \rho(0) = \rho_0 .

The first term is the kinetic energy of the transport, the second penalizes
creating or removing tracer (weight ``alpha``), and the third asks the
transported density to match the next image (weight ``beta``). ``sigma`` is the
diffusion coefficient. :math:`\chi` restricts where the source may act (1
everywhere by default). A series of *N* scans gives *N - 1* intervals, solved
one after another.

Prerequisites
-------------

* **Two or more scans in** ``planC``, one per time point, on the **same grid**.
  Co-register them first if they are not (:doc:`registration`). The time order
  is read from the acquisition times, or you pass it with ``scanNumV``.
* **An ROI structure** on that grid. The solve runs on the ROI's bounding box,
  so a tight ROI keeps it fast.
* For conversion to contrast concentration (``normMethod='CC'``), the repetition
  time and flip angle, read from the DICOM header (``scanInfo.repetitionTime``,
  ``scanInfo.flipAngle``) or set with ``TR`` / ``FA``.
* Optional: a CUDA GPU with ``pip install "pycerr[gpu]"`` for large ROIs
  (see `Speed`_).

Minimal example
---------------

On a real DCE-MRI series this is all it takes:

.. code-block:: python

   from cerr.uromt import runUROMT

   idx = runUROMT(planC, structNum=roiNum)   # all scans, ordered by time
   run = planC.urOMT[idx]

:func:`cerr.uromt.runUROMT` runs the four parts below and appends the run to
``planC.urOMT``. It prints one line per part and one per finished interval, with
an ETA, because a full DCE run takes minutes on a GPU and longer on a CPU. Pass
``verbose=False`` to silence it.

The example below runs without patient data. It writes three time points of a
Gaussian blob that drifts by 3 voxels per frame along the columns onto the
phantom's scan grid, and asks urOMT to recover the motion.

.. code-block:: python

   import os
   import numpy as np
   from cerr import datasets
   from cerr import plan_container as pc
   from cerr.uromt import runUROMT

   planC = pc.loadDcmDir(os.path.join(os.path.dirname(datasets.__file__),
                                      'radiomics_phantom_dicom', 'pat_1'))
   xV, yV, zV = planC.scan[0].getScanXYZVals()
   nR, nC, nS = planC.scan[0].getScanSize()
   rr, cc, ss = np.meshgrid(np.arange(nR), np.arange(nC), np.arange(nS),
                            indexing='ij')
   c0 = np.array([nR / 2, nC / 2 - 6, nS / 2])
   for t in range(3):                      # blob moves +3 columns per frame
       c = c0 + [0, 3 * t, 0]
       vol = 100 + 400 * np.exp(-((rr - c[0]) ** 2 + (cc - c[1]) ** 2) / (2 * 4 ** 2)
                                - (ss - c[2]) ** 2 / (2 * 3 ** 2))
       planC = pc.importScanArray(vol, xV, yV, zV, 'MR', 0, planC)   # scans 1-3

   r0, k0, s0 = c0.astype(int)
   roi3M = np.zeros((nR, nC, nS), bool)
   roi3M[r0 - 10:r0 + 11, k0 - 10:k0 + 21, s0 - 6:s0 + 7] = True
   planC = pc.importStructureMask(roi3M, 1, 'roi', planC)
   roiNum = len(planC.structure) - 1

   idx = runUROMT(planC, structNum=roiNum, scanNumV=[1, 2, 3],
                  normMethod='none', baselineFrames=0,   # synthetic: use raw signal
                  smooth=0, nt=4, maxUiter=3, verbose=False)
   run = planC.urOMT[idx]

   Lag = run.UROMTLagrangian
   moveV = np.mean([p[-1] - p[0] for p in Lag['SL']], axis=0)
   print(len(Lag['SL']), 'pathlines; mean displacement (row, col, slice):',
         moveV.round(3))

.. code-block:: text

   8463 pathlines; mean displacement (row, col, slice): [ 0.001  0.135 -0.   ]

This takes about 2 seconds. The pathlines run along the columns, the direction
the blob moved, with no net motion along rows or slices. They are shorter than
the blob's 3-voxel shift because they average over the whole ROI, most of which
is flat background.

What a run contains
-------------------

Each element of ``planC.urOMT`` is a :class:`cerr.dataclasses.uromt.UROMT`:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Attribute
     - Contents
   * - ``UROMTSetup``
     - The settings used and the preprocessed frames and mask the solver saw.
   * - ``UROMTResult``
     - Solver output on the ROI grid: velocity ``u``, source ``r``, density
       ``rho``, objective values ``gamma``, plus ``n`` (grid size), ``bbox``
       (ROI box in the scan), ``spacing`` (mm) and ``frameScanNums``.
   * - ``UROMTEulerian``
     - Time-averaged maps from :func:`~cerr.uromt.analyze.runEULA`:
       ``speed`` (mean ``|v|``), ``rate`` (mean ``r``), ``peclet``, and the
       flux vector ``flux`` (``rho * v_eff``). Maps are flattened over the ROI
       grid; ``speed3``, ``rate3`` and ``peclet3`` are the 3-D versions.
   * - ``UROMTLagrangian``
     - Pathlines from :func:`~cerr.uromt.analyze.runGLAD`: ``SL`` (one
       ``(steps, 3)`` array per seed, ROI voxel coordinates row, col, slice),
       net displacement ``disp`` (mm) and ``displen``, and every quantity in
       :data:`cerr.uromt.analyze.QUANTITIES` sampled along each path.
   * - ``UROMTUID``
     - Unique identifier of the run.

The quantities, in the units the plots use (*t* is urOMT time):

* **speed** ``|v|`` (mm/t) and **effective speed** ``|v_eff|`` (mm/t), where
  ``v_eff = v - sigma * grad(log rho)`` is advection minus diffusive drift, the
  velocity tracer actually moves with. Pathlines follow ``v_eff``.
* **rate** ``r`` (1/t): positive where tracer is created, negative where it is
  removed.
* **Péclet** ``|v| / |sigma * grad(log rho)|``: above 1, advection dominates;
  below 1, diffusion does.
* **flux** ``rho * v_eff``: how much tracer moves. Its magnitude has no
  direction; :func:`~cerr.uromt.analyze.intervalSurfaceFlux` splits the flux
  through the ROI surface into influx and outflux.

Per-interval maps
-----------------

``UROMTEulerian`` averages over the whole series. To see each interval on its
own, for example uptake versus washout, call
:func:`~cerr.uromt.analyze.runEULAIntervals` on the stored result. It returns
lists with one map per interval:

.. code-block:: python

   from cerr.uromt.analyze import runEULAIntervals, intervalSurfaceFlux

   EulIv = runEULAIntervals(run.UROMTResult)
   sf = intervalSurfaceFlux(EulIv)
   for k, (inF, outF) in enumerate(zip(sf['influx'], sf['outflux'])):
       print(f'interval {k + 1}: influx {inF:.3g}, outflux {outF:.3g}')

``intervalSurfaceFlux`` uses the run's ROI mask, which is the dilated mask when
``mask_dilate`` is set. Pass ``mask=`` with the undilated structure mask (on the
ROI grid) to measure the flux through the drawn contour itself.

Pathline options
----------------

``runUROMT`` traces pathlines with the defaults. To retrace with other options,
call :func:`~cerr.uromt.analyze.runGLAD` on the stored result; the solve is not
repeated:

.. code-block:: python

   from cerr.uromt.analyze import runGLAD

   Lag = runGLAD(run.UROMTResult, spfs=2, direction=-1.0)

``spfs``
    Seed every ``spfs``-th ROI voxel per axis (default 1, every voxel). 2 keeps
    one seed in 8.
``direction``
    ``+1`` follows the flow; ``-1`` traces it backwards, to find where tracer
    came from.
``seedMask``
    Where to seed, on the ROI grid. The default is the run's mask, which is the
    dilated mask when ``mask_dilate`` is set, so some paths then start outside
    the drawn contour. Pass the undilated mask to keep them inside.
``slTolVox``
    Drop paths whose net displacement is below this many voxels (default 0,
    keep all). Real transport is often under a voxel, so raising this discards
    most paths and biases summary values toward the fast ones. Use it only to
    declutter a picture.
``minSpeed``, ``maxSeeds``, ``nEuler``, ``quantities``
    Stop speed, a cap on the number of seeds, integration sub-steps, and which
    quantities to sample along the paths.

Viewing the results
-------------------

**Desktop viewer.** **Tools → urOMT (fluid transport on longitudinal
scans)…** runs the pipeline on the loaded ``planC`` with a settings dialog and
a progress bar. It also lists the runs already on ``planC.urOMT``. A run can be
shown over the scan as a speed, rate or Péclet colourwash, velocity or flux
arrows, or pathlines, and the 3-D view renders the same overlays. Moving the
time-point slider switches the maps and arrows to the matching interval. The
viewer needs at least two scans and a structure.

From a script, the viewer object's ``set_uromt_overlay`` does the same, and
``clear_uromt_overlay`` removes it:

.. code-block:: python

   from cerr.viewer.pycerr_gui import show

   v = show(planC)
   v.set_uromt_overlay(idx, view='pathlines', colorBy='effSpeed')

``view`` is ``'speed'``, ``'rate'``, ``'peclet'``, ``'velocity'``, ``'flux'``
or ``'pathlines'``. ``colorBy`` picks the quantity that colours arrows and
pathlines. ``lengthScale`` lengthens arrows and paths for display only; real
displacements are often below a voxel.

**matplotlib.** :func:`cerr.uromt.viz.drawUROMTSlice` draws one view onto a
figure, and :func:`cerr.uromt.viz.drawUROMT3D` draws a 3-D one:

.. code-block:: python

   import matplotlib.pyplot as plt
   from cerr.uromt.viz import drawUROMTSlice

   fig = plt.figure(figsize=(6, 5))
   drawUROMTSlice(fig, run.UROMTResult, run.UROMTEulerian, run.UROMTLagrangian,
                  view='pathlines')
   fig.savefig('uromt_pathlines.png')

**On the scan grid.** The maps live on the ROI's bounding box.
:func:`cerr.uromt.viz.eulerianMapToScan` places one back on the full scan, for
use with other pyCERR tools:

.. code-block:: python

   from cerr.uromt.viz import eulerianMapToScan

   speed3M = eulerianMapToScan(run.UROMTEulerian, 'speed', planC=planC, scanNum=1)

Exporting to NIfTI
------------------

:func:`cerr.uromt.export.saveEulerianMapsNii` writes each per-interval map as a
NIfTI file with the scan's geometry, plus the surface-flux maps and a CSV of
influx and outflux per interval. It takes the output of ``runEULAIntervals``:

.. code-block:: python

   from cerr.uromt.export import saveEulerianMapsNii

   files = saveEulerianMapsNii(EulIv, planC, scanNum=1, outDir='uromt_out')
   # uromt_speed_t01.nii.gz, uromt_effSpeed_t01.nii.gz, uromt_peclet_t01.nii.gz,
   # uromt_fluxmag_t01.nii.gz, ..., uromt_surfflux_t01.nii.gz, uromt_surface_flux.csv

:func:`cerr.uromt.export.saveVectorFieldNii` writes a velocity or flux field as
a 3-component NIfTI.

Settings
--------

Model settings come from a JSON file; the bundled one is
``cerr/uromt/settings/uromt_model_settings.json``, and its ``_field_doc``
section describes every key. Pass your own file with ``settingsFile=``, or
override single keys as keyword arguments:

.. code-block:: python

   idx = runUROMT(planC, structNum=roiNum, nt=6, maxUiter=4, useGPU='yes')

Scan geometry, voxel spacing and the ROI always come from ``planC`` and are not
settings. The keys most often changed:

**Model**

.. list-table::
   :header-rows: 1
   :widths: 20 12 68

   * - Key
     - Default
     - Meaning
   * - ``sigma``
     - 0.002
     - Diffusion coefficient.
   * - ``alpha``
     - 9000
     - Weight on the source term. Larger values explain changes by movement
       rather than by creating or removing tracer.
   * - ``beta``
     - 5000
     - Weight on matching the next image.
   * - ``nt``, ``dt``
     - 10, 0.4
     - Time sub-steps per interval and their size.
   * - ``chiStructNum``
     - ``null``
     - Structure that limits where the source may act. ``null`` allows it
       anywhere in the ROI.
   * - ``eta``
     - 0
     - Optional smoothness penalty on the velocity (a pyCERR addition). 0 leaves
       the model above unchanged; raise it only if you want a smoother field
       for display.

**Optimizer**

.. list-table::
   :header-rows: 1
   :widths: 20 12 68

   * - Key
     - Default
     - Meaning
   * - ``solver``
     - ``"gn"``
     - Gauss-Newton (``"gn"``) or L-BFGS-B (``"lbfgs"``, CPU only).
   * - ``maxUiter``
     - 6
     - Gauss-Newton steps per interval. The small number is deliberate: stopping
       early regularizes the velocity.
   * - ``warm_start``
     - 0
     - 0 starts each interval from rest. 1 starts from the previous interval's
       answer, which makes later intervals converge further than earlier ones,
       so velocity grows along the series. Leave it at 0.
   * - ``niter_pcg``, ``gnCgTol``
     - 60, 0.01
     - Limit and tolerance of the inner conjugate-gradient solve.

**Preprocessing**

.. list-table::
   :header-rows: 1
   :widths: 20 12 68

   * - Key
     - Default
     - Meaning
   * - ``normMethod``
     - ``"RSE"``
     - ``"CC"`` converts signal to contrast concentration (needs TR, flip angle,
       ``T10`` and ``r1``), ``"RSE"`` uses relative enhancement S(t)/S0,
       ``"none"`` the raw signal.
   * - ``baselineFrames``
     - 1
     - S0 is the mean of the first *N* time points. These still take part in the
       transport.
   * - ``T10``, ``r1``, ``TR``, ``FA``
     - 2.1, 3.9, header, header
     - Pre-contrast T1 (s), relaxivity, repetition time (s) and flip angle
       (degrees) for ``"CC"``.
   * - ``concScale``, ``highValueThreshold``, ``outputClip``
     - 1, off, off
     - Scale the concentration, replace isolated spikes above a threshold by
       their local mean, and clip the result. Threshold and clip are in the
       scaled units.
   * - ``smooth``, ``smooth_method``
     - 1, ``"affine"``
     - Edge-preserving smoothing of each frame; ``smooth`` is the total
       evolution time, 0 turns it off.
   * - ``time``
     - all
     - ``first_time``, ``last_time`` and ``time_jump`` select a subset of the
       ordered scans.

**ROI and output**

.. list-table::
   :header-rows: 1
   :widths: 20 12 68

   * - Key
     - Default
     - Meaning
   * - ``bbox_pad``
     - 0
     - Grow the ROI box: a number pads rows and columns, ``[r, c, s]`` pads
       each axis.
   * - ``mask_dilate``
     - 0
     - Grow the ROI mask by this many voxels for the reported maps and pathline
       seeds. The solve domain does not change.
   * - ``peclet_floor``
     - 0.1
     - Floor on the Péclet denominator, as a fraction of the ROI-median
       diffusive speed, to stop spikes in smooth regions. It lowers Péclet,
       most in high-Péclet voxels; use 0.01 or 0 when the values themselves
       matter.

Speed
-----

The cost is set by the ROI box size and the number of intervals.

* ``numThreads`` (default 0 = up to 6 threads). The solver is memory-bandwidth
  bound, so more threads than that is usually slower. Results do not depend on
  the thread count.
* ``fft_pad`` (default 1) grows the box to a size the FFT handles quickly; on
  the main cost this can be over twice as fast. This moves the box edge, so results change slightly; set 0
  for the tight box.
* ``useGPU='yes'`` runs the solve on a CUDA GPU via cupy, with results matching
  the CPU to about 1e-9. The gain grows with ROI size: about 3.5x at 84k voxels
  and 13x at 622k. Without cupy or a device it warns and uses the CPU.

Running the parts separately
----------------------------

``runUROMT`` chains four functions, which can be called on their own, for
example to inspect the preprocessed frames before a long solve:

.. code-block:: python

   from cerr.uromt import buildConfig, prepareData
   from cerr.uromt.solver import solveUROMT
   from cerr.uromt.analyze import runEULA, runGLAD
   from cerr.dataclasses.uromt import buildFromConfig, saveUROMTToPlan

   cfg = buildConfig([1, 2, 3], roiNum, None, nt=4)   # scans, ROI, settings file
   cfg = prepareData(cfg, planC)     # Part 1: cfg.vol (frames), cfg.mask
   result = solveUROMT(cfg)          # Part 2: velocity and source
   Eul = runEULA(result)             # Part 3: Eulerian maps
   Lag = runGLAD(result)             # Part 4: pathlines
   idx = saveUROMTToPlan(planC, buildFromConfig(cfg, result, Eul, Lag))

API reference
-------------

:doc:`/cerr.uromt` and :mod:`cerr.dataclasses.uromt`.

References
----------

* Chen X, Benveniste H, Tannenbaum AR. Unbalanced regularized optimal mass
  transport with applications to fluid flows in the brain. *Scientific
  Reports* 2024;14:1111. https://doi.org/10.1038/s41598-023-50874-y
* Reference implementation: https://github.com/xinan-nancy-chen/urOMT
