IMRT dose calculation and lattice planning (IMRTP)
==================================================

``cerr.imrtp`` computes photon dose from beamlets (pencil beams) on a
``planC`` CT. It contains:

* the **IMRT problem** model: beams, the structures dose is computed in
  ("goals"), and calculation parameters, stored on ``planC.im``;
* the **QIB** pencil-beam dose engine, a port of CERR's Quadrant Infinite Beam
  algorithm with Ahnesjö kernels for 6 and 18 MV photons;
* the **IMRTP GUI** for setting up beams and computing dose interactively;
* **lattice (spatially fractionated) radiotherapy**: peak and valley
  structures inside a target, and boost optimization;
* **bridges** to the open-source planning systems pyRadPlan and PortPy for
  fluence optimization.

.. warning::

   This is research code. The QIB engine has not been clinically validated;
   do not use it for clinical decisions.

Prerequisites
-------------

* A ``planC`` with a CT scan (Hounsfield units; water is 0 HU) and the target
  and other structures on it.
* For an RTPLAN's beam geometry, the RTPLAN loaded with the CT
  (``planC.beams``).
* Optional: ``pip install pyRadPlan==0.9.0`` for the pyRadPlan bridge. Its 0.10
  releases changed the optimizer's return type and are not supported yet.
  ``pip install portpy`` for the PortPy bridge and the QIB lattice engine.
* The GUI needs ``pip install "pycerr[viewer]"``.

Minimal example
---------------

Five equally spaced 6 MV beams onto the phantom's GTV, with dose computed in
the GTV:

.. code-block:: python

   import os
   from cerr import datasets
   from cerr import plan_container as pc
   from cerr.imrtp import initIMRTProblem, addGoal, addEquispacedBeams
   from cerr.imrtp.dosecalc import recalcDose

   planC = pc.loadDcmDir(os.path.join(os.path.dirname(datasets.__file__),
                                      'radiomics_phantom_dicom', 'pat_1'))

   im = initIMRTProblem(planC)
   goal = addGoal(im, 0, planC)          # structure 0, the GTV
   goal.isTarget = 'yes'                 # beamlets are aimed at targets
   addEquispacedBeams(im, 5, 0.0, planC) # gantry 0, 72, 144, 216, 288
   for beam in im.beams:
       beam.beamEnergy = 6               # 6 or 18 MV; the default is 18

   doseNum, dose3M, im = recalcDose(planC, im, structNumsV=[0],
                                    sampleRateV=[2], imrtpName='QIB 5 beams')

This takes a few seconds. The dose is appended to ``planC.dose`` under the name
``imrtpName``, and the problem, including its beamlets, to ``planC.im``.

Two things to know about the result:

* **Dose is computed only inside the structures in** ``structNumsV`` (here the
  GTV) and is 0 elsewhere. Add a body outline to see dose in the rest of the
  patient; see `Where dose is computed`_.
* **Every beamlet has weight 1**, so the dose is relative. Scale it to a
  prescription; see `Scaling to a prescription`_.

The IMRT problem
----------------

``initIMRTProblem`` returns an :class:`~cerr.imrtp.imrtp_problem.IMRTProblem`
tied to the first scan. It has three parts.

**Beams** (``im.beams``, :class:`~cerr.imrtp.imrtp_problem.IMBeam`).
``addEquispacedBeams(im, n, startAngle, planC)`` adds *n* beams; set fields on
each beam to change them:

.. list-table::
   :header-rows: 1
   :widths: 24 14 62

   * - Field
     - Default
     - Meaning
   * - ``gantryAngle``, ``couchAngle``, ``collimatorAngle``
     - 0
     - Degrees, IEC convention (gantry 0 = beam from anterior).
   * - ``beamEnergy``
     - 18
     - MV. Only 6 and 18 have kernels; other values raise an error.
   * - ``isocenter``
     - target centre
     - ``Isocenter(x, y, z)`` in pyCERR cm coordinates. Any coordinate may be
       ``'COM'``, the centre of mass of the targets.
   * - ``isodistance``
     - 100
     - Source-axis distance, cm.
   * - ``beamletDelta_x``, ``beamletDelta_y``
     - 1.0
     - Beamlet width at the isocenter, cm.
   * - ``sigma_100``
     - 0.4
     - Gaussian source size at 100 cm, cm.

**Goals** (``im.goals``, :class:`~cerr.imrtp.imrtp_problem.IMGoal`). One per
structure, added with ``addGoal(im, structIndex, planC)``. Set ``isTarget =
'yes'`` on the targets: beamlets are placed where the beam sees a target, plus
``PBMargin`` cm around it. ``xySampleRate`` is the in-plane sampling of that
structure (see below).

**Parameters** (``im.params``, :class:`~cerr.imrtp.imrtp_problem.IMParams`):

.. list-table::
   :header-rows: 1
   :widths: 24 24 52

   * - Field
     - Default
     - Meaning
   * - ``algorithm``
     - ``'QIB'``
     - Dose engine; see `Dose engines`_.
   * - ``DoseTerm``
     - ``'GaussPrimary+scatter'``
     - Kernel parts: ``'primary'``, ``'scatter'``, ``'nogauss+scatter'``,
       ``'GaussPrimary'`` or ``'GaussPrimary+scatter'``.
   * - ``ScatterMethod``, ``Scatter``
     - ``'exponential'``
     - How low-dose scatter in each beamlet is thinned to save memory:
       ``'exponential'``, ``'random'`` or ``'threshold'``, with the threshold
       in ``Scatter.Threshold`` (a fraction of the beamlet maximum).
   * - ``numCTSamplePts``
     - 300
     - Samples along each ray for the radiological depth.

Where dose is computed
----------------------

QIB computes dose only at sample points inside the structures in
``structNumsV``. ``sampleRateV`` gives each structure's in-plane sampling, a
power of 2: 2 uses every second voxel in each direction, 8 every eighth. The
structure surface is always sampled, and voxels between samples take the
nearest sample's dose. Use a fine rate for targets and organs at risk and a
coarse one for the body:

.. code-block:: python

   from cerr.utils import mask as maskUtils

   body3M = maskUtils.getPatientOutline(planC.scan[0].getScanArray(),
                                        outThreshold=-400)
   planC = pc.importStructureMask(body3M, 0, 'Body', planC)
   bodyNum = len(planC.structure) - 1

   im = initIMRTProblem(planC)
   addGoal(im, 0, planC).isTarget = 'yes'
   addEquispacedBeams(im, 5, 0.0, planC)
   for beam in im.beams:
       beam.beamEnergy = 6
   doseNum, dose3M, im = recalcDose(planC, im, structNumsV=[0, bodyNum],
                                    sampleRateV=[2, 8],
                                    imrtpName='QIB 5 beams + body')

The GTV dose is the same as in the minimal example; the body adds a few
seconds.

Scaling to a prescription
-------------------------

To scale the dose so the target receives a prescription, use the DVH
functions (:doc:`dvh`) and multiply the stored array:

.. code-block:: python

   from cerr import dvh

   dosesV, volsV, _ = dvh.getDVH(0, doseNum, planC)
   binsV, histV = dvh.doseHist(dosesV, volsV, 0.05)
   planC.dose[doseNum].doseArray *= 60.0 / dvh.meanDose(binsV, histV)  # 60 Gy mean

When the plan already has a clinical dose, ``recalcDose`` can do this itself:
``ptvStructNum=`` and ``clinicDoseNum=`` scale the new dose so its
``scaleMetric`` (``'meanDose'``, or ``'Dx'`` with ``dxPercent``) in the target
matches the clinical one.

Weighted beamlets
-----------------

``beamletWeightsV`` gives one weight per beamlet, beam by beam, for example
from an optimizer or a leaf sequence. The beamlet layout is on each beam after
a run: ``beam.RTOGPBVectorsM`` has one row per beamlet, and
:func:`cerr.imrtp.dosecalc.getIMDose` recombines the stored beamlets with new
weights without recomputing them.

From an RTPLAN
--------------

With a CT, RTSTRUCT and RTPLAN loaded,
:func:`~cerr.imrtp.dosecalc.rtplan.imFromRTPlan` builds the problem from the
plan's treatment beams. Gantry, couch and collimator angles, energy and
isocenter come from each beam's first control point, and energies map to the
nearest QIB kernel (6 or 18 MV):

.. code-block:: python

   from cerr.imrtp.dosecalc.rtplan import imFromRTPlan

   im = imFromRTPlan(planC, beamsNum=0, targetStructNum=ptvNum,
                     structNumsV=[oarNum], sampleRateV=[2])
   doseNum, dose3M, im = recalcDose(planC, im)

``recalcDose`` then computes dose in the problem's goals. Pass
``ptvStructNum=ptvNum, clinicDoseNum=0`` to scale the result to the plan's own
RTDOSE for comparison.

The IMRTP GUI
-------------

**Tools → IMRTP (beamlet dose calculation)…** in the desktop viewer, or
``IMRTPGui(planC)`` from a script, opens a window for the same steps: add and
drag beams on a CT preview, mark targets and sample rates, set beam and dose
parameters, and press *Go*. Computed sets are kept on ``planC.im`` and can be
browsed, renamed and recomputed. Editing the geometry after a calculation marks
the beamlets stale (the window title says so) until the next *Go*.

.. code-block:: python

   from cerr.imrtp import IMRTPGui

   IMRTPGui(planC)                  # blocks until the window closes

Dose engines
------------

``im.params.algorithm`` picks the engine from a registry:

* ``'QIB'``: the photon pencil-beam engine above.
* ``'DPM'`` and ``'VMC++'``: Monte Carlo placeholders that raise
  ``NotImplementedError``.
* ``'PB-Demo'``: a geometric divergent-beam engine for testing the workflow
  only. It is not a dose calculation.

Add your own with :func:`~cerr.imrtp.registerEngine`. An engine takes the
problem, ``planC`` and a progress callback, and returns dose on the scan grid;
:func:`~cerr.imrtp.runIMRTP` and :func:`~cerr.imrtp.doseToPlanC` then compute
and store it:

.. code-block:: python

   from cerr.imrtp import registerEngine, runIMRTP, doseToPlanC

   def myEngine(im, planC, statusCallback):
       ...                          # return dose3M, rows x cols x slices
   registerEngine('MyEngine', myEngine)

   im.params.algorithm = 'MyEngine'
   doseNum = doseToPlanC(runIMRTP(im, planC), im, planC)

Lattice radiotherapy
--------------------

Lattice radiotherapy (LRT) boosts a regular array of small spheres
("vertices" or peaks) inside a large tumour while the tissue between them (the
valley) gets a lower dose. :func:`cerr.imrtp.lattice.createLattice` places the
spheres inside a target and adds them as structures:

.. code-block:: python

   import cerr.imrtp.lattice as lat

   planC, verticesXYZ = lat.createLattice(
       planC, 0,                    # target structure
       sphereDiameter=10.0,         # mm
       latticeSpacing=20.0,         # mm, centre to centre
       latticeType='bcc',           # 'sc' simple cubic, 'bcc' body-centred
       innerMargin=5.0,             # mm, sphere centres inset from the surface
       addValley=True)
   peakNum, valleyNum = len(planC.structure) - 2, len(planC.structure) - 1
   print(len(verticesXYZ), planC.structure[peakNum].structureName,
         planC.structure[valleyNum].structureName)

.. code-block:: text

   56 GTV-1_lattice_peaks GTV-1_lattice_valley

Lengths are in mm by default (``units='cm'`` to use pyCERR's grid units). By
default only spheres that fit inside the target, inset by ``innerMargin``, are
kept. Other options add one structure per sphere (``addIndividualSpheres``), a
thin ring around each sphere to steepen the fall-off (``addAvoidanceRing``,
``ringThickness``), and a second interleaved lattice of low-dose valley spheres
(``addValleyLattice``).

:func:`cerr.imrtp.lattice.optimizeLatticeBoost` then optimizes beamlet weights
to drive the peaks to ``peakDose`` while keeping the valley below
``valleyMaxDose`` (default 30 % of the peak dose), and adds the dose to
``planC.dose``. Choose the engine:

* ``engine='pyradplan'`` (default): pyRadPlan's pencil-beam dose and
  optimizer.
* ``engine='qib'``: pyCERR's QIB beamlets, optimized with PortPy. Pass the
  body outline as ``bodyStructNum`` so PortPy's dataset includes it.

.. code-block:: python

   w, doseNum, planC = lat.optimizeLatticeBoost(
       planC, peakNum, valleyStructNum=valleyNum,
       gantryAngles=(0.0, 72.0, 144.0, 216.0, 288.0),
       peakDose=15.0, bixelWidth=8.0,
       doseGridResolution={'x': 4.0, 'y': 4.0, 'z': 4.0})   # mm

On the phantom this takes about 12 seconds with pyRadPlan; the peaks average
about 12 Gy and the valley about 8 Gy. The same call with
``engine='qib', bodyStructNum=bodyNum`` takes a few minutes.
:func:`~cerr.imrtp.lattice.latticeBoostObjectives` returns the objectives used,
to adjust priorities or add organ-at-risk limits (``oarObjectives={structNum:
maxDoseGy}``).

pyRadPlan and PortPy
--------------------

The two bridges convert ``planC`` to and from these planning systems, so their
dose engines and optimizers can be used on pyCERR data.

**pyRadPlan** (:mod:`cerr.imrtp.pyradplan_bridge`): ``planFromPlanC`` converts
the CT, structures with their objectives, and beam geometry (from
``planC.beams`` or explicit angles); ``calcDoseInfluence`` computes the beamlet
dose matrix; ``optimizeAndImportDose`` optimizes and adds the dose to
``planC.dose``:

.. code-block:: python

   from cerr.imrtp import pyradplan_bridge as prb

   objectives = {0: [prb.squaredDeviation(10.0)]}       # 10 Gy to the GTV
   ct, cst, pln = prb.planFromPlanC(
       planC, objectives=objectives, structNums=[0], targetStructNums=[0],
       gantryAngles=[0.0, 72.0, 144.0, 216.0, 288.0],
       isoCenter=prb.targetCentroidMm(planC, [0]), bixelWidth=5.0)
   stf, dij = prb.calcDoseInfluence(ct, cst, pln)
   w, doseNum, planC = prb.optimizeAndImportDose(planC, ct, cst, stf, dij, pln)

Objectives are ``squaredDeviation``, ``squaredOverdosing``,
``squaredUnderdosing`` and ``meanDose``. With an RTPLAN loaded,
``calcBeamletDoseAndImport`` does the whole chain from the plan's beams.

**PortPy** (:mod:`cerr.imrtp.portpy_bridge`) writes a PortPy patient dataset
from ``planC``, with the beamlet matrix taken from pyCERR's QIB beamlets
(``writePortpyFromQIB``) or a pyRadPlan run (``writePortpyFromPyRadPlan``).
``optimizeAndImport`` optimizes it with PortPy and adds the dose to
``planC.dose``.

API reference
-------------

:doc:`/cerr.imrtp`.

References
----------

* Ahnesjö A, Saxner M, Trepp A. A pencil beam model for photon dose
  calculation. *Med Phys* 1992;19:263-273.
* Wu X, Perez NC, Zheng Y, et al. The technical and clinical implementation of
  LATTICE radiation therapy (LRT). *Radiat Res* 2020;194:737-746.
* pyRadPlan: https://github.com/e0404/pyRadPlan
* PortPy: https://github.com/PortPy-Project/PortPy
