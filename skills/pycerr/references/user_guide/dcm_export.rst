Exporting to DICOM
==================

:mod:`cerr.dcm_export` writes ``planC`` objects as DICOM, so results made in
pyCERR (contours, computed doses, derived images, registrations) can be read
by treatment planning systems, PACS and other DICOM tools:

.. list-table::
   :header-rows: 1
   :widths: 26 24 50

   * - Object
     - Module
     - Writes
   * - Scan (CT, MR, PT, ...)
     - :mod:`~cerr.dcm_export.scan_iod`
     - An image series, one file per slice.
   * - Structures
     - :mod:`~cerr.dcm_export.rtstruct_iod`
     - An RTSTRUCT holding one or more structures.
   * - Dose
     - :mod:`~cerr.dcm_export.rtdose_iod`
     - A multi-frame RTDOSE.
   * - Beams (treatment plan)
     - :mod:`~cerr.dcm_export.rtplan_iod`
     - An RTPLAN.
   * - Deformable registration
     - :mod:`~cerr.dcm_export.reg_iod`
     - A Deformable Spatial Registration (REG) object.

Each module has a ``create`` function. The exported objects keep the patient,
study and frame of reference of the scan they belong to, so a scan, its
RTSTRUCT and its RTDOSE written together load back as one study.

For NIfTI export, see the ``saveNii`` methods on scans, structures and doses
(:doc:`planc`).

Minimal example
---------------

Write the phantom's CT and its GTV to a folder:

.. code-block:: python

   import os, tempfile
   from cerr import datasets
   from cerr import plan_container as pc
   from cerr.dcm_export import scan_iod, rtstruct_iod

   planC = pc.loadDcmDir(os.path.join(os.path.dirname(datasets.__file__),
                                      'radiomics_phantom_dicom', 'pat_1'))
   outDir = tempfile.mkdtemp()

   files = scan_iod.create(0, outDir, planC)                     # 60 CT slices
   rtstruct_iod.create([0], os.path.join(outDir, 'RS.dcm'), planC)

``scan_iod.create`` writes into an existing folder and returns the file paths.
The other ``create`` functions write one file to the path given and return
nothing.

Scans
-----

``scan_iod.create(scanNum, dirPath, planC)`` writes one file per slice. Pixel
values are converted back to DICOM storage. Slices of whole numbers that fit
in 16 bits, such as CT in HU, are stored exactly. Other slices, such as filter
responses, SUV or parametric maps, are scaled into 16 bits with a rescale slope
and intercept per slice, which keeps them to about 1/65 000 of the slice's
range.

A scan loaded from DICOM keeps its original study, series, frame of reference
and instance UIDs, so RTSTRUCTs and RTDOSEs that reference it stay valid. A
scan created in pyCERR, for example with ``importScanArray``, gets new series
and instance UIDs and shares the frame of reference of the scan it was
imported against.

Structures
----------

``rtstruct_iod.create(structNumV, filePath, planC)`` writes the listed
structures to one RTSTRUCT. All must be on the same scan; the RTSTRUCT
references that scan's slices, so keep it with that series. Contours are
written in DICOM patient coordinates, with each structure's name and colour.

Doses
-----

``rtdose_iod.create(doseNum, filePath, planC)`` writes a dose as a multi-frame
RTDOSE on its own grid. The series description defaults to the dose's name
(``fractionGroupID``). Set ``doseUnits`` (``'GRAYS'`` for Gy) on doses you
created, since it is written to the file. Here a dose is made from the GTV
and exported:

.. code-block:: python

   from scipy.ndimage import gaussian_filter
   from cerr.contour.rasterseg import getStrMask
   from cerr.dcm_export import rtdose_iod

   xV, yV, zV = planC.scan[0].getScanXYZVals()
   dose3M = 60 * gaussian_filter(getStrMask(0, planC).astype(float), 3)
   planC = pc.importDoseArray(dose3M, xV, yV, zV, planC, 0)
   doseNum = len(planC.dose) - 1
   planC.dose[doseNum].fractionGroupID = 'GTV boost'
   planC.dose[doseNum].doseUnits = 'GRAYS'
   rtdose_iod.create(doseNum, os.path.join(outDir, 'RD.dcm'), planC)

Doses computed in pyCERR (QIB, pyRadPlan, dose sums, maps imported as doses)
are exported in their scan's frame of reference.

Treatment plans
---------------

``rtplan_iod.create(planNum, filePath, planC)`` writes ``planC.beams[planNum]``,
a plan loaded from an RTPLAN, back to DICOM: beams, control points, beam
limiting devices, fraction groups and dose references. Its original SOP
instance UID is kept so RTDOSEs referencing the plan stay valid.

Registrations
-------------

``reg_iod.create(deformNum, filePath, planC, movScanNum=...)`` writes a
deformable registration from ``planC.deform`` as a Deformable Spatial
Registration object. The deform object must point to a deformation vector
field file (``deformOutFileType == 'vf'``), as produced by
:doc:`registration` or loaded with ``pc.loadNiiVf``. Optional ``preDefMatrix``
and ``postDefMatrix`` add rigid transforms before and after the deformation
(4x4 arrays or ITK ``.mat`` files; identity by default).

To export a vector-field file without a deform object, use
``reg_iod.createFromDVFFile(baseScanNum, movScanNum, dvfFile, filePath,
planC)``. The field must have three components in DICOM LPS millimetres.

pyCERR reads REG files back with ``pc.loadDcmReg(regFile, planC)``, which
``loadDcmDir`` calls for REG files it finds.

Series options
--------------

Every ``create`` takes an optional ``seriesOpts`` dictionary. The keys are
case-sensitive:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Key
     - Sets
   * - ``'seriesDescription'``
     - Series Description (0008,103E).
   * - ``'SeriesDate'``, ``'SeriesTime'``
     - Series Date and Time; the default is now.
   * - ``'StructureSetLabel'``
     - RTSTRUCT only: Structure Set Label (3006,0002).
   * - ``'ContentDescription'``, ``'ContentLabel'``
     - REG only: Content Description and Label.

.. code-block:: python

   rtstruct_iod.create([0], os.path.join(outDir, 'RS.dcm'), planC,
                       {'seriesDescription': 'GTV edited in pyCERR',
                        'StructureSetLabel': 'GTV'})

Checking an export
------------------

Loading the folder back is the simplest check. For the CT, GTV and dose
written above:

.. code-block:: python

   import numpy as np

   planC2 = pc.loadDcmDir(outDir)
   print(np.abs(planC2.scan[0].getScanArray() - planC.scan[0].getScanArray()).max())
   print(np.array_equal(getStrMask(0, planC2), getStrMask(0, planC)))
   print(np.abs(planC2.dose[0].doseArray - planC.dose[doseNum].doseArray).max())

.. code-block:: text

   0.0
   True
   6.98e-09

The CT values and the GTV mask come back unchanged, and the dose agrees to
within the precision of its storage. The reloaded dose's name comes from the
RTDOSE's own fields, not from ``fractionGroupID``.

API reference
-------------

:doc:`/cerr.dcm_export`.
