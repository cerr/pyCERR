Texture filters
===============

A texture filter turns a scan into a response map: a new image whose value at
each voxel describes the local texture, such as edges, blobs, ripples or a
particular frequency band. Response maps can be viewed, exported, and used to
compute radiomics features. pyCERR implements the filters of IBSI chapter 2
(Image Biomarker Standardisation Initiative) and is tested against its
reference responses.

For scalar features computed from the original image, see :doc:`radiomics`.

Prerequisites
-------------

A ``planC`` with a scan and, for most uses, a structure that defines the
region of interest. The examples use the bundled lung phantom and its GTV.

Minimal example
---------------

.. code-block:: python

   import os
   from cerr import datasets
   from cerr.radiomics import texture_utils

   filterFile = os.path.join(os.path.dirname(datasets.__file__),
                             'convolutional_filter_settings', 'LoG_filter.json')
   planC = texture_utils.generateTextureMapFromPlanC(planC, scanNum, structNum, filterFile)
   texScanNum = len(planC.scan) - 1

The response map is added to ``planC.scan``, cropped to the structure plus
the margin given in the settings file.

Filters
-------

.. figure:: ../_static/img/texture_filter_gallery.png
   :alt: A cropped CT slice and seven filter response maps.
   :width: 100%

   The phantom CT around the GTV (cyan) and seven filter responses, computed
   with the parameters listed below.

Each filter is named in the ``imageType`` section of a settings file, with
its parameters. The table gives the parameters used for the figure.

.. list-table::
   :header-rows: 1
   :widths: 26 40 34

   * - ``imageType``
     - Parameters (figure values)
     - Responds to
   * - ``Mean``
     - ``"KernelSize": [5, 5, 5]``
     - Local average; a smoothed image. ``[5, 5]`` or ``[5, 5, 0]`` filters
       each slice in 2D. ``"Absolute": "yes"`` averages absolute
       values.
   * - ``Sobel``
     - none
     - In-plane gradient, slice by slice. Returns two maps, ``SobelMag``
       (magnitude) and ``SobelDir`` (direction, radians). Not part of IBSI-2.
   * - ``LoG``
     - ``"Sigma_mm": [3, 3, 3], "CutOff_mm": [12, 12, 12]``
     - Blobs and edges at the scale ``Sigma_mm`` (Laplacian of Gaussian).
       ``CutOff_mm`` sets the kernel extent, usually 4 σ. Both are given per
       axis, in mm.
   * - ``Laws``
     - ``"Direction": "3d", "Type": "E5L5S5", "Normalize": "yes"``
     - Laws' kernels: one 1D kernel per axis, chosen from L (level), E (edge),
       S (spot), W (wave) and R (ripple), of length 3 or 5. ``Type`` names
       the kernel: 6 characters in 3D (``"E5L5S5"``), 4 in 2D (``"E5L5"``,
       with ``"Direction": "2d"``). ``"Normalize": "yes"`` scales each 1D
       kernel to unit length, as IBSI specifies. ``"3"``, ``"5"`` or
       ``"all"`` instead of a name returns every kernel of that length, one
       map each.
   * - ``LawsEnergy``, ``RotationInvariantLawsEnergy``
     - Laws parameters plus ``"EnergyKernelSize": [7, 7, 7]``,
       ``"EnergyPadMethod"``, ``"EnergyPadSize"``
     - Local energy (mean absolute response) of a Laws filter over
       ``EnergyKernelSize`` voxels; the response is padded with
       ``EnergyPadMethod`` (a ``padding`` method) by ``EnergyPadSize`` first.
   * - ``Gabor``, ``Gabor3d``
     - ``"Sigma_mm": 2.1, "Wavlength_mm": 1.4, "SpatialAspectRatio": 1.5,
       "Orientation": [60, ..., 360], "OrientationAggregation": "average"``
     - Periodic patterns of a given wavelength and orientation, in the axial
       plane; the map is the modulus of the response. ``Orientation`` is in
       degrees; ``OrientationAggregation`` (``"average"``, ``"max"`` or
       ``"std"``) pools them, and without it there is one map per
       orientation. ``"Radius_mm"`` sets the kernel's half-size in mm; by
       default the kernel spans the slice.
       ``Gabor3d`` also filters the sagittal and coronal planes and pools
       the planes with ``"PlaneAggregation"`` (``"average"``, ``"max"`` or
       ``"std"``).
   * - ``Wavelets``
     - ``"Wavelets": "db", "Index": "2", "Direction": "LHL", "Level": 1``
     - One sub-band of an undecimated wavelet transform: low (L) or high (H)
       pass along each axis. ``Wavelets`` is the family (``haar``, ``db``,
       ``sym``, ``coif``, ``bior``, ``rbio``) and ``Index`` its order
       (``"2"`` gives ``db2``; none for ``haar``). Three letters in
       ``Direction`` filter in 3D, two (``"HL"``) each slice in 2D, and
       ``"All"`` returns every sub-band. ``"Level"`` sets the decomposition
       level; each level doubles the scale.
   * - ``RotationInvariant…``
     - The base filter's parameters plus
       ``"RotationInvariance": {"Dim": "3D", "AggregationMethod": "max"}``
     - The response pooled over rotations of the image: 4 in-plane rotations
       with ``"Dim": "2D"``; with ``"3D"``, 24 rotations for Laws and 8 for
       wavelets. ``AggregationMethod`` is ``"avg"``, ``"max"`` or ``"std"``.
       Available for Laws, Laws energy and wavelets.
   * - ``HaralickCooccurance``
     - ``"Type": "all", "Directionality": 2, "NumLevels": 32,
       "PatchSize": [2, 2, 0]``
     - Haralick features of the grey level co-occurrence matrix in a patch
       around each voxel. Returns one map per feature. Not part of IBSI-2;
       see `Patch-wise Haralick maps`_.

.. note::

   ``Wavlength_mm`` is spelled as shown in settings files.

Padding
~~~~~~~

Filters need values beyond the edge of the region. The ``settings.padding``
block sets how the scan is extended before filtering and how far:

.. code-block:: json

   "settings": {"padding": {"method": "mirror", "size": [6, 6, 6]}}

``method`` is ``padzeros``, ``nearest``, ``periodic``, ``mirror`` or
``expand`` (use real neighbouring voxels where the scan has them). ``size`` is
in voxels, ``[rows, cols, slices]``; two values pad rows and columns only.
``"cropToMask": "yes"`` inside the block crops to the structure before
padding, and ``"method": "none"`` pads nothing. Without a
``padding`` block, ``cropToMask`` crops to the structure plus a margin, as in
the sample files.

The other preprocessing settings, such as ``resample`` and ``cropToMask``,
apply to response maps as they do to features; the :doc:`radiomics` guide
lists every key under "The settings file".

Settings files to start from
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``cerr/datasets/convolutional_filter_settings``: mean, LoG, rotation-invariant
  Laws energy and Gabor examples.
* ``cerr/datasets/radiomics_settings/ibsi_settings/ibsi2_phase_1``: one file
  per IBSI-2 test case, covering every filter, padding method and 2D/3D
  variant. These are the configurations pyCERR is validated with.

Filtering arrays directly
-------------------------

To filter a NumPy array without a ``planC``, call
:func:`~cerr.radiomics.texture_utils.processImage` with the filter name and
a parameter dictionary. Filters defined in millimetres need the voxel size:

.. code-block:: python

   import numpy as np
   from cerr.contour import rasterseg as rs
   from cerr.radiomics import texture_utils

   scan3M = planC.scan[scanNum].getScanArray().astype(float)
   mask3M = rs.getStrMask(structNum, planC)
   voxelSizeMm = planC.scan[scanNum].getScanSpacing() * 10      # cm -> mm

   paramS = {'Sigma_mm': [3, 3, 3], 'CutOff_mm': [12, 12, 12],
             'VoxelSize_mm': voxelSizeMm}
   outS = texture_utils.processImage('LoG', scan3M, mask3M, paramS)
   log3M = outS['LoG']

``processImage`` returns a dictionary because some filters produce several
maps. The keys for the figure were ``mean``, ``LoG``, ``E5L5S5``,
``E5L5S5_Energy``, ``gabor_60_120_180_240_300_360_average``, ``db2_LHL`` and
``coif1_HHL_avg``. :func:`~cerr.radiomics.texture_utils.loadSettingsFromFile`
reads a settings file into the same parameter dictionaries and adds the
voxel size from a scan.

The lower-level filters are in :mod:`cerr.radiomics.texture_filters`, for
example :func:`~cerr.radiomics.texture_filters.LoGFilter` and
:func:`~cerr.radiomics.texture_filters.getLawsMasks`.

Patch-wise Haralick maps
------------------------

The ``HaralickCooccurance`` filter maps local texture voxel by voxel. For each
voxel it builds one grey level co-occurrence matrix (GLCM) from the voxel
pairs in a patch centred on it, combining all directions, and reduces the
matrix to Haralick features. It is a port of CERR's
``textureByPatchCombineCooccur.m`` and gives the same values, apart from the
patch edge handling noted below. The maps feed the
:doc:`inter-site tumor heterogeneity <tumor_heterogeneity>` features.

Parameters
~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Key
     - Meaning
   * - ``Type``
     - ``"all"``, or a list chosen from ``"Energy"``, ``"Entropy"``,
       ``"Sum Avg"``, ``"Correlation"``, ``"Homogeneity"``, ``"Contrast"``,
       ``"Cluster Shade"``, ``"Cluster Promincence"`` (spelled as in CERR) and
       ``"Haralick Correlation"``. Only the selected maps are computed.
   * - ``Directionality``
     - ``1``: 13 directions in 3D. ``2``: 4 in-plane directions.
   * - ``NumLevels``
     - Number of grey levels. Intensities are mapped linearly onto 1 to
       ``NumLevels`` and rounded, as MATLAB's ``graycomatrix`` does.
   * - ``binWidth``
     - Fixed bin width in image units (for example 5 HU), used when
       ``NumLevels`` is not given. Bins start at the minimum intensity.
   * - ``minIntensity``, ``maxIntensity``
     - Optional clipping range for quantization. The default is the range of
       the image region being filtered: the bounding box, or the structure
       with ``RestrictToStructureMask``.
   * - ``PatchSize``
     - Patch **radius** in voxels, ``[rows, cols, slices]``. ``[2, 2, 0]`` is a
       5 x 5 in-plane patch and ``[5, 5, 0]`` an 11 x 11 x 1 patch.
   * - ``RestrictToStructureMask``
     - ``false`` (default, as in CERR): compute every voxel of the structure's
       bounding box, quantized over that box. ``true``: compute only the
       voxels of the structure, with grey levels set by the intensities
       inside it, so 32 levels span the tumor's range rather than the
       scan's. Patches read the structure expanded by the patch radius
       (``PatchSize``), which covers each patch completely; voxels of that
       band outside the structure's range go to the first or last level.
       Voxels outside the structure are 0. With ``minIntensity`` and
       ``maxIntensity`` set, the maps inside the structure equal filtering
       the whole scan with the same settings.
   * - ``NumThreads``
     - Threads to use; the default is all cores. It applies to this call only,
       and can be at most ``NUMBA_NUM_THREADS``, which numba fixes when it is
       first imported.

The output keys are ``Energy``, ``Entropy``, ``SumAvg``, ``Corr``,
``InvDiffMom`` (homogeneity), ``Contrast``, ``ClustShade``,
``ClustProminence`` and ``HaralCorr``. Maps are single precision, as in
CERR; the features are computed in double precision before being stored.

Example: a structure's bounding box
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from cerr.contour import rasterseg as rs
   from cerr.radiomics import texture_utils

   scan3M = planC.scan[scanNum].getScanArray().astype(float)
   mask3M = rs.getStrMask(structNum, planC)

   paramS = {'Type': ['Energy', 'Entropy', 'Contrast'], 'Directionality': 2,
             'NumLevels': 32, 'PatchSize': [2, 2, 0]}
   outS = texture_utils.processImage('HaralickCooccurance', scan3M, mask3M, paramS)
   entropy3M = outS['Entropy']        # same size as scan3M, 0 outside the bounding box

Example: a whole scan
~~~~~~~~~~~~~~~~~~~~~

To map a whole scan, restrict the calculation to the patient so that the air
around it is skipped. The body outline from
:func:`~cerr.utils.mask.getPatientOutline` (see :doc:`body_outline`) is
imported as a structure and named in the call. With ``RestrictToStructureMask``
only voxels inside the outline are computed, and the grey levels are set by
the intensities inside it. Patches can reach up to one patch radius beyond
the outline.

.. code-block:: json

   {
     "imageType": {
       "HaralickCooccurance": {
         "Type": ["Energy", "Entropy", "Contrast", "Correlation", "Homogeneity"],
         "Directionality": 2, "binWidth": 5, "PatchSize": [2, 2, 0],
         "RestrictToStructureMask": true, "NumThreads": 8
       }
     },
     "settings": {}
   }

.. code-block:: python

   from cerr import plan_container as pc
   from cerr.radiomics import texture_utils
   from cerr.utils.mask import getPatientOutline

   body3M = getPatientOutline(planC.scan[scanNum].getScanArray(), -400)
   planC = pc.importStructureMask(body3M, scanNum, 'body', planC)
   bodyNum = len(planC.structure) - 1

   numScans = len(planC.scan)
   planC = texture_utils.generateTextureMapFromPlanC(planC, scanNum, bodyNum,
                                                     'haralick_body.json')
   mapNumV = range(numScans, len(planC.scan))   # one new scan per selected feature

The same call on arrays:

.. code-block:: python

   from cerr.radiomics.ibsi1 import getDirectionOffsets
   from cerr.radiomics.texture_filters import textureByPatchCombineCooccur

   mapS = textureByPatchCombineCooccur(scan3M, None, [2, 2, 0], getDirectionOffsets(2),
                                       binWidth=5, structureMask3M=body3M, numThreads=8)

Speed
~~~~~

The patches are processed by a parallel numba kernel
(:mod:`cerr.radiomics.patch_cooccur_kernels`). Its cost depends on the number
of voxels computed and the patch size. It does not depend on the number of
grey levels up to 2048; above that it switches to a slower method that needs
less memory. Measured with 5 x 5 in-plane patches and 5 HU bins (about 400 grey
levels):

.. list-table::
   :header-rows: 1
   :widths: 52 16 16 16

   * - Volume
     - 1 thread
     - 2 threads
     - ITK
   * - Phantom GTV bounding box, 99 x 100 x 26
     -
     - 0.3 s
     - 90 s
   * - 512 x 512 x 100 CT, all 9 maps
     - 68 s
     - 37 s
     -
   * - Same CT, body outline only (23% of voxels)
     - 16 s
     - 9 s
     -

The time drops nearly in proportion to the number of threads. The first call
in a new environment compiles the kernel, which takes a few seconds; the
compiled kernel is cached on disk. Nine maps of a 512 x 512 x 200 CT take 1.9
GB as single precision, so select only the features you need.

How the maps are computed
~~~~~~~~~~~~~~~~~~~~~~~~~

* For each direction, a voxel pair counts only when both voxels are inside the
  patch and inside the image, and neither is NaN. Pairs are counted in both
  orders, so the matrix is symmetric.
* Counts are divided by their total plus 10\ :sup:`-5`, as in CERR.
* CERR's MATLAB code counts some spurious pairs for voxels within one patch
  radius of the bounding box edge, and handles non-square in-plane patches
  incorrectly. pyCERR counts only valid pairs, so maps differ from CERR's
  near the box edge.

The maps are tested against a direct per-voxel GLCM calculation in
``tests/test_inter_tumor_heterogeneity.py``. They also agree with ITK's
``CoocurrenceTextureFeaturesImageFilter`` (``itk-texturefeatures``) to single
precision for energy, entropy, homogeneity, contrast and cluster prominence,
once ITK is given each offset in both signs and the image is padded with
masked-out voxels. ITK's correlation divides by the variance squared and its
Haralick correlation uses 0-based grey levels, so those two differ from
CERR's by definition.

Features from filtered images
-----------------------------

Adding a filter to ``imageType`` in a radiomics settings file computes the
requested features from the response map inside the structure (IBSI-2 phase
2). A filter can take a list of parameter sets to extract features for
each. Each set must give one map, so select a single orientation, sub-band,
kernel or feature where a filter could return several:

.. code-block:: json

   {
     "imageType": {"LoG": {"Sigma_mm": [3, 3, 3], "CutOff_mm": [12, 12, 12]}},
     "settings": {"padding": {"method": "mirror", "size": [6, 6, 6]},
                  "firstOrder": {"offsetForEnergy": 0}},
     "featureClass": {"firstOrder": {"featureList": ["all"]}}
   }

.. code-block:: python

   from cerr.radiomics import ibsi1

   featDict, diagDict = ibsi1.computeScalarFeatures(scanNum, structNum,
                                                    'log_features.json', planC)

.. code-block:: text

   log_sigma_333mm_cutoff_121212mm_firstOrder_mean      -4.450
   log_sigma_333mm_cutoff_121212mm_firstOrder_std       36.877
   log_sigma_333mm_cutoff_121212mm_firstOrder_skewness   0.226
   log_sigma_333mm_cutoff_121212mm_firstOrder_kurtosis   3.332

The key prefix records the filter and its parameters, so features from
several filters and the original image can sit in one table. List
``"Original": {}`` alongside the filters to get both. The phase-2 files in
``ibsi_settings/ibsi2_phase_2`` are complete examples.

Viewing response maps
---------------------

A response map from :func:`~cerr.radiomics.texture_utils.generateTextureMapFromPlanC`
is a scan like any other, so all viewers show it. To see the structure on it,
copy the structure to the new scan:

.. code-block:: python

   from cerr.dataclasses import structure as cerrStr
   from cerr.viewer import pycerr_nbviewer

   planC = cerrStr.copyToScan(structNum, texScanNum, planC)
   pycerr_nbviewer.showNB(planC, scan_nums=[texScanNum],
                          struct_nums=[len(planC.structure) - 1])

See also
--------

* IBSI-2 reference manual: https://theibsi.github.io/ibsi2/
* Tests against IBSI-2 reference values: ``tests/test_ibsi2_filters.py`` and
  ``tests/test_ibsi2_features.py``.
* Notebook: ``06_radiomics_extraction/analyzing_image_texture_using_pycerr.ipynb``
  in https://github.com/cerr/pyCERR-Notebooks.
* Inter-site tumor heterogeneity (cluDiss), built on the patch-wise Haralick
  maps: :doc:`tumor_heterogeneity`.
* API reference: :doc:`../cerr.radiomics`.
* Figure script: ``docs/_figure_scripts/texture.py``.
