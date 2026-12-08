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
matrix to Haralick features. The features follow the definitions of the
scalar GLCM features, and the maps agree with ITK's patch-wise co-occurrence
filter (see "Validation against ITK"). The maps feed the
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
       ``"Cluster Shade"``, ``"Cluster Promincence"`` (note the spelling) and
       ``"Haralick Correlation"``. Only the selected maps are computed.
   * - ``Directionality``
     - ``1``: 13 directions in 3D. ``2``: 4 in-plane directions. The 3D
       directions only add pairs across slices when the patch spans slices:
       with ``PatchSize`` ``[r, c, 0]``, ``1`` gives the same maps as ``2``.
   * - ``NumLevels``
     - Number of grey levels (see "Grey levels" below).
   * - ``binWidth``
     - Fixed bin width in image units, for example 5 HU (see "Grey levels"
       below). Give ``NumLevels`` or ``binWidth``; with both, ``NumLevels``
       is used.
   * - ``minIntensity``, ``maxIntensity``
     - Optional clipping range for quantization. The default is the range of
       the image region being filtered: the bounding box, or the structure
       with ``RestrictToStructureMask``.
   * - ``PatchSize``
     - Patch **radius** in voxels, ``[rows, cols, slices]``. ``[2, 2, 0]`` is a
       5 x 5 in-plane patch and ``[5, 5, 0]`` an 11 x 11 x 1 patch.
   * - ``RestrictToStructureMask``
     - ``false`` (default): compute every voxel of the structure's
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

Maps are single precision; the features are computed in double
precision before being stored.

Grey levels
~~~~~~~~~~~

Intensities are first clipped to ``[minIntensity, maxIntensity]``, by default
the range of the region (bounding box or structure). With ``NumLevels``
(:math:`N`) they are mapped linearly onto 1 to :math:`N` and rounded; with
``binWidth`` (:math:`w`) bins start at
the minimum:

.. math::

   q = \operatorname{round}\!\left(1 + (N - 1)\,\frac{x - x_{\min}}{x_{\max} - x_{\min}}\right)
   \qquad\text{or}\qquad
   q = \left\lfloor \frac{x - x_{\min}}{w} \right\rfloor + 1

This differs from ``binNum`` in radiomics settings files, which divides the
range into :math:`N` equal bins (IBSI), so 32 levels here and ``"binNum": 32``
there bin the same intensities differently. A fixed bin width bins them the
same way in both.

Features
~~~~~~~~

:math:`P(i, j)` is the patch's co-occurrence matrix, symmetric and divided
by its total so that it sums to 1, with grey levels :math:`i, j = 1, \dots,
N_g`. :math:`p_x(i) = \sum_j P(i, j)` is its marginal, :math:`\mu = \sum_i
i\, p_x(i)` and :math:`\sigma^2 = \sum_i (i - \mu)^2 p_x(i)`. These are the
definitions of the scalar GLCM features in :doc:`radiomics`, computed from
one matrix with all directions merged (``"avgType": "texture"``):

.. list-table::
   :header-rows: 1
   :widths: 20 20 34 26

   * - ``Type``
     - Output key
     - Definition
     - Scalar GLCM feature
   * - ``"Energy"``
     - ``Energy``
     - :math:`\sum_{i,j} P(i,j)^2`
     - ``energy``
   * - ``"Entropy"``
     - ``Entropy``
     - :math:`-\sum_{P(i,j) > 0} P(i,j) \log_2 P(i,j)`
     - ``jointEntropy``
   * - ``"Sum Avg"``
     - ``SumAvg``
     - :math:`\sum_{i,j} (i + j)\, P(i,j)`
     - ``sumAvg``
   * - ``"Correlation"``
     - ``Corr``
     - :math:`\sum_{i,j} (i - \mu)(j - \mu)\, P(i,j) / \sigma^2`
     - ``corr``
   * - ``"Homogeneity"``
     - ``InvDiffMom``
     - :math:`\sum_{i,j} P(i,j) / (1 + (i - j)^2)`
     - ``invDiffMom``
   * - ``"Contrast"``
     - ``Contrast``
     - :math:`\sum_{i,j} (i - j)^2\, P(i,j)`
     - ``contrast``
   * - ``"Cluster Shade"``
     - ``ClustShade``
     - :math:`\sum_{i,j} (i + j - 2\mu)^3\, P(i,j)`
     - ``clustShade``
   * - ``"Cluster Promincence"``
     - ``ClustProminence``
     - :math:`\sum_{i,j} (i + j - 2\mu)^4\, P(i,j)`
     - ``clustPromin``
   * - ``"Haralick Correlation"``
     - ``HaralCorr``
     - :math:`\bigl(\sum_{i,j} i\,j\,P(i,j) - \mu_x^2\bigr) / \sigma_x^2`, with
       :math:`\mu_x = 1/N_g` and :math:`\sigma_x^2 = \frac{1}{N_g}\sum_i
       (p_x(i) - \mu_x)^2`
     - ``haralickCorr``

``Type`` also accepts the output keys (``"SumAvg"``, ``"InvDiffMom"`` and so
on). A voxel whose patch has no valid voxel pair gets 0 for every feature,
and the two correlations are 0 where their variance is 0 (a uniform patch).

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

Each new scan is labelled with the filter and feature, for example
``HaralickCooccurance_Entropy`` in ``planC.scan[n].scanInfo[0].imageType``.

The same call on arrays:

.. code-block:: python

   from cerr.radiomics.ibsi1 import getDirectionOffsets
   from cerr.radiomics.texture_filters import textureByPatchCombineCooccur

   mapS = textureByPatchCombineCooccur(scan3M, None, [2, 2, 0], getDirectionOffsets(2),
                                       binWidth=5, structureMask3M=body3M, numThreads=8)

Features from the maps
~~~~~~~~~~~~~~~~~~~~~~

In a radiomics settings file, ``HaralickCooccurance`` under ``imageType``
computes the requested features (for example first-order statistics) from
one map inside the structure. Give a single ``Type`` per entry, and list
several parameter sets for several maps:

.. code-block:: json

   "imageType": {
     "HaralickCooccurance": [
       {"Type": "Entropy", "Directionality": 2, "NumLevels": 32, "PatchSize": [2, 2, 0]},
       {"Type": "Contrast", "Directionality": 2, "binWidth": 25, "PatchSize": [2, 2, 0]}
     ]
   }

The keys record the settings:

.. code-block:: text

   haralickcooccurance_Entropy_2d_32levels_patchsize220_firstOrder_mean
   haralickcooccurance_Contrast_2d_binwidth25_patchsize220_firstOrder_mean

A list of types or ``"all"`` raises an error, since the features need one
map.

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
   :widths: 60 20 20

   * - Volume
     - 1 thread
     - 2 threads
   * - Phantom GTV bounding box, 99 x 100 x 26
     -
     - 0.3 s
   * - 512 x 512 x 100 CT, all 9 maps
     - 68 s
     - 37 s
   * - Same CT, body outline only (23% of voxels)
     - 16 s
     - 9 s

The time drops nearly in proportion to the number of threads. The first call
in a new environment compiles the kernel, which takes a few seconds; the
compiled kernel is cached on disk. Nine maps of a 512 x 512 x 200 CT take 1.9
GB as single precision, so select only the features you need.

Compared with ITK
^^^^^^^^^^^^^^^^^

ITK's ``CoocurrenceTextureFeaturesImageFilter`` clears an :math:`N_g 	imes
N_g` histogram for every voxel, counts the patch's pairs into it, and reads all
:math:`N_g^2` cells to compute the features, so its time per voxel grows with
the square of the number of grey levels. A 5 x 5 patch with 4 directions has
only about 160 counted pairs, however many levels there are. pyCERR's kernel
keeps one count array per thread, records which cells a voxel's pairs touch,
computes the features from those cells only and resets just them, so its time
per voxel depends on the number of pairs, not on :math:`N_g`.

The advantage therefore grows with the number of grey levels. Measured on 10
slices of the phantom's GTV bounding box (99 x 100), 5 x 5 patches, 4
directions, both on 2 threads:

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - Grey levels
     - ITK
     - pyCERR
     - pyCERR faster by
   * - 14
     - 0.20 s
     - 0.055 s
     - 4 x
   * - 27
     - 0.26 s
     - 0.062 s
     - 4 x
   * - 53
     - 0.89 s
     - 0.11 s
     - 8 x
   * - 106
     - 2.4 s
     - 0.10 s
     - 24 x
   * - 211
     - 9.7 s
     - 0.13 s
     - 77 x
   * - 422
     - 37 s
     - 0.17 s
     - 215 x

From about 100 levels upwards ITK's time roughly quadruples each time the
levels double. At the small level counts common in practice (32 to 64), the
difference is a few times, which comes from the compiled per-voxel loop
rather than from the number of levels.

How the maps are computed
~~~~~~~~~~~~~~~~~~~~~~~~~

* For each direction, a voxel pair counts only when both voxels are inside the
  patch and inside the image, and neither is NaN. Pairs are counted in both
  orders, so the matrix is symmetric.
* Counts are divided by their total, so :math:`P` sums to 1. Where a feature
  is undefined it is set explicitly (see "Features").
* The maps are tested against a direct per-voxel GLCM calculation in
  ``tests/test_inter_tumor_heterogeneity.py``.

Validation against ITK
~~~~~~~~~~~~~~~~~~~~~~

ITK computes the same kind of maps with ``CoocurrenceTextureFeaturesImageFilter``
(package ``itk-texturefeatures``). Its conventions differ in three ways, which
have to be matched for a like-for-like comparison:

* ITK counts each pair in one direction only, so it is given every offset and
  its negation, which yields the symmetric matrix.
* At the image edge ITK reads outside voxels through a boundary condition and
  stops an offset early, so the image is padded by the patch radius plus one
  with voxels outside ITK's mask.
* ITK bins intensities as :math:`\lfloor (x - x_{\min}) / w \rfloor`, the same
  as ``binWidth`` here when its histogram minimum is the image minimum and its
  maximum is the minimum plus :math:`N_g w`.

Set up this way, the maps were compared at every voxel on five
configurations: three random volumes (5 x 5 in-plane patches, 3 x 3 x 3
patches with 13 directions, and a 3 x 5 patch) and the phantom's GTV bounding
box on CT (99 x 100 x 26 voxels, 5 HU bins, 422 grey levels, 5 x 5 patches;
and 25 HU bins with 3 x 3 x 3 patches):

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Feature
     - Largest difference from ITK
   * - Energy, entropy, homogeneity, contrast
     - 2 x 10\ :sup:`-7` relative
   * - Cluster prominence
     - 1.2 x 10\ :sup:`-5` relative
   * - Cluster shade
     - 3 x 10\ :sup:`-7` of the map's range (relative differences grow
       where the shade crosses zero)
   * - Correlation, Haralick correlation
     - Different by definition: ITK's correlation divides by the variance
       squared, and its Haralick correlation uses grey levels counted from 0.
       ITK's own values match a direct GLCM calculation with its definitions
       to 3 x 10\ :sup:`-6`.

ITK stores the matrix in single precision, which accounts for the remaining
differences. ``tests/test_patch_glcm_itk.py`` repeats the comparison on
random volumes when ``itk-texturefeatures`` is installed and is skipped
otherwise. For the speed of the two, see "Compared with ITK" under "Speed".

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
