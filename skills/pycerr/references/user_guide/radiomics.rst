Radiomics
=========

The :mod:`cerr.radiomics` package extracts quantitative descriptors of a
region of interest: its shape, its intensity distribution and its texture.
The implementation follows the Image Biomarker Standardisation Initiative
(IBSI) and is tested against the IBSI reference values on every commit.

There are two entry points:

* :func:`~cerr.radiomics.ibsi1.computeScalarFeatures` returns a dictionary of
  scalar features for one structure (IBSI chapter 1).
* :func:`~cerr.radiomics.texture_utils.generateTextureMapFromPlanC` applies a
  convolutional filter and stores the response map as a new scan (IBSI
  chapter 2).

Both are configured by a JSON settings file, which makes an analysis
reproducible: the file records every preprocessing choice.

Prerequisites
-------------

A ``planC`` with a scan and a structure on it. The examples use the bundled
lung CT phantom and its ``GTV-1`` contour (see :doc:`../quickstart`), and the
sample settings files in ``cerr/datasets``.

Minimal example
---------------

.. code-block:: python

   import os
   from cerr import datasets
   from cerr.radiomics import ibsi1

   scanNum, structNum = 0, 0
   settingsFile = os.path.join(os.path.dirname(datasets.__file__),
                               'radiomics_settings', 'original_settings.json')

   featDict, diagDict = ibsi1.computeScalarFeatures(scanNum, structNum,
                                                    settingsFile, planC)
   print(len(featDict))
   print(featDict['original_firstOrder_mean'])

.. code-block:: text

   293
   -46.636656557042805

Scalar features
---------------

What comes back
~~~~~~~~~~~~~~~

``featDict`` is a flat dictionary. Keys are built as
``<imageType>_<featureClass>_<featureName>``, with a suffix for texture
features that records the directionality and how directions were aggregated:

.. code-block:: text

   original_shape_sphericity
   original_firstOrder_entropy
   original_glcm_jointEntropy_3D_avg
   original_glszm_smallAreaEmphasis_3D

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Classes
     - Key pattern
   * - ``shape``, ``firstOrder``
     - ``<imageType>_<class>_<feature>``
   * - ``glcm``, ``glrlm``
     - ``<imageType>_<class>_<feature>_<dir>_<agg>``, plus the same key
       ending ``_Median``, ``_StdDev``, ``_Min`` and ``_Max`` instead of
       ``_<agg>``. ``<dir>`` is ``3D`` or ``2_5D`` (``"directionality":
       "2D"``). ``<agg>`` is ``avg``, the mean over directions, with
       ``"avgType": "feature"``, or ``comb``, the value from the merged
       matrix, with ``"avgType": "texture"``. With ``"texture"`` there is
       only one value, so use the ``_comb`` key; ``_StdDev`` is then 0.
   * - ``glszm``, ``gldm``, ``gtdm``
     - ``<imageType>_<class>_<feature>_<dir>``. For ``gldm`` and ``gtdm`` the
       suffix only echoes ``directionality``; their neighbourhood is set by
       ``patchRadiusVox``.

``<imageType>`` is ``original`` for the scan itself, or a name built from a
filter and its parameters (see "Features from filtered images" in
:doc:`texture`). With ``"mapFeaturenamesToIBSI": "yes"`` in ``settings``, the
class and feature names follow the IBSI reference manual instead, for
example ``original_morph_pca_maj_axis``, ``original_stat_min``,
``original_cm_energy_3D_avg`` and ``original_ngt_coarseness_3D``; the
diagnostic keys become ``diag_n_voxel`` and so on.

Shape features are in millimetres: ``original_shape_volume`` is 357,627
mm\ :sup:`3` for this structure, or 357.6 cc.

``diagDict`` reports what preprocessing did to the region, which is worth
checking before trusting the features:

.. code-block:: python

   print(diagDict)

.. code-block:: text

   {'numVoxelsOrig': 125256, 'numVoxelsInterpReseg': 119183,
    'meanIntensityInterpReseg': -46.64, 'maxIntensityInterpReseg': 293.24,
    'minIntensityInterpReseg': -957.65}

Here the structure had 125,256 voxels on the original grid and 119,183 after
resampling and intensity re-segmentation.

.. figure:: ../_static/img/radiomics_roi_and_features.png
   :alt: The region of interest on CT, its intensity histogram with the retained range, and a bar chart of features per class.
   :width: 100%

   Left: ``GTV-1`` on the CT. Centre: intensities inside it, with the range
   kept by ``minSegThreshold`` and ``maxSegThreshold``. Right: number of values
   returned per feature class by ``original_settings.json``.

Feature classes
~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 16 24 60

   * - Key
     - Class
     - Describes
   * - ``shape``
     - Morphology
     - Volume, surface area, axis lengths, sphericity, compactness.
   * - ``firstOrder``
     - Intensity statistics and histogram
     - Mean, percentiles, skewness, kurtosis, entropy, energy.
   * - ``glcm``
     - Grey level co-occurrence
     - How often pairs of grey levels occur next to each other.
   * - ``glrlm``
     - Grey level run length
     - Lengths of runs of equal grey level along a direction.
   * - ``glszm``
     - Grey level size zone
     - Sizes of connected zones of equal grey level.
   * - ``gldm``
     - Neighbouring grey level dependence
     - How many neighbours of a voxel share its grey level.
   * - ``gtdm``
     - Neighbourhood grey tone difference
     - Difference between a voxel and the mean of its neighbourhood.

The GLCM and GLRLM are computed per direction. With ``"avgType":
"feature"`` each feature is reported as the mean, median, standard deviation,
minimum and maximum over directions, which is why those two classes return
the most values.

Features in each class
~~~~~~~~~~~~~~~~~~~~~~

Every feature of a listed class is computed. These are the ``<feature>``
parts of the keys:

.. list-table::
   :header-rows: 1
   :widths: 14 86

   * - Class
     - Features
   * - ``shape``
     - ``majorAxis``, ``minorAxis``, ``leastAxis``, ``flatness``,
       ``elongation``, ``max2dDiameterAxialPlane``,
       ``max2dDiameterSagittalPlane``, ``max2dDiameterCoronalPlane``,
       ``surfArea``, ``max3dDiameter``, ``volume``, ``filledVolume``,
       ``volumeDensityAABB``, ``Compactness1``, ``Compactness2``,
       ``spherDisprop``, ``sphericity``, ``surfToVolRatio`` (18)
   * - ``firstOrder``
     - ``min``, ``max``, ``mean``, ``range``, ``std``, ``var``, ``median``,
       ``skewness``, ``kurtosis``, ``entropy``, ``rms``, ``energy``,
       ``totalEnergy``, ``meanAbsDev``, ``medianAbsDev``, ``P10``, ``P90``,
       ``robustMeanAbsDev``, ``robustMedianAbsDev``, ``interQuartileRange``,
       ``coeffDispersion``, ``coeffVariation`` (22)
   * - ``glcm``
     - ``energy``, ``jointEntropy``, ``jointMax``, ``jointAvg``,
       ``jointVar``, ``sumAvg``, ``sumVar``, ``sumEntropy``, ``contrast``,
       ``invDiffMom``, ``invDiffMomNorm``, ``invDiff``, ``invDiffNorm``,
       ``invVar``, ``dissimilarity``, ``diffEntropy``, ``diffVar``,
       ``diffAvg``, ``corr``, ``clustTendency``, ``clustShade``,
       ``clustPromin``, ``haralickCorr``, ``autoCorr``, ``firstInfCorr``,
       ``secondInfCorr`` (26, each with five statistics)
   * - ``glrlm``
     - ``shortRunEmphasis``, ``longRunEmphasis``, ``grayLevelNonUniformity``,
       ``grayLevelNonUniformityNorm``, ``runLengthNonUniformity``,
       ``runLengthNonUniformityNorm``, ``runPercentage``,
       ``lowGrayLevelRunEmphasis``, ``highGrayLevelRunEmphasis``,
       ``shortRunLowGrayLevelEmphasis``, ``shortRunHighGrayLevelEmphasis``,
       ``longRunLowGrayLevelEmphasis``, ``longRunHighGrayLevelEmphasis``,
       ``grayLevelVariance``, ``runLengthVariance``, ``runEntropy`` (16, each
       with five statistics)
   * - ``glszm``
     - ``smallAreaEmphasis``, ``largeAreaEmphasis``,
       ``grayLevelNonUniformity``, ``grayLevelNonUniformityNorm``,
       ``sizeZoneNonUniformity``, ``sizeZoneNonUniformityNorm``,
       ``zonePercentage``, ``lowGrayLevelZoneEmphasis``,
       ``highGrayLevelZoneEmphasis``, ``smallAreaLowGrayLevelEmphasis``,
       ``largeAreaHighGrayLevelEmphasis``, ``smallAreaHighGrayLevelEmphasis``,
       ``largeAreaLowGrayLevelEmphasis``, ``grayLevelVariance``,
       ``sizeZoneVariance``, ``zoneEntropy`` (16)
   * - ``gldm``
     - ``lowDependenceEmphasis``, ``highDependenceEmphasis``,
       ``lowGrayLevelCountEmphasis``, ``highGrayLevelCountEmphasis``,
       ``lowDependenceLowGrayLevelEmphasis``,
       ``lowDependenceHighGrayLevelEmphasis``,
       ``highDependenceLowGrayLevelEmphasis``,
       ``highDependenceHighGrayLevelEmphasis``, ``grayLevelNonUniformity``,
       ``grayLevelNonUniformityNorm``, ``dependenceCountNonuniformity``,
       ``dependenceCountNonuniformityNorm``, ``dependenceCountPercentage``,
       ``grayLevelVariance``, ``dependenceCountVariance``,
       ``dependenceCountEntropy``, ``dependenceCountEnergy`` (17)
   * - ``gtdm``
     - ``coarseness``, ``contrast``, ``busyness``, ``complexity``,
       ``strength`` (5)

With all seven classes this gives 288 features, plus the 5 diagnostic values
of ``diagDict``, which are also added to ``featDict``.

The settings file
~~~~~~~~~~~~~~~~~

.. code-block:: json

   {
     "imageType": {"Original": {}},
     "settings": {
       "resample": {"resolutionXCm": 0.1, "resolutionYCm": 0.1, "resolutionZCm": 0,
                    "interpMethod": "sitkLinear", "inPlane": "yes"},
       "cropToMask": {"method": "expand", "size": [6, 6, 6]},
       "firstOrder": {"offsetForEnergy": 1000, "binWidthEntropy": 5},
       "texture": {"minSegThreshold": -1000, "maxSegThreshold": 300,
                   "minClipIntensity": -1000, "maxClipIntensity": 300,
                   "binwidth": 5, "directionality": "3D", "avgType": "feature",
                   "voxelOffset": 1, "patchRadiusVox": [1, 1, 1], "imgDiffThresh": 5}
     },
     "featureClass": {
       "shape": {"featureList": ["all"]},
       "firstOrder": {"featureList": ["all"]},
       "glcm": {"featureList": ["all"]},
       "glrlm": {"featureList": ["all"]},
       "glszm": {"featureList": ["all"]},
       "gldm": {"featureList": ["all"]},
       "gtdm": {"featureList": ["all"]}
     }
   }

The file has three parts: ``imageType`` (which images to extract from),
``settings`` (how to prepare them) and ``featureClass`` (what to compute).
Every key is described below. Keys are case-sensitive.

The steps run in this order: crop to the structure (``cropToMask``),
resample, pad for filtering (``padding``), re-segment by intensity, apply
each filter in ``imageType``, then discretize grey levels and compute the
features of each class.

imageType
^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Entry
     - Effect
   * - ``"Original": {}``
     - The preprocessed scan itself. Keys start with ``original_``.
   * - A filter name with its parameters, e.g. ``"LoG": {...}``
     - Features are computed from the filter's response map inside the
       structure. The names and parameters of the filters are in
       :doc:`texture`, and the key prefix records them.
   * - A filter name with a list of parameter sets
     - ``"LoG": [{...}, {...}]`` extracts features from each setting in
       turn.

Each entry must produce one map. For filters that can return several (for
example ``Sobel``, ``Laws`` with ``"Type": "all"``, ``Wavelets`` with
``"Direction": "All"`` or ``HaralickCooccurance`` with more than one
``Type``), only the first map is used, so select a single one.

settings.resample
^^^^^^^^^^^^^^^^^

Optional. Without it the scan keeps its voxel size.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Key
     - Effect
   * - ``resolutionXCm``, ``resolutionYCm``, ``resolutionZCm``
     - Voxel size to interpolate to, in **cm**. ``0`` keeps the scan's
       spacing along that axis. The new grid is centred on the original one.
   * - ``interpMethod``
     - Interpolation of intensities: ``"linear"``, ``"bspline"``, ``"sinc"``
       (windowed sinc), or a SimpleITK interpolator name such as
       ``"sitkLinear"``. The structure is always interpolated linearly and
       kept where the result is at least 0.5.
   * - ``inPlane``
     - ``"yes"`` resamples x and y only and keeps the slice spacing, whatever
       ``resolutionZCm`` says. Default ``"no"``.
   * - ``intensityRounding``
     - ``"on"`` rounds the interpolated intensities to whole numbers, as IBSI
       recommends for CT.

settings.cropToMask
^^^^^^^^^^^^^^^^^^^

Optional. Crops the scan to the structure plus a margin before resampling,
which keeps the processing fast. Without it the whole scan is processed.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Key
     - Effect
   * - ``size``
     - Margin around the structure in voxels, ``[rows, cols, slices]``.
   * - ``method``
     - What fills the margin: ``"expand"`` takes the real neighbouring voxels
       (up to the edge of the scan); ``"padzeros"``, ``"nearest"``,
       ``"periodic"`` and ``"mirror"`` crop to the structure and pad it;
       ``"none"`` crops to the structure with no margin.

settings.padding
^^^^^^^^^^^^^^^^

Used when ``imageType`` includes filters, which need values beyond the edge
of the region. Without the block, or with ``"method": "none"``, nothing is
padded.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Key
     - Effect
   * - ``method``
     - ``"expand"``, ``"padzeros"``, ``"nearest"``, ``"periodic"`` or
       ``"mirror"``, as for ``cropToMask``, or ``"none"``.
   * - ``size``
     - Padding in voxels, ``[rows, cols, slices]``. Two values pad rows and
       columns only.
   * - ``cropToMask``
     - ``"yes"`` crops to the structure before padding. Default ``"no"``:
       the (already cropped) volume is padded as a whole.

settings.firstOrder
^^^^^^^^^^^^^^^^^^^

Optional.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Key
     - Effect
   * - ``offsetForEnergy``
     - Added to the intensities before ``energy``, ``totalEnergy`` and
       ``rms`` are computed. Default 0. For CT, 1000 shifts air to 0.
   * - ``binWidthEntropy``
     - Bin width of the histogram behind first-order ``entropy``.
   * - ``binNumEntropy``
     - Number of bins for that histogram, instead of a bin width. With
       neither, the bin width is 25.

settings.texture
^^^^^^^^^^^^^^^^

Needed for the texture classes. The re-segmentation thresholds also apply
to first-order features.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Key
     - Effect
   * - ``minSegThreshold``, ``maxSegThreshold``
     - Re-segmentation: voxels below or above these intensities are removed
       from the region for first-order and texture features. Shape features
       use the region before re-segmentation.
   * - ``binwidth``
     - Fixed bin width for grey-level discretization, in image units (e.g.
       25 HU). Bins start at ``minClipIntensity``, or at the region's
       minimum. Note the lower-case ``w``.
   * - ``binNum``
     - Fixed number of grey levels between the minimum and maximum. Give
       ``binwidth`` or ``binNum``, not both.
   * - ``minClipIntensity``, ``maxClipIntensity``
     - Intensity range for discretization. Values outside it go to the first
       or last grey level. Default: the minimum and maximum inside the
       region.
   * - ``directionality``
     - ``"3D"``: 13 directions through the volume, and zones connected in 3D
       (26 neighbours). ``"2D"``: the 4 in-plane directions with the matrices
       of all slices combined (IBSI 2.5D), and zones connected within a
       slice (8 neighbours). Required for ``glcm``, ``glrlm`` and ``glszm``.
   * - ``avgType``
     - ``"feature"``: one matrix per direction, features averaged over
       directions. ``"texture"``: the matrices of all directions merged
       before computing features. Required for ``glcm``, ``glrlm`` and
       ``glszm`` (``glszm`` does not use it).
   * - ``voxelOffset``
     - Distance in voxels between the paired voxels of the GLCM. Required
       for ``glcm``, ``glrlm`` and ``glszm``.
   * - ``patchRadiusVox``
     - Neighbourhood radius for ``gldm`` and ``gtdm`` in voxels,
       ``[rows, cols, slices]``: ``[1, 1, 1]`` is the 26 neighbours in 3D,
       ``[1, 1, 0]`` the 8 in-plane neighbours. Required for those classes.
   * - ``imgDiffThresh``
     - ``gldm``: a neighbour counts as dependent when its grey level differs
       by at most this many **levels** after discretization (0: equal
       levels). Required for ``gldm``.

Other settings and keys
^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Key
     - Effect
   * - ``settings.mapFeaturenamesToIBSI``
     - ``"yes"`` names the features as in the IBSI reference manual (see
       "What comes back" above).
   * - ``featureClass``
     - Classes to compute: ``shape``, ``firstOrder``, ``glcm``, ``glrlm``,
       ``glszm``, ``gldm`` (neighbouring grey level dependence) and ``gtdm``
       (neighbourhood grey tone difference), each as
       ``{"featureList": ["all"]}``. Any non-empty ``featureList`` computes
       every feature of the class; naming features does not select them.
       Leave a class out to skip it.
   * - ``structures``, ``Author``, ``settings.shape``, ``settings.ivh``
     - Found in some sample files and ignored. The structure is chosen by
       the ``structNum`` argument.

Copy ``original_settings.json`` and edit it for your modality. The folder
``cerr/datasets/radiomics_settings/ibsi_settings`` holds the configurations
used for IBSI compliance testing, which are useful templates for other
discretization and interpolation choices.

.. important::

   Discretization and resampling settings change feature values. Report the
   settings file with any results, and use one file for a whole cohort.

Many patients
~~~~~~~~~~~~~

:func:`~cerr.radiomics.ibsi1.writeFeaturesToFile` appends one row per call to
a CSV file. Pass ``writeHeader=True`` only on the first call.

.. code-block:: python

   from cerr import plan_container as pc
   from cerr.dataclasses import structure as cerrStr

   csvFile = 'features.csv'
   for i, dcmDir in enumerate(patientDirs):
       planC = pc.loadDcmDir(dcmDir)
       names = [s.structureName for s in planC.structure]
       structNum = cerrStr.getMatchingIndex('GTV-1', names, 'exact')[0]
       scanNum = planC.structure[structNum].getStructureAssociatedScan(planC)
       featDict, _ = ibsi1.computeScalarFeatures(scanNum, structNum, settingsFile, planC)
       ibsi1.writeFeaturesToFile(featDict, csvFile, writeHeader=(i == 0))

The four patients in ``cerr/datasets/radiomics_phantom_dicom`` (``pat_1`` to
``pat_4``) each carry a ``GTV-1`` structure and make a ready test set for
this loop.

Texture maps
------------

A texture map is the voxel-wise response of a filter. It shows *where* in
the region a texture is present, and features can then be computed from the
map as from any other scan.

.. code-block:: python

   from cerr.radiomics import texture_utils

   filterFile = os.path.join(os.path.dirname(datasets.__file__),
                             'convolutional_filter_settings', 'LoG_filter.json')
   planC = texture_utils.generateTextureMapFromPlanC(planC, scanNum, structNum,
                                                     filterFile)

   texScanNum = len(planC.scan) - 1
   tex3M = planC.scan[texScanNum].getScanArray()
   print(planC.scan[texScanNum].scanInfo[0].imageType, tex3M.shape)

.. code-block:: text

   LoG (111, 112, 38)

The map is appended to ``planC.scan`` as a scan of its own, cropped to the
structure plus the ``cropToMask`` margin. It has its own grid, so read its
coordinates with ``planC.scan[texScanNum].getScanXYZVals()``. Because it is a
scan, the viewers display it and
:meth:`~cerr.dataclasses.scan.Scan.saveNii` exports it.

.. figure:: ../_static/img/radiomics_texture_maps.png
   :alt: A cropped CT slice followed by four filter response maps.
   :width: 100%

   The CT around ``GTV-1`` and four filter responses computed from the sample
   settings files. The structure outline is drawn in cyan.

Sample filter settings in ``cerr/datasets/convolutional_filter_settings``:

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - File
     - Filter
   * - ``mean_filter.json``
     - Local mean over a ``KernelSize`` neighbourhood.
   * - ``LoG_filter.json``
     - Laplacian of Gaussian; ``Sigma_mm`` sets the scale of blobs and edges
       it responds to.
   * - ``Rot_inv_laws_energy_filter.json``
     - Laws kernel (``Type``, e.g. ``S5S5S5``) followed by a local energy
       average, pooled over rotations.
   * - ``gabor_filter.json``
     - Gabor filter of given wavelength and orientations, aggregated over
       orientations and planes.

:doc:`texture` covers every filter type and its parameters, padding,
filtering arrays without a ``planC``, and computing features from filtered
images.

For patients with several tumor sites, :doc:`tumor_heterogeneity` describes
cluster dissimilarity (cluDiss) and related features of texture differences
within and between the sites.

See also
--------

* IBSI reference manual: https://ibsi.readthedocs.io
* Tests against IBSI reference values: ``tests/test_ibsi1_features.py``,
  ``tests/test_ibsi2_filters.py``.
* API reference: :doc:`../cerr.radiomics`.
* Figure script: ``docs/_figure_scripts/radiomics.py``.
