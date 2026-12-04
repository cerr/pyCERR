Inter-site tumor heterogeneity (cluDiss)
========================================

Patients with metastatic disease often have several tumor sites, and the sites
can differ from each other as much as regions within one tumor do. Features
computed from a single lesion miss that. The inter-site tumor heterogeneity
features describe texture differences within and between all sites of a
patient as a few numbers.

The best studied of them is **cluster dissimilarity (cluDiss)**. It was
developed for high-grade serous ovarian cancer on contrast-enhanced CT, where
higher values, meaning many texturally distinct sub-regions across the tumor
burden, were associated with outcome (see `References`_).

:func:`cerr.radiomics.inter_tumor_heterogeneity.getInterTumorHeteroFeature`
returns cluDiss with two companion features, ``cSE`` and ``cluVar``. It is a
port of CERR's ``getInterTumorHeteroFeature.m`` and ``computeAffMatChars.m``.

Prerequisites
-------------

A ``planC`` with one scan and a structure for each tumor site, all on that
scan. The example below splits the phantom's GTV into three slabs as
stand-in sites, so it runs without patient data. On real data, use one
structure per lesion.

.. code-block:: python

   import os
   import numpy as np
   from cerr import datasets
   from cerr import plan_container as pc
   from cerr.contour import rasterseg as rs

   planC = pc.loadDcmDir(os.path.join(os.path.dirname(datasets.__file__),
                                      'radiomics_phantom_dicom', 'pat_1'))
   gtv3M = rs.getStrMask(0, planC)
   slicesV = np.unique(np.where(gtv3M)[2])
   for k, slcV in enumerate(np.array_split(slicesV, 3)):
       site3M = np.zeros_like(gtv3M)
       site3M[:, :, slcV] = gtv3M[:, :, slcV]
       planC = pc.importStructureMask(site3M, 0, f'site_{k + 1}', planC)
   siteNumV = [1, 2, 3]

Minimal example
---------------

.. code-block:: python

   from cerr.radiomics import inter_tumor_heterogeneity as isth

   textureParamS = isth.getDefaultTextureParams()
   textureParamS.update({'NumLevels': 32, 'binWidth': None, 'PatchSize': [5, 5, 0]})

   featureS = isth.getInterTumorHeteroFeature(siteNumV, textureParamS, 5, planC,
                                              randomState=0)
   print(featureS)

.. code-block:: text

   {'cSE': 1.575862116424888, 'cluVar': 318.2298400000001, 'cluDiss': 2708.107472000001}

The third argument is the number of sub-regions per site. The call returns
``None`` if the structures are on different scans.

How it is computed
------------------

1. **Texture maps.** For each site, patch-wise Haralick maps are computed over
   the site's bounding box with the ``HaralickCooccurance`` filter (see
   "Patch-wise Haralick maps" in :doc:`texture`). ``textureParamS`` holds its
   settings.
2. **Sub-regions.** The voxels of the site are described by six values:
   energy, entropy, contrast, correlation and homogeneity from the maps, plus
   intensity. They are grouped into ``nCenters`` sub-regions by k-means.
   Features whose mean over the site is 0 are left out of the clustering.
   Each sub-region is summarized by the mean of all six values.
3. **Affinity matrix.** The sub-regions of all sites are pooled. The squared
   Euclidean distance between every pair of sub-region means forms a matrix
   :math:`A`, which is scaled to :math:`\hat A = 256 \min(1, A / \max A)`.
4. **Level-by-size matrix.** :math:`\hat A` is quantized into 10 levels, with
   its zero entries (each sub-region with itself) left out. The 8-connected
   regions of each level are found and their areas binned into size classes
   :math:`s_1, \dots, s_L`, spaced by a tenth of the range of areas. The
   matrix :math:`M_{ij}` counts the regions of level :math:`i` in size class
   :math:`j`.
5. **Features.** With :math:`\mu_\ell` and :math:`\mu_s` the means of the
   normalized level and size-class indices (:math:`\mu_\ell = 0.1`,
   :math:`\mu_s = 1/L`):

   .. math::

      \mathrm{cluDiss} = \frac{1}{10L} \sum_{i=1}^{10} \sum_{j=1}^{L}
          \left(i + j - \mu_\ell - \mu_s\right)^4 M_{ij}

   ``cluVar`` is the same sum with exponent 3, and ``cSE`` is the standard
   deviation, across size classes, of the standard deviation of
   :math:`M_{ij}` across levels.

The names ``cSE`` and ``cluVar`` follow CERR's output fields. In the
literature cSE stands for cluster sites entropy, but the code computes the
spread described above.

If every sub-region has the same mean features, the affinity matrix is all
zeros. The features are then returned as 0 with a warning, as CERR does.

Parameters
----------

``getDefaultTextureParams()`` returns the settings of CERR's example call, except
for the bin width:

.. list-table::
   :header-rows: 1
   :widths: 22 22 56

   * - Key
     - Default
     - Meaning
   * - ``Directionality``
     - ``2``
     - In-plane co-occurrence (4 directions); ``1`` for 13 directions in 3D.
   * - ``NumLevels``
     - ``None``
     - Number of grey levels, rescaled over each site's bounding box.
   * - ``binWidth``
     - ``5``
     - Fixed bin width in image units, 5 HU for CT; used when ``NumLevels`` is
       ``None``. CERR's example uses 0.05, which suits normalized images; set
       it to match your images' units.
   * - ``PatchSize``
     - ``[2, 2, 0]``
     - Patch radius in voxels: 5 x 5 in-plane.
   * - ``minIntensity``, ``maxIntensity``
     - ``None``
     - Optional clipping range for quantization.
   * - ``NumThreads``
     - ``None``
     - Threads for the texture maps; all cores by default.

Veeraraghavan et al. (2020) used 32 grey levels and 11 x 11 x 1 patches
(``"NumLevels": 32, "PatchSize": [5, 5, 0]``), as in the example above.

Reproducibility
---------------

k-means starts from random centres, so the features change from run to run
unless ``randomState`` is set; the same holds for CERR's MATLAB version. The
change can be large. Over ten seeds, cluDiss in the example ranged from 2646
to 3749 (median 2851). Fix ``randomState`` for a study, and check that
conclusions hold for a few seeds. The sub-regions are also numbered in the
order k-means returns them, which changes the layout of the affinity matrix
and so the connected regions in step 4.

Differences from the publications
---------------------------------

pyCERR reproduces CERR's code, which differs from the method as described in
the papers:

* Vargas et al. (2017) grouped voxels into five clusters with a Gaussian
  mixture model. Veeraraghavan et al. (2020) used kernel k-means, with the
  number of clusters chosen by the Akaike information criterion, up to five.
  CERR uses k-means with a fixed ``nCenters``.
* Veeraraghavan et al. (2020) clustered on four Haralick measures (energy,
  entropy, homogeneity, contrast). CERR adds correlation and intensity.

Values are therefore comparable with other pyCERR or CERR results, not
directly with the published ones.

References
----------

* Vargas HA, Veeraraghavan H, Micco M, et al. A novel representation of
  inter-site tumour heterogeneity from pre-treatment computed tomography
  textures classifies ovarian cancers by clinical outcome. *Eur Radiol.*
  2017;27:3991-4001. https://doi.org/10.1007/s00330-017-4779-y
* Himoto Y, Veeraraghavan H, Zheng J, et al. Computed tomography-derived
  radiomic metrics can identify responders to immunotherapy in ovarian
  cancer. *JCO Precis Oncol.* 2019;3:1-13.
  https://doi.org/10.1200/PO.19.00038
* Veeraraghavan H, Vargas HA, Jimenez-Sanchez A, et al. Computed tomography
  measures of inter-site tumor heterogeneity for classifying outcomes in
  high-grade serous ovarian carcinoma: a retrospective study. *bioRxiv*
  531046 (2019). https://doi.org/10.1101/531046
* Veeraraghavan H, Vargas HA, Jimenez-Sanchez A, et al. Integrated
  multi-tumor radio-genomic marker of outcomes in patients with high serous
  ovarian carcinoma. *Cancers (Basel).* 2020;12(11):3403.
  https://doi.org/10.3390/cancers12113403

See also
--------

* :doc:`texture` for the patch-wise Haralick maps and their settings.
* :doc:`radiomics` for single-structure features.
* Tests: ``tests/test_inter_tumor_heterogeneity.py``.
* API reference: :mod:`cerr.radiomics.inter_tumor_heterogeneity`.
* CERR (MATLAB) source:
  ``CERR_core/ModelImplementationLibrary/RadiomicsModels/getInterTumorHeteroFeature.m``.
