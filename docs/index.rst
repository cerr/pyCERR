.. pyCERR documentation master file, created by
   sphinx-quickstart on Fri May 31 16:31:02 2024.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

pyCERR documentation
====================

pyCERR (Python-based Computational Environment for Radiological Research) stores
all data for a patient in a single ``PlanC`` container — scans, structures
(segmentations), dose, treatment plans (beams) and deformations — defined in
``cerr.plan_container``.

Features
--------

**Data import / export**

* DICOM import of CT/MR/PT/US/NM scans plus RTSTRUCT, RTDOSE and RTPLAN (``cerr.plan_container.loadDcmDir``)
* NIfTI import/export of scans, segmentations and dose
* Full-``PlanC`` HDF5 serialization (``saveToH5`` / ``loadFromH5``)
* DICOM export of RTSTRUCT, image series (CT/MR/PT/US/NM, or Secondary Capture
  for derived scans), RTDOSE and RTPLAN (``cerr.dcm_export``)

**Segmentation & contours**

* Lazy polygon → binary-mask rasterization (``cerr.contour.rasterseg.getStrMask``)
* Import label maps / binary masks as structures (``cerr.dataclasses.structure.importStructureMask``)

**Radiomics (IBSI-compliant)**

* Scalar features: morphology, first-order, GLCM / GLRLM / GLSZM / NGTDM / NGLDM (IBSI-1)
* Convolutional texture / filter-response maps: mean, LoG, Laws, Gabor, wavelet (IBSI-2)
* Patch-wise Haralick (GLCM) maps, fast enough for whole scans
* Inter-site tumor heterogeneity across several lesions: cluster dissimilarity (cluDiss)
* ``cerr.radiomics.ibsi1.computeScalarFeatures``

**Dosimetry & outcomes**

* Dose–volume histograms and metrics — Dx, Vx, MOHx, MOCx, mean dose (``cerr.dvh``)
* Radiotherapy outcome models — NTCP/TCP: LKB, logistic, Cox, Appelt (``cerr.roe``)
* IMRT beamlet dose calculation (QIB pencil beam) and lattice radiotherapy
  planning (``cerr.imrtp``)

**Image processing**

* Rigid and deformable image registration with ANTs (``cerr.registration``)
* Resampling, intensity preprocessing and masking (``cerr.utils``)
* Semi-quantitative DCE-MRI uptake features and maps (``cerr.mri_metrics``)
* Tracer flow and source maps from longitudinal DCE-MRI by unbalanced regularized
  optimal mass transport, urOMT (``cerr.uromt``)
* Helpers for AI model training / inference (``cerr.utils.ai_pipeline``)

**Visualization** — three interchangeable viewers driven by the same ``planC``
(``cerr.viewer``):

* ``pycerr_napari`` — napari 2D/3D viewer
* ``pycerr_gui`` — Qt CERR-style desktop viewer: linked ortho views, per-scan
  window/colormap/opacity, colorwash or isodose-line dose display, a 3D volume
  render with a draggable clip box, contouring, DVH and Registration QA
* ``pycerr_nbviewer`` — Jupyter / Colab notebook viewer

Where to start
--------------

* :doc:`installation` covers the optional extras, Qt versions and development installs.
* :doc:`quickstart` loads a scan, views it and computes features in ten minutes.
* :doc:`tutorials/end_to_end` runs one patient from import to outcome model.
* :doc:`user_guide/planc` explains the ``planC`` data model and coordinates.

.. toctree::
   :maxdepth: 1
   :caption: Getting started

   installation
   quickstart
   tutorials/end_to_end

.. toctree::
   :maxdepth: 1
   :caption: User guide

   user_guide/planc
   user_guide/viewers
   user_guide/segmentation
   user_guide/smoothing
   user_guide/body_outline
   user_guide/structure_consensus
   user_guide/segmentation_metrics
   user_guide/ai_inference
   user_guide/registration
   user_guide/registration_qa
   user_guide/radiomics
   user_guide/texture
   user_guide/tumor_heterogeneity
   user_guide/dvh
   user_guide/roe
   user_guide/imrtp
   user_guide/mri_metrics
   user_guide/uromt
   user_guide/dcm_export

.. toctree::
   :maxdepth: 2
   :caption: API reference

   cerr
   cerr.dataclasses
   cerr.contour
   cerr.radiomics
   cerr.dcm_export
   cerr.registration
   cerr.utils
   cerr.viewer
   cerr.imrtp
   cerr.roe
   cerr.segmentation
   cerr.ai_models
   cerr.mri_metrics
   cerr.uromt
   cerr.datasets
   tests

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`


