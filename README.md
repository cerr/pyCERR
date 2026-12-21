<p align="center">
  <img src="https://raw.githubusercontent.com/cerr/pyCERR/main/cerr/viewer/pycerr_gui/pyCERR_logo_HQ.png" alt="pyCERR" width="420">
</p>

<p align="center">
  <b>Python toolkit for radiological imaging and radiotherapy research</b>
</p>

<p align="center">
  <a href="https://pypi.org/project/pycerr/"><img src="https://img.shields.io/pypi/v/pycerr.svg" alt="PyPI"></a>
  <a href="https://pypi.org/project/pycerr/"><img src="https://img.shields.io/pypi/pyversions/pycerr.svg" alt="Python versions"></a>
  <a href="https://github.com/cerr/pyCERR/actions/workflows/python-package.yml"><img src="https://github.com/cerr/pyCERR/actions/workflows/python-package.yml/badge.svg?branch=main" alt="Tests"></a>
  <a href="https://pycerr.readthedocs.io"><img src="https://readthedocs.org/projects/pycerr/badge/?version=latest" alt="Documentation"></a>
  <a href="https://github.com/cerr/pyCERR/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-blue.svg" alt="License: GPL-3.0"></a>
</p>

<p align="center">
  <a href="https://pycerr.readthedocs.io">Documentation</a> ·
  <a href="https://pycerr.readthedocs.io/en/latest/quickstart.html">Quickstart</a> ·
  <a href="https://github.com/cerr/pyCERR-Notebooks">Example notebooks</a> ·
  <a href="https://github.com/cerr/pyCERR/blob/main/CHANGELOG.md">Changelog</a>
</p>

---

pyCERR holds all of a patient's imaging data — scans, segmentations, radiotherapy
dose, treatment plans and registrations — in one container, `planC`, and provides
the tools to analyze, transform and view it. It is the Python successor to
[CERR](https://github.com/cerr/CERR), the MATLAB Computational Environment for
Radiological Research.

<p align="center">
  <img src="https://raw.githubusercontent.com/cerr/pyCERR/main/docs/_static/img/viewer_desktop.png" alt="pyCERR desktop viewer showing a CT with a tumor contour and dose" width="860">
</p>

## Features

| Area | What pyCERR provides |
|------|----------------------|
| **Data** | DICOM (CT, MR, PET, RTSTRUCT, RTDOSE, RTPLAN, REG), NIfTI and NRRD import; DICOM and NIfTI export; one `planC` per patient · [guide](https://pycerr.readthedocs.io/en/latest/user_guide/planc.html) |
| **Viewing** | A desktop viewer with linked 2-D and 3-D views and analysis tools, and a notebook viewer for Jupyter and Colab · [guide](https://pycerr.readthedocs.io/en/latest/user_guide/viewers.html) |
| **Radiomics** | IBSI-compliant features and texture maps, fast patch-wise GLCM maps, inter-site tumor heterogeneity · [guide](https://pycerr.readthedocs.io/en/latest/user_guide/radiomics.html) |
| **Segmentation** | Contouring, structure operations, consensus contours, AI auto-segmentation models · [guide](https://pycerr.readthedocs.io/en/latest/user_guide/segmentation.html) |
| **Registration** | Rigid and deformable registration with ANTs, and registration QA · [guide](https://pycerr.readthedocs.io/en/latest/user_guide/registration.html) |
| **Dosimetry and outcomes** | DVHs and dose metrics, gamma comparison, NTCP and TCP models · [guide](https://pycerr.readthedocs.io/en/latest/user_guide/dvh.html) |
| **Treatment planning** | Beamlet dose calculation and treatment planning · [guide](https://pycerr.readthedocs.io/en/latest/user_guide/imrtp.html) |
| **MRI analysis** | DCE-MRI uptake features; tracer transport by optimal mass transport is in the add-on package [urOMT](https://github.com/cerr/urOMT) · [guide](https://pycerr.readthedocs.io/en/latest/user_guide/mri_metrics.html) |

## Installation

```bash
pip install pycerr               # Python API and notebook viewer
pip install "pycerr[viewer]"     # + desktop viewer
```

pyCERR supports Python 3.9 to 3.13. Extras add ANTs registration, the napari
viewer and GPU acceleration; see [Installation](https://pycerr.readthedocs.io/en/latest/installation.html).

## Example

Load the bundled sample (a lung CT with a tumor contour), compute IBSI radiomics
features, and open it in the viewer:

```python
import os
from cerr import datasets, plan_container as pc
from cerr.radiomics import ibsi1

dataDir = os.path.dirname(datasets.__file__)
planC = pc.loadDcmDir(os.path.join(dataDir, 'radiomics_phantom_dicom', 'pat_1'))

settingsFile = os.path.join(dataDir, 'radiomics_settings', 'original_settings.json')
featDict, _ = ibsi1.computeScalarFeatures(0, 0, settingsFile, planC)   # scan 0, structure 0
print(featDict['original_firstOrder_mean'])

from cerr.viewer.pycerr_gui import launch    # needs pycerr[viewer]
launch(planC)
```

The [Quickstart](https://pycerr.readthedocs.io/en/latest/quickstart.html) walks
through this in ten minutes, and the
[user guide](https://pycerr.readthedocs.io/en/latest/user_guide/planc.html) covers
each area in depth.

## Documentation

- [**Quickstart**](https://pycerr.readthedocs.io/en/latest/quickstart.html): load, view, analyze and save a plan in ten minutes
- [**End-to-end tutorial**](https://pycerr.readthedocs.io/en/latest/tutorials/end_to_end.html): one patient from DICOM import to an outcome model
- [**User guide**](https://pycerr.readthedocs.io/en/latest/user_guide/planc.html): one page per area, with runnable examples
- [**API reference**](https://pycerr.readthedocs.io/en/latest/cerr.html): every module, class and function
- [**Example notebooks**](https://github.com/cerr/pyCERR-Notebooks): Jupyter notebooks grouped by topic

## Citing pyCERR

If pyCERR helps your research, please cite:

- Apte AP, LoCastro E, Iyer A, Elguindi S, Jiang J, Thor M, Oh JH,
  Veeraraghavan H, Shukla-Dave A, Deasy JO. Artificial intelligence apps for
  medical image analysis using pyCERR and cancer genomics cloud. *Med Phys*
  2026;53(11):e70701.
  [doi:10.1002/mp.70701](https://aapm.onlinelibrary.wiley.com/doi/full/10.1002/mp.70701)
- Deasy JO, Blanco AI, Clark VH. CERR: a computational environment for
  radiotherapy research. *Med Phys* 2003;30(5):979–985.
  [doi:10.1118/1.1568978](https://doi.org/10.1118/1.1568978)

and, for radiomics:

- Apte AP, Iyer A, Crispin-Ortuzar M, et al. Technical note: Extension of CERR
  for computational radiomics: a comprehensive MATLAB platform for reproducible
  radiomics research. *Med Phys* 2018;45(8):3713–3720.
  [doi:10.1002/mp.13046](https://doi.org/10.1002/mp.13046)

## Contributing

Bug reports and feature requests are welcome on the
[issue tracker](https://github.com/cerr/pyCERR/issues). To work on pyCERR, see the
[development install](https://pycerr.readthedocs.io/en/latest/installation.html#development-version)
and the [test suite](https://github.com/cerr/pyCERR/blob/main/tests/README.md).

## License

pyCERR is released under the [GNU General Public License v3.0](https://github.com/cerr/pyCERR/blob/main/LICENSE).
