# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

pyCERR (Python-based Computational Environment for Radiological Research) is a medical imaging library for processing, visualizing, and analyzing radiological data. It supports DICOM, NIfTI, and HDF5 I/O, and provides tools for radiomics, dose-volume histogram analysis, and deformable image registration.

## Development Commands

### Installation
```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[viewer,napari]" pytest flake8
```

### Running Tests
```bash
# All tests
pytest tests/

# Single test file
pytest tests/test_ibsi1_features.py

# Single test function
pytest tests/test_ibsi1_features.py::test_function_name
```

### Linting
```bash
# Syntax errors and undefined names (enforced in CI)
flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics

# Style check (max line length 127, max complexity 10)
flake8 . --count --exit-zero --max-complexity=10 --max-line-length=127 --statistics
```

### Building Docs
```bash
cd docs && make html
```

## Architecture

### Central Data Container: `PlanC`

All imaging data lives in a `PlanC` instance (defined in `cerr/plan_container.py`). It holds lists of domain objects:

- `planC.scan` — volumetric images (CT, MR, PT, US, NM)
- `planC.structure` — segmentations (RTSTRUCT, SEG)
- `planC.dose` — dose distributions (RTDOSE)
- `planC.beams` — treatment plans (RTPLAN)
- `planC.deform` — deformable registration results
- `planC.header` — metadata (version, creation date)

### Key Modules

| Module | Purpose |
|--------|---------|
| `cerr/plan_container.py` | PlanC container + all I/O (DICOM, NIfTI, H5, pickle) |
| `cerr/dataclasses/` | Domain dataclasses: `scan.py`, `structure.py`, `dose.py`, `beams.py`, `deform.py` |
| `cerr/radiomics/` | IBSI-compliant texture/radiomic features and filters |
| `cerr/contour/` | Contour processing and rasterization (polygon → mask) |
| `cerr/viewer.py` | Interactive napari-based 2D/3D visualization |
| `cerr/dvh.py` | Dose-Volume Histogram calculation |
| `cerr/registration/` | Rigid and deformable registration via ANTs (`ants_reg.py`); plastimatch paths are deprecated |
| `cerr/dcm_export/` | DICOM export (RTSTRUCT, RTDOSE IODs) |
| `cerr/utils/` | AI pipeline setup, image processing, masking, UID generation |
| `cerr/roe/` | Radiomics Outcome Explorer (dosimetric models) |
| `cerr/datasets/` | IBSI radiomics phantoms and reference values for validation |

### Typical Data Flow

```
loadDcmDir(dcmDir) → PlanC
  ├─ Scan: DICOM pixels → coordinate transforms → optionally SUV (PET)
  ├─ Structure: DICOM contour points → coordinate transform → lazy rasterization
  ├─ Dose: DICOM dose grid → coordinate transform
  └─ Beams: RTPLAN fields

PlanC → process:
  ├─ radiomics.ibsi1.computeScalarFeatures(scanNum, structNum, settingsFile, planC)
  ├─ dvh.getDVH(structNum, doseNum, planC)
  └─ registration.register.registerScans(planC, ...)   # ANTs

PlanC → export:
  ├─ saveToH5(planC, h5File)   # HDF5 serialization
  ├─ scan.saveNii(fileName)    # NIfTI export
  └─ dcm_export/               # DICOM RT export
```

### Coordinate Systems

Each `Scan` object carries three transformation matrices:
- `Image2PhysicalTransM` — voxel indices → DICOM physical space (mm)
- `Image2VirtualPhysicalTransM` — voxel indices → pyCERR virtual space
- `cerrToDcmTransM` — pyCERR virtual → DICOM physical

pyCERR's virtual coordinate system differs from DICOM's: it uses a right-handed system with `(x, y, z)` = `(col, row, slice)` ordering. Conversion happens in `convertDcmToCerrVirtualCoords()` inside each dataclass loader.

### Contour Rasterization

Structure contour points are stored as polygon vertices (DICOM format). Rasterization to binary masks is performed lazily via `cerr/contour/rasterseg.py` — masks are computed on demand, not pre-stored. Use `structure.getStructureMask3M(structNum, scanNum, planC)` to get a 3D mask array.

### Radiomics

Radiomics feature extraction is IBSI-compliant (International Biomarker Standardization Initiative). The `cerr/datasets/` directory contains the IBSI phantoms and reference values used in `tests/test_ibsi1_features.py` and `test_ibsi2_features.py` to validate correctness. Settings are passed via JSON files in `cerr/radiomics/settings/`.

## Agent skill (`skills/pycerr/`)

`skills/pycerr/` is an Agent Skills folder (`SKILL.md` + `references/` + `scripts/`) that tells
LLM agents how to use pyCERR. `SKILL.md`, `references/viewer_desktop.md` and
`scripts/check_pycerr_names.py` are edited by hand; the other files in `references/` are copies
of `docs/` made by `tools/build_pycerr_skill.py` - edit `docs/`, not the copies.

- When an API the skill names changes (a signature in its task table, a viewer method, units or
  defaults), update `SKILL.md` in the same commit.
- `python tools/build_pycerr_skill.py --check` refreshes the copies and checks every `cerr.*` name
  in the skill's code against the installed package.
- `training_data/` is private and git-ignored. Never copy its examples into `skills/`; the build
  script refuses to write a skill with examples inside the repository.

## Patient data (PHI)

Never put protected health information in tracked files: no patient names,
MRNs or record-number folder names, scan dates in paths, or institutional study
UIDs, including in commented-out paths, test fixtures, notebook outputs and
screenshots. Use the bundled phantom (`cerr/datasets`) or made-up values in
examples and tests. `cerr/scripts/` is git-ignored except for the listed example
scripts, because local analysis scripts there have held real data paths.

`tools/check_phi.py` scans for these patterns; CI runs it on every tracked file
(`python tools/check_phi.py --all`). Enable the pre-commit hook once per clone
with `git config core.hooksPath tools/git-hooks`. Do not bypass it with
`--no-verify`; mark a genuine false positive with `phi-ok` on that line.

## CI

GitHub Actions (`.github/workflows/python-package.yml`) runs linting and pytest on Python 3.9–3.13 (Ubuntu), the versions `requires-python` and the classifiers in `pyproject.toml` declare. Tests download reference data from external URLs; network access is required for the test suite.

## Branch Flow

`main` and `testing` hold the same commits. They are *not* independent lines of development: `main` is `testing`, fast-forwarded.

- **Commit work to `testing`**, never directly to `main`. A commit landing only on `main` is what makes the two diverge, and it blocks the next promotion.
- **Promote by fast-forwarding `main` to `testing`** — never by a merge commit on `main` and never by rewriting history. Promotion is always a deliberate manual step; there is no CI job or hook that syncs the branches automatically:

  ```bash
  ./tools/sync-branches.sh          # fast-forward and verify locally, pushes nothing
  ./tools/sync-branches.sh --push   # promote for real
  ```

- **The check that matters is the commit**: after a promotion, `git rev-parse main` and `git rev-parse testing` must be equal. Promotion used to create a merge commit on `main`, which left release tags unreachable from `testing`; a one-time merge of `main` into `testing` (after v2.3.2) brought the histories together so that every later promotion is a fast-forward.
- If `main` ever gains a commit that `testing` lacks, `sync-branches.sh` refuses to promote. Merge `main` into `testing` to recover, then promote again.

Never `git push --force` either branch — both are published on a public repository, and force-pushing discards other contributors' work. When a push is rejected, fetch and rebase or merge; do not force.

## Releasing

The package version is not written anywhere in the source: `setuptools_scm` derives it from the nearest git tag reachable from the checked-out commit (`vX.Y.Z` → `X.Y.Z`; commits after a tag report `X.Y.(Z+1).devN`). The release tag therefore has to sit on the commit shared by `testing` and `main`.

1. On `testing`, move the `[Unreleased]` entries in `CHANGELOG.md` under a new `## [X.Y.Z] - date` heading. Run `python tools/build_pycerr_skill.py --check` (it must report all names found) and bump the "checked against pyCERR" version in `skills/pycerr/SKILL.md`. Commit ("Release X.Y.Z") and push.
2. Promote: `./tools/sync-branches.sh --push`.
3. Tag the shared commit and publish:

   ```bash
   ./tools/tag-release.sh vX.Y.Z          # creates the tag locally, pushes nothing
   ./tools/tag-release.sh vX.Y.Z --push   # pushes the tag, which triggers the PyPI upload
   ```

`tag-release.sh` refuses to tag unless both branches are on the same pushed commit and the changelog has the section. Do not tag by hand on a commit that is only on one branch, and never move a published tag.
