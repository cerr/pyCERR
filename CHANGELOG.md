# Changelog

All notable changes to pyCERR are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- **`lungTCP` never returned**: the EQD2 loop did not advance time or update
  EQD2, so the call ran forever.
- **`getTreatmentSchedule`** always returned three full weeks for `weekday`
  schedules, whatever the number of fractions, so `lungBED` left out the
  repopulation term for e.g. 30 x 2 Gy (72.0 instead of 64.1 Gy). The
  `primershotopt` schedule returned only the first treatment day.

## [2.6.2] - 2026-12-22

### Removed

- **urOMT moved to its own package**, [urOMT](https://github.com/cerr/urOMT),
  with its history: `cerr.uromt`, `cerr.dataclasses.uromt`, the viewer's urOMT
  dialog and overlay, the `gpu` extra, the user guide and the demo notebook.
  Import it as `uromt` instead of `cerr.uromt`; there is no forwarding module. A
  planC pickled with urOMT results needs `uromt` and the one-line alias in the
  urOMT README to load. With `uromt` installed, the viewer still has
  **Tools > urOMT** and `set_uromt_overlay`.

### Added

- **Add-on tools in the desktop viewer.** Installed packages can add a tool
  through the entry-point group `cerr.viewer_tools`
  (`cerr.viewer.pycerr_gui.plugins`). The viewer has `add_tool_action`,
  `add_tool_window`, `set_result_overlay`, `clear_result_overlay` and the signal
  `sceneCleared` for them.
- `cerr.viewer.vector_overlay`: the arrow, colourwash and pathline drawing that
  the deformation-field overlay uses, formerly in `cerr.uromt.viz`.

### Changed

- **`cerr.mri_metrics.dce_mri` no longer imports `matplotlib.pyplot` when it
  is imported.** Only the plotting functions (`plotUptake`,
  `getStartofUptakeFromMeanSignal`, `plotSampleFeatures`, `collectUserInput`)
  load it, when called, so the features can be computed on a server without
  choosing a matplotlib backend.
- **`getScanOrder`, `buildConcDict` and `normalizeToBaseline` are a documented
  public API.** urOMT builds on them; their parameters and return values stay
  backward compatible (new parameters only as optional keywords at the end).
  They are listed in `dce_mri.PUBLIC_API`, described in the DCE-MRI user guide,
  and `tests/test_dce_mri_api.py` pins their signatures.
- **NIfTI voxel order is documented.** `loadNiiScan`, `loadNrrdScan`,
  `Scan.saveNii`, `Scan.getScanOrientation` and a new "NIfTI voxel order"
  section of the planC user guide explain that the default `direction='LPS'`
  reorders the voxels but not their physical positions, and that a NIfTI file
  does not record the patient position or the DICOM voxel order. To load a NIfTI
  scan in the same voxel order as one loaded from DICOM (e.g. a feet-first scan,
  which LPS would return with its columns and slice order reversed), pass
  `direction=planC.scan[i].getScanOrientation()`; `direction=''` keeps the
  file's own order, e.g. for files pyCERR wrote. Tests check both.

### Fixed

- **The deformation-field overlay works without napari.** The desktop viewer
  imports `cerr.viewer.vector_overlay` as `from cerr.viewer import
  vector_overlay`; the package's lazy napari proxy answered that name by
  importing napari, so without the optional napari extra the overlay failed.
  `vector_overlay` is now listed as a submodule, and the test that guards the
  proxy reads the submodules from disk so a new module cannot be missed again.
- **The `viewer` extra no longer installs PyQt5 5.15.12.** On Linux that
  release crashes with a segmentation fault as soon as a `QApplication` is
  created, on any Qt platform (X11, offscreen, minimal), so the desktop viewer
  could not start; Python 3.10 and newer picked it up (3.9 cannot install it).
  The `viewer` extra and `requirements.txt` now exclude 5.15.12 only, so a fixed
  later release is still used.
- **Radiomics in-plane resampling works with SimpleITK 2.6.** `imgResample3D`
  (used by `preProcessForRadiomics` for 2D/in-plane interpolation) passed a
  stray tuple as `GetImageFromArray`'s `isVector` argument. SimpleITK 2.5
  ignored it for 2D slices; 2.6 honours it and returns each slice as
  `(rows, cols, 1)`, so radiomics with in-plane resampling failed with "could not
  broadcast input array". Results are unchanged: identical to before on
  SimpleITK 2.5.8 and 2.6.0.
- **`Scan.getScanOrientation` works on single-slice scans.** It compared the
  positions of the first two slices to find the slice direction and failed with
  an `IndexError` when there was only one; a single slice has no slice order, so
  it now returns SimpleITK's orientation code.

## [2.6.1] - 2026-12-16

### Added

- **CT acquisition settings in `scanInfo`.** Each slice's `scanInfo` now keeps
  the settings radiomics reporting (IBSI, CLEAR) asks for: `convolutionKernel`,
  `kVp`, `xRayTubeCurrent`, `exposureTime`, `exposure`, `CTDIvol`,
  `spiralPitchFactor`, `singleCollimationWidth`, `totalCollimationWidth`,
  `reconstructionDiameter`, `dataCollectionDiameter`, `filterType` and
  `focalSpots`, plus `bodyPartExamined`, `protocolName`, `softwareVersions`,
  `contrastBolusRoute` and `dicomImageType` (DICOM Image Type; `imageType` still
  holds the modality). Values are per slice, since tube current and CTDIvol vary
  with dose modulation. Enhanced CT reads them from its functional groups.
  Several values, such as a Siemens kernel `I40f\2`, are joined with a
  backslash; absent tags leave `''` or NaN. The fields are saved to and loaded
  from H5 files, and `getDcmScanInfo` includes them under their DICOM names
  (unset numbers are left out rather than written as NaN).
- **MR acquisition settings in `scanInfo`.** The MR protocol details that
  radiomics reporting (CLEAR item 16) asks for are now kept per slice:
  `echoTime`, `inversionTime`, `echoTrainLength`, `numberOfAverages`,
  `pixelBandwidth`, `imagingFrequency`, `parallelReductionFactorInPlane`,
  `scanningSequence`, `sequenceVariant`, `sequenceName`, `mrAcquisitionType`
  (2D/3D), `scanOptions` (e.g. FS for fat saturation), `acquisitionMatrix`,
  `receiveCoilName` and `spacingBetweenSlices` (the slice gap is this minus the
  slice thickness). `repetitionTime` and `flipAngle` are now declared fields
  (NaN when absent). Contrast injection details (`contrastBolusVolume`,
  `contrastBolusStartTime`, `contrastFlowRate`) apply to CT and MR. Enhanced MR
  reads them from its MR functional groups, including the diffusion b-value.
  `getDcmScanInfo` also includes `MagneticFieldStrength`.

### Fixed

- **`patientPosition` is read from DICOM.** The field existed but was never
  filled, so exported CT and MR series had an empty Patient Position (0018,5100).
  It is now read on import, written on export and included by `getDcmScanInfo`.
- The `ScanInfo` docstring named `ContrastBolusAgent`; the field is
  `contrastBolusAgent`.
- **The desktop viewer no longer prints OpenGL errors on Qt's offscreen
  platform.** Offscreen Qt (`QT_QPA_PLATFORM=offscreen`, used for headless
  screenshots with `capture`) has no OpenGL, so creating the pyvista 3D widget
  printed "QOpenGLWidget is not supported on this platform" (or "Failed to
  create context"). 3D views now use the matplotlib fallback on the offscreen
  and minimal platforms, the 3D volume tool says it needs a display, and Qt's
  harmless "This plugin does not support propagateSizeHints()" message is
  filtered there. On normal desktops nothing changes.
- **RTSTRUCTs with a point at the edge of the image load.** A one-point
  contour (such as a planning system's localisation point) lying within the
  outer half pixel of the last row or column rounded to an index one past the
  end of the mask, and `generateRastersegs` stopped the whole structure set
  from loading with an `IndexError`. The rounded index is now clamped to the
  image, so the point marks the nearest edge voxel.
- **MR import no longer fails on an empty Repetition Time or Flip Angle.**
  Both tags may be present but empty; pyCERR converted them with `float()` and
  stopped with a `TypeError`. Empty values now leave NaN, and `resolveTRFA`
  treats NaN like a missing value.

## [2.6.0] - 2026-12-09

### Added

- **Safeguards against committing patient data.** `tools/check_phi.py` scans
  files for patterns real patient data leaves in code (DICOM-style names,
  record-number folders, dated study folders, institutional UIDs) and reports
  them masked. A pre-commit hook (`tools/git-hooks/pre-commit`; enable with
  `git config core.hooksPath tools/git-hooks`) runs it on staged files, and CI
  runs it on every tracked file. `cerr/scripts/` is now git-ignored apart from
  the tracked example scripts, as are `.claude/` local settings. `CLAUDE.md`
  and the development install describe the rules; `tests/test_check_phi.py`
  covers the checker and the hook.

- **NRRD dose and structure import.** `loadNrrdDose` and
  `loadNrrdStructure` complete the NRRD set beside `loadNrrdScan`; each
  passes the file to its NIfTI counterpart, which reads NRRD through the
  same SimpleITK reader.
- **`SCRR` can also add the ellipsoids it cuts each region from.**
  `paramDict['ellipsoids'] = True` adds `leftSCRR_ellipsoid` and
  `rightSCRR_ellipsoid` to `planC`; they are not part of `mask4M` or
  `labelDict`. Defaults to `False`.
- **Inter-site tumor heterogeneity features `cSE`, `cluVar` and `cluDiss`**
  (`cerr.radiomics.inter_tumor_heterogeneity.getInterTumorHeteroFeature`), ported from
  CERR's `getInterTumorHeteroFeature.m` and `computeAffMatChars.m` (Veeraraghavan et al.,
  bioRxiv 531046). Each site is split into sub-regions by k-means on patch-wise Haralick
  texture and intensity; the features describe the affinity matrix of sub-region centroids
  across sites. `randomState` seeds k-means for reproducible results.
  `getDefaultTextureParams()` uses 5 HU bins (CERR's example uses 0.05, for normalized
  images).
- **Patch-wise Haralick filter** (`texture_filters.textureByPatchCombineCooccur`, image type
  `HaralickCooccurance` in `texture_utils.processImage`), a port of CERR's
  `textureByPatchCombineCooccur.m`, checked against a brute-force per-voxel GLCM in
  `tests/test_inter_tumor_heterogeneity.py` and against ITK's
  `CoocurrenceTextureFeaturesImageFilter`. It runs in a parallel numba kernel
  (`cerr.radiomics.patch_cooccur_kernels`), fast enough for whole scans: a 512x512x100 CT
  takes about 70 s on one core with 5x5 patches (16 s within the body) and scales with
  cores. Maps are float32, as in CERR. `structureMask3M` (`processImage` setting
  `RestrictToStructureMask`) computes only the voxels of a structure, such as the body from
  `getPatientOutline`, with gray levels set by the intensities inside the structure (e.g.
  32 levels span the tumor); patches read the structure expanded by the patch radius. `numThreads`
  (`NumThreads`) sets the threads per call, up to `NUMBA_NUM_THREADS`.
- **Documentation** for both: a new user-guide page, *Inter-site tumor heterogeneity
  (cluDiss)* (`docs/user_guide/tumor_heterogeneity.rst`), describing how cluDiss is
  computed, its parameters, reproducibility, differences from the publications and the
  references; and a *Patch-wise Haralick maps* section in the texture filters guide.
  The agent skill (`skills/pycerr`) lists both.

- **urOMT user guide** (`docs/user_guide/uromt.rst`): what urOMT estimates
  from a DCE-MRI series, a synthetic example that runs in seconds, the
  contents of a stored run, per-interval maps and surface flux, pathline
  options, the desktop viewer and matplotlib views, NIfTI export, the main
  settings, and speed options (threads, FFT-friendly box, GPU).

- **User guides for IMRTP, DCE-MRI features and DICOM export.**
  `docs/user_guide/imrtp.rst` covers QIB beamlet dose calculation, the IMRT
  problem model, RTPLAN import, the IMRTP GUI, custom dose engines, lattice
  radiotherapy, and the pyRadPlan and PortPy bridges.
  `docs/user_guide/mri_metrics.rst` covers semi-quantitative DCE-MRI uptake
  features as relative enhancement or concentration, voxel-wise maps and scan
  timing, with a synthetic series whose concentration is recovered to 0.2 %.
  `docs/user_guide/dcm_export.rst` covers exporting scans, RTSTRUCT, RTDOSE,
  RTPLAN and REG, with the series options and a round-trip check. Every
  example was run.

- **Viewers user guide** (`docs/user_guide/viewers.rst`): the desktop and
  notebook viewers side by side, opening the desktop viewer (command line,
  `launch`, `show`, drag and drop), its panels, mouse and keyboard controls,
  menus and tools, the scripting API, screenshots with `capture` (offscreen
  too), refreshing after `planC` changes, and the notebook viewer. Its two
  figures are made by `docs/_figure_scripts/viewers.py`.

### Changed

- **Shorter README and a new Installation page.** The README is now a landing
  page: logo, badges, a short description and viewer screenshot, a features
  table linking to each user-guide page, a two-line install, one example, links
  to the documentation, and how to cite pyCERR. The full install details
  (extras, Qt versions, AI-model requirements, Colab, development installs)
  moved to `docs/installation.rst`, first under Getting started; the example
  snippets are covered by the quickstart and user guides. Images and links are
  absolute so the README also renders on PyPI.

- **pyRadPlan 0.9.0 is the supported version for the pyRadPlan bridge.**
  pyRadPlan 0.10 changed what its optimizer returns, which the bridge does not
  handle; the bridge's install hint and import error now name
  `pyRadPlan==0.9.0`.

- **API reference covers every module.** Added pages or entries for
  `cerr.uromt`, `cerr.dataclasses.uromt`, `cerr.imrtp.lattice`,
  `portpy_bridge`, `pyradplan_bridge`, `cerr.roe.roe_gui`,
  `cerr.radiomics.local_update` and `cerr.viewer.pycerr_gui.common`; package
  and module docstrings for the modules that lacked them; class docstrings for
  `Deform`, `Header`, `IM`, `UniformScanInfo`, `UROMT`, `ScatterParams` and
  `VMCParams`. Docstrings that rendered wrongly (missing blank lines before
  sections, `|x|` read as substitutions, unindented lists) were fixed, and the
  Sphinx build went from about 300 warnings to one (the napari viewer, which
  is not documented). `getResampledGrid`, `lawsEnergyFilter`,
  `parotidSCRRFn` and `paintSpheres` docstrings were corrected: resampling
  resolution is in cm, and lattice sphere vertices are in the scan's cm
  coordinates, not mm.
- **The pyCERR agent skill** lists urOMT in its task table and reference
  pages, and the desktop-viewer reference documents `set_uromt_overlay`.

- **Radiomics documentation lists every setting.** The radiomics guide now has a
  reference for each block of the settings file (`imageType`, `resample`, `cropToMask`,
  `padding`, `firstOrder`, `texture`, `featureClass`, `mapFeaturenamesToIBSI`), the
  key patterns of the returned features and the feature names in each class. It
  corrects `"directionality": "2D"`, which combines slices (IBSI 2.5D) rather than
  working slice by slice. The texture filters guide gives the accepted values of each
  filter parameter, and the docs home page no longer lists GLDZM, which pyCERR does
  not compute.
- **`SCRR` derives each parotid's stem-cell rich region from that side's own
  structures** (`cerr.segmentation.models.parotidSCRRFn`). `structNameDict`
  now takes one structure name per key, under `left_parotid`,
  `right_parotid`, `left_masseter`, `right_masseter` and `mandible`, replacing
  the `parotid`/`masseter`/`mandible` lists (**breaking change**). Both
  parotids and both masseters used to be merged into one mask each, and the
  mandible was split at the middle column of the image, which took the wrong
  side for an off-centre patient; the junction is now the parotid voxel
  closest to touching that side's masseter and the mandible, by distance in
  mm, with no split.
- **Structure masks import faster.** `importStructureMask` contoured every row
  and column of each slice; it now contours the mask's bounding box (padded by
  one voxel) on the slices the mask occupies and restores the row/column
  offset, giving the same contours — checked against the uncropped result on
  the shipped radiomics phantom in `tests/test_import_structure_mask.py`.
  `importNii` no longer builds a full SimpleITK image of the scan just to
  describe the grid it resamples a mask onto: the new `Scan.getSitkGeometry()`
  returns that geometry, read once rather than per file. `createSitkImage`
  casts masks straight to uint8 when the labels fit instead of going via
  int64.

### Fixed

- **The desktop viewer and the ROE GUI could not be imported after pyplot on
  a machine without a display.** Both called `matplotlib.use("QtAgg")` at
  import, which raises once pyplot is running headless, so offscreen figure
  scripts (`registration_qa.py`) and some notebook sessions failed. The switch
  is now attempted and skipped when refused; the windows build their Qt
  canvases directly, so they work either way.
- **`NbViewer.export_dvh` returned the CSV path** instead of
  `(doseAxis, table)` as documented and as the desktop viewer does. It now
  returns the tuple.
- **Docs build with Qt installed:** Qt signal attributes were documented with
  the binding's generic docstring, which is not valid reStructuredText (10
  warnings). `docs/conf.py` now skips them.
- **Viewer docstrings:** `NbViewer.refresh` says what it updates (existing
  objects, not new ones); the notebook viewer's module docstring imports from
  `cerr.viewer.pycerr_nbviewer` instead of a copied file; the skill's
  desktop-viewer reference says to use `after_load(keep_view=True)` after
  adding objects to `planC`.

- **DCE-MRI `SignalEnhancementRatio` was wrong for both signal types.** It
  is defined as (S2 - S0) / (S1 - S0), with S1 the peak and S2 the last frame.
  For RSE the curve is already S/S0 - 1, but 1 was subtracted again; for CC the
  baseline *signal* was subtracted from concentrations, so the ratio was always
  close to 1. Both now use last value over peak. On a synthetic series the RSE
  ratio went from 0.865 to the true 0.928, and the voxel-wise CC ratios from
  about 1 to the true values. Covered by `tests/test_dce_mri_features.py`.
- **`getAcqTime` messages.** It named acquisitionTime's tag as (0020,010)
  instead of (0008,0032), and printed "Skipping..." when acquisition times
  were valid and used, but nothing when it fell back to trigger time. It now
  reports the fallback only when it happens.
- **`test_dcm_export_rtstruct.py`** passed the series description under
  `'SeriesDescription'`, which the exporter ignores; it now uses
  `'seriesDescription'` and checks that the description is written.

- **RTDOSE export of doses created in pyCERR had no frame of reference.**
  `importDoseArray` left `frameOfReferenceUID` empty, so an RTDOSE exported
  from a QIB, pyRadPlan or other computed dose could not be associated with its
  CT when loaded back (`loadDcmDir` raised a `TypeError`). The dose now takes
  its associated scan's frame of reference, and `rtdose_iod.create` falls back
  to the scan's for doses saved before this fix. Covered by
  `tests/test_dcm_export_rtdose.py`.
- **`calcROIuptakeFeatures` docstring** now says it returns
  `(featureList, basePts)`.

- **Patch-wise Haralick maps** (`HaralickCooccurance`):
  - Probabilities are now the counts divided by their total, as in the scalar GLCM,
    instead of the total + 1e-5, with log2(p + 1e-10) in the entropy (about 1e-7 relative);
    features are instead set explicitly where undefined: 0 for a patch without valid
    voxel pairs (Haralick correlation was -1), and 0 for the correlations of a uniform
    patch. The cluDiss example in the docs gives the same values.
  - Feature extraction from the maps failed with `binWidth` (`KeyError: 'NumLevels'`); the
    keys now record `binwidth<w>`. A list of types or `"all"` used one map under a
    misleading key; it now raises a `ValueError` asking for a single `Type`.
  - `generateTextureMapFromPlanC` gave every map of a multi-map filter the same label;
    each scan is now labelled with the filter and map, e.g. `HaralickCooccurance_Entropy`
    (filters that return one map keep the filter name).
  - The texture guide gives each feature's formula and its scalar GLCM counterpart, the
    grey-level formulas (and how `NumLevels` differs from `binNum`), when `Directionality`
    1 adds pairs across slices, and how to extract features from the maps.
  - Validated against ITK's `CoocurrenceTextureFeaturesImageFilter`: the texture guide
    lists the conventions matched and the agreement per feature, and
    `tests/test_patch_glcm_itk.py` repeats the comparison when `itk-texturefeatures` is
    installed (skipped otherwise).
- **Radiomics settings and filters** (found while documenting every setting; regression
  tests in `tests/test_radiomics_settings_fixes.py`, IBSI-1/IBSI-2 reference values
  unchanged):
  - `"padding": {"method": "none"}` padded the volume by 3 voxels (mirror); it now pads
    nothing, like leaving the block out. A two-value padding `size` crashed; it now pads
    rows and columns only.
  - The mean filter failed for `"KernelSize": [r, c, 0]`; it now filters each slice in 2D,
    like `[r, c]`.
  - Laws `"Type": "5"` (and `"3"` in 3D) returned no kernels and `"all"` raised an
    error; each now returns every kernel of that length. Kernel names are looked up instead
    of passed to `eval`, and an invalid name raises a clear `ValueError`.
  - Gabor through `processImage` failed without `OrientationAggregation` or without a
    `Padding` entry; it now returns one map per orientation and needs no padding entry.
  - Gabor `Radius_mm` was used as a number of voxels; it is now converted from mm with the
    voxel size (rows by dy, columns by dx). Maps that set it change slightly unless the
    voxels are 1 mm.
  - A settings file without a `settings.firstOrder` block raised `KeyError`; the block is
    now optional.
  - With `"avgType": "texture"`, the GLCM/GLRLM `_StdDev` keys held the feature value;
    they are now 0, as there is one merged matrix.
  - `computeScalarFeatures` read the patient orientation for shape features from
    `planC.scan[0]` instead of `planC.scan[scanNum]`.
- **`HaralickCooccurance` feature names used the wrong directionality.**
  `ibsi1.createFieldNameFromParameters` indexed `['3d', '2d']` with `Directionality`
  directly, so 2 (2D) raised an IndexError and 1 (3D) was named 2d; it now uses the
  1: 3D / 2: 2D convention of `getDirectionOffsets`.
- **The SCRR ellipsoid and centre shift were applied to the wrong axes.**
  Semi-axes and shifts given as `x`/`y` (left-right, anterior-posterior) were
  passed to the mask's rows and columns the other way round, and the
  right-side shift was positive, moving that side medially instead of
  laterally. Spacing now comes from the LPS-oriented mask, so anisotropic
  in-plane voxels are also handled.
- **DICOM `PixelSpacing` was read and written in the wrong order.** It is
  `[between rows (y), between columns (x)]`, but `grid1Units` (delta y) was set from
  the second value and `grid2Units` (delta x) from the first; the DICOM export swapped
  them back. Scans with non-square pixels got a wrong grid: `getSitkImage`,
  `Image2PhysicalTransM`, x/y coordinates and structure masks were all off, and `getScanXYZVals`
  did not match the image. The dose transforms (`Image2PhysicalTransM`, RTDOSE export)
  had the same swap, and `dose.importNii` swapped its x and y grid intervals. Square pixels are not
  affected. `tests/test_pixel_spacing_order.py` checks all of this against SimpleITK.
- **A single-slice scan had a slice thickness 10 times too small**, and `getSitkImage`,
  `structure.createSitkImage` and `getScanSpacing` failed on it (`IndexError`, or `nan` for dz). The new
  `Scan.getSliceSpacing` gives the distance between slices, from the slice thickness for one slice.
- **A DICOM series with several image orientations no longer stops the import** with a singular
  matrix. A localizer is such a series: each orientation now becomes its own scan. Small differences
  between the orientation values of one volume (up to 0.001 per direction cosine) do not split it.

## [2.5.4] - 2026-11-19

### Added

- **Agent skill for pyCERR (`skills/pycerr/`).** A `SKILL.md` folder in the
  Agent Skills layout that LLM agents (Claude, and other tools that read the
  format) can load to use pyCERR correctly: the planC model, units and axes,
  a task-to-function table with checked signatures, DVH/radiomics/texture
  recipes, common pitfalls, the desktop viewer's scripting API, and copies of
  the user guide. `scripts/check_pycerr_names.py` flags any `cerr.*` name in a
  script that does not exist in the installed pyCERR.
  `tools/build_pycerr_skill.py` refreshes the copied docs and checks the
  skill's code against the package.

### Changed

- **Python 3.9 or newer is required** (`requires-python = ">=3.9"`, was
  `>=3.8`). Python 3.8 is end-of-life and was no longer tested; the CI matrix
  and the docs already covered 3.9-3.13. The package metadata now lists the
  supported versions, so pip on Python 3.8 picks the last release that
  allowed it instead of installing one that may not work.

### Fixed

- **`saveToH5` fails on metadata holding several strings.** `addToH5Grp` wrote
  lists and arrays with their numpy type, and h5py cannot store numpy's
  fixed-width unicode, so a DICOM export whose dose (or other object) has e.g.
  several de-identification method descriptions could not be saved:
  `TypeError: No conversion path for dtype: dtype('<U70')`. This also broke
  anything that passes planC through an `.h5` file. Text arrays are now written
  as variable-length UTF-8 and read back as `str`. Tested in
  `tests/test_h5_string_arrays.py.

- **Viewer: a scan looks cropped or shrunk after changing the layout.**
  `set_layout` (View > Layout) redrew the panes before Qt had given them their
  new sizes, so each pane kept axis limits fitted to its old size: switching
  e.g. from the default layout to "two" left the sagittal pane showing the scan
  as a small, partly cut-off box until something else redrew it (changing the
  scan or slice). The panes are now drawn again once the new layout is in place.

## [2.5.3] - 2026-11-09

### Fixed

- **RTDOSE files that reference plan beams load again.** `loadDose` compared
  the `ReferencedBeamSequence` itself with 0 (`numBeams > 0`), which raises a
  `TypeError`, so such a dose could not be loaded; it now checks
  `len(numBeams) > 0`.
- **Deformations are loaded from `.h5` files.** `saveToH5` writes
  `planC.deform`, but `loadFromH5` never read it back, so every deformation
  vector field was silently lost on a save/load round trip (`loadH5Deform`
  existed but was not called). `loadH5Deform` also iterated the items unsorted,
  so with ten or more deformations `Item_10` loaded before `Item_2`. Tested in
  `tests/test_h5_deform_roundtrip.py`.
- **Docstrings that described the wrong arguments or results** (code unchanged):
  `rotationInvariantWaveletFilter` documented Laws arguments (`filterDim`,
  `normFlag`) and a "Laws filter response"; `waveletFilter` also said it returns
  a Laws response (it returns a dict of sub-band responses); `calcNGTDM`
  documented `num_grayscale_levels`, `a` and an "NGLDM matrix" (it returns
  `s, p, Nvc`); `gaborFilter`/`gaborFilter3d` documented `lambda` (the argument is
  `wavelength`); `imquantize` documented `bin_width` (it is `binwidth`);
  `Structure.getContourPolygons`, `createSitkImage` and the module-level
  `saveJson` documented parameters they no longer take; `Structure.saveJson`
  said it writes a file and returns None (it returns the JSON string and does
  not write); `Dose.saveNii` claimed to return 0. Also completed missing
  `Args`/`Returns` sections in the radiomics, dataclasses, gamma, plan_container
  and utils modules (e.g. `gammaDose3dForScan`, `padScan`, `getWaveletSubbands`,
  `createFieldNameFromParameters`, `finterp2`, `statistics.round`, whose
  docstring now notes it is only correct for x >= -0.5).

- **Radiomics features on Laws-filtered images.** `texture_utils.processImage`
  accepts the image types `Laws` and `RotationInvariantLaws`, but
  `ibsi1.createFieldNameFromParameters` only knew `lawsconvolution`, so
  `computeScalarFeatures` raised `Invalid image type` for every settings file
  with a Laws (non-energy) filter. Both names are now accepted. Laws energy was
  not affected.
- **3D (2.5D) Gabor filter.** `texture_filters.gaborFilter3d` transposed the
  shared scan once per accumulated response, so the coronal pass filtered the
  wrong plane, and on any scan whose dimensions differ the plane responses could
  not be stacked (`ValueError: inhomogeneous shape`). Each plane is now filtered
  on its own re-oriented copy and rotated back. With several non-aggregated
  orientations, only the last one was returned; each is now returned. Results
  now equal the definition (2D Gabor per orthogonal plane, averaged) on cubes and
  non-cubes; previously they differed even on cubes. `Gabor3d` features also get
  a field name (with the plane aggregation in it), which was missing.
Both are tested in `tests/test_filtered_features_end_to_end.py` (6 tests,
fail before, pass after).

### Documentation

- **About 400 docstrings added or completed** in the viewer, IMRTP
  (PortPy/pyRadPlan bridges, QIB, beam geometry), urOMT, DICOM export, ROE,
  AI-model utilities, multi-view helpers, datasets and the dataclass factories.
  Every public function now has a summary and matching `Args`/`Returns`
  sections. Code is unchanged (verified by comparing the AST with docstrings
  stripped).

## [2.5.2] - 2026-11-06

### Changed

- **`cerr.ai_models` installs and runs models from their repositories
  instead of through `model_installer`** `model_installer` is no longer needed; `git` and
  [uv](https://docs.astral.sh/uv/) are.
  - Models can be selected by name, e.g. `ai_models.install('CT_ThoraxOARs_SMITplus')`.
    Models are logged in `cerr/ai_models/model_list.py`.
  - `install` clones the repository to `<installDir>/<model>` (or pulls it if
    already there), builds one uv environment in its `.venv` from
    `uv_config.txt` and `requirements/*.txt`, as `model_installer -p U` did,
    and installs the model's weights with the repository's `get_weights.py`
    (`weightsUrl`, `weightsFile`, or the source listed in `models.yaml`).
    Models of one repository share the clone and the environment. On macOS
    the PyTorch CUDA index is left out so that torch installs from PyPI.
  - `ai_models.run(model, installDir, userInputs)` calls the repository's
    `run_segmentation.py --model <name> --data_dir <input_path>
    --results_dir <output_path>`; other `userInputs` keys may be passed as
    `--<key> <value>`
  - `run_utils.importSeg` reads `<id>_seg.nii.gz` with the label names in
    `labels.json`, or the `<id>_<model>_RTSTRUCT.dcm` written for DICOM input.
  - Models no longer have a `run_spec.yaml`. Pre- and post-processing scripts
    in `cerr/ai_models/prep` and `post` are used when named after the model.

### Added

- **`cerr.radiomics.local_update.LocalFeatureUpdater`**: features of an ROI
  with a small box of voxels removed, without recomputing everything. The
  whole-ROI texture matrices are computed once; for each box only the part of
  each matrix the box touches is updated (GLCM, NGTDM, NGLDM from a small box
  around it; GLSZM by relabeling only the zones it touches; GLRLM by
  recounting only the runs through it). Results match
  `ibsi1.calcRadiomicsForImgType` on the reduced mask to float32 rounding;
  when the box would change the gray-level bins, it returns `None` so the
  caller recomputes in full. Intended for occlusion / leave-region-out
  analyses: about 5× faster per box than a full recompute on a 119k-voxel
  tumor. Tested in `tests/test_radiomics_local_update.py`.

### Changed

- **Faster texture feature calculation, same results.**
  - `gray_level_cooccurence.cooccurToScalarFeatures` is vectorized (no Python
    loops over gray levels and directions): 5–25× faster. Values agree with the
    previous version to about 1e-7 relative; the small differences come from
    the previous version summing marginals in float32, and the new values are
    closer to a float64 reference.
  - `neighbor_gray_tone.ngtdmToScalarFeatures` is vectorized over gray-level pairs
    (same values to 1e-15).
  - `neighbor_gray_tone.calcNGTDM` and `neighbor_gray_level_dependence.calcNGLDM`
    accumulate per gray level with one `bincount` instead of a loop over levels:
    3–4× faster. NGLDM is identical; NGTDM `s` now sums in float64.
  - `run_length.rlmToScalarFeatures` drops trailing empty run-length columns
    before computing features (same values to 1e-15, 5× faster).
  - GLCM `autoCorr` no longer uses `np.matmul`, which emitted spurious
    divide/overflow warnings with Apple Accelerate builds of NumPy.

### Fixed

- **`firstOrder.offsetForEnergy` was ignored.** `ibsi1.getRadiomicsSettings`
  tested `'offsetForEnergy' in [settings['firstOrder']]` (membership in a
  one-element list holding the dict), which is always False, so energy,
  totalEnergy and rms were computed with no offset. The setting is now
  applied. Settings with `offsetForEnergy: 0` (the IBSI configurations) give
  the same values as before; `original_settings.json` (offset 1000) now gives
  different energy, totalEnergy and rms. Tested in
  `tests/test_ibsi1_features.py::test_first_order_energy_offset`.
- **Filtered-image features depended on whether `Original` was in the
  settings.** `ibsi1.getQuantizedVolume` wrote NaN outside the ROI's bounding
  box into the array it was given, and for the `Original` image type that
  array is a view of the shared preprocessed scan. Every filter applied after
  it then filtered a scan with NaN in it, and the NaN spread through the
  filter support into the ROI. With a settings file listing `Original` and
  wavelets, 518 of 576 wavelet features on the radiomics phantom were wrong
  (NaN or shifted values); the same filters without `Original` were correct.
  `getQuantizedVolume` now works on a copy. Original-image features are
  unchanged bit for bit, and filtered features are now the same with or
  without `Original`. Settings files without `Original` (such as the IBSI-2
  configurations) are unaffected. Tested in
  `tests/test_quantize_does_not_modify_scan.py`.
- **`first_order.stats` is NaN-safe.** `range` (`np.ptp`) and `meanAbsDev`
  (`np.mean`) returned NaN when the voxel array held NaN, and `rms` and
  `medianAbsDev` divided by the total voxel count including NaN voxels. All
  four now use the valid voxels only, consistent with the other first-order
  features. Results for arrays without NaN are unchanged.
- **`register.getDvfVectors` modified the deformation it sampled.** It
  nudged the first and last z coordinates of the DVF grid by 1e-3 cm before
  interpolating, in place on the array returned by `getDVFXYZVals`, which is
  the deformation's own `zValuesV`. Each call moved the stored grid further.
  It now works on a copy; tested in `tests/test_dvf_vectors_side_effects.py`.
- **Shape axis features are real numbers.** `majorAxis`, `minorAxis`,
  `leastAxis`, `flatness` and `elongation` were returned as complex numbers
  (`92.72+0j`) because `shape.eig` used the general `np.linalg.eig` on the
  symmetric covariance of the ROI coordinates. It now uses
  `np.linalg.eigvalsh` (real, ascending) and clips rounding-level negative
  eigenvalues to 0. Values are unchanged (within 3e-16 relative on the
  radiomics phantom). Tested in `tests/test_shape_axes_real.py`.
- **RTSTRUCT export after `loadFromH5`.** `structureColor` comes back from
  HDF5 as a numpy array, which `rtstruct_iod.create` passed straight to
  `ROIDisplayColor`; pydicom 3 rejects it (`TypeError: only 0-dimensional
  arrays can be converted to Python scalars`). The colour is now written as
  plain ints, and checked per structure (it was checked on structure 0 only).
- **`finterp3` with full coordinate vectors failed silently.** It reads x and
  y as `[start, delta, end]`, but its docstring described full coordinate
  vectors; passing those made every point out of bounds, returning `OOBV`
  (e.g. an all-zero interpolated dose). The docstring now documents the real
  convention, and x/y arguments that are not 3 elements raise a `ValueError`
  explaining how to build them. pyCERR's own callers already pass
  `[start, delta, end]` and are unaffected.

The first-order, RTSTRUCT and `finterp3` fixes are tested in
`tests/test_nan_safe_stats_and_exports.py`.

## [2.5.1] - 2026-10-21

### Added

- **User-guide page on smoothing contours and masks** (`docs/user_guide/smoothing.rst`),
  comparing `smoothStructure`, `getBsplineSmoothing`, `getGaussianBlurredMask`,
  `mask.blurring` and the `polyline_smoothing` functions, with figures from
  `docs/_figure_scripts/smoothing.py`. Documentation only.

### Changed

- **`shapelysmooth` is no longer a dependency.** Contour smoothing now uses
  `cerr.contour.polyline_smoothing`, a pure-NumPy module with `taubin_smooth`,
  `chaikin_smooth` and `catmull_rom_smooth`. Taubin and Chaikin give the same
  results as shapelysmooth.
- **The B-spline step of `structure.getBsplineSmoothing` is now
  `polyline_smoothing.bspline_smooth`**, so it can be used on a single
  contour. `getBsplineSmoothing` keeps its name, location and arguments, and
  its results are unchanged.

### Fixed

- **The desktop viewer no longer prints `QWidget::repaint: Recursive repaint
  detected` and `QWidget::paintEngine: Should no longer be called`** on
  Windows and Linux. After each redraw the crosshair was blitted from inside
  the canvas's own paint event; the lines are now drawn into the frame being
  painted instead. Moving the crosshair still uses fast blitting.
- **Desktop viewer: structure check-boxes have a white frame**, so they are
  visible on the black structure list.
- **Importing several NIfTI segmentations in one session now reads all labels
  of each file.** `pc.loadNiiStructure` and `structure.importNii` had a shared
  `labels_dict={}` default that the first call filled in, so later calls
  without label names imported only the first file's labels. In the desktop
  viewer, after dropping a file with only label 1, every later segmentation
  drop imported only label 1. The default is now `None`, and label names are
  built for each file.
- **The napari viewer's NIfTI structure export writes the selected
  structures.** It passed structure indices as label-dict keys, but
  `saveNiiStructure` expects structure names, so the exported file was empty.
  Structures with the same name share one label.
- **`structure.getGaussianBlurredMask` and `mask.blurring(..., filtType='gaussian')`
  work again.** `getGaussianBlurredMask` called `mask.gaussianBlurring`, which
  had been renamed to `blurring`, and the Gaussian path of `blurring` failed
  with `UnboundLocalError`. Both failed on every call.
- **`structure.getBsplineSmoothing` no longer fails on contours that repeat a
  point.** scipy's `splprep` raised `ValueError: Invalid inputs` when a contour
  had the same point twice in a row, as in the bundled
  `radiomics_phantom_dicom/pat_1` GTV. `bspline_smooth` now drops repeated
  consecutive points before fitting; contours without repeats give the same
  result as before.
- **Catmull-Rom smoothing of open contour pieces uses the standard end
  points.** shapelysmooth built the phantom end points as `2·p0 + p1` and
  `2·p_last`, which distorted the first and last segments and made them depend
  on where the contour sits in space. `catmull_rom_smooth` now uses
  `2·p0 − p1` and `2·p_last − p_prev`. With the default settings of
  `smoothStructure`, smoothed contours move by under 0.01 cm.

## [2.5.0] - 2026-10-20

### Added

- **User-guide pages for consensus contours, segmentation metrics, patient
  outline and couch removal, AI model inference with pre- and post-processing,
  registration QA, and texture filters**, each with worked examples and
  figures generated from the bundled data by scripts in `docs/_figure_scripts`.
  Documentation only.
- **`cerr.contour.structure_metrics` compares two segmentations.**
  `compareStructurePair(ref, test, planC)` returns Dice, Jaccard, sensitivity,
  PPV, Hausdorff distance and its 95th percentile, mean surface distance,
  surface Dice at 1, 2 and 3 mm, volumes, centre-of-mass distance and the
  added path length (APL). `compareMasks` does the same for two masks, with
  `getSpacingMm` giving the voxel spacing in the order of the mask axes, and
  `addedPathLength` returns APL in total and per slice. APL follows the MAITE
  definition (reference contour more than a tolerance, 1 mm by default, from
  the test contour; whole contours on slices where only one structure exists),
  with inner contours treated as holes. `shapely` is now a declared
  dependency (it was already installed through `shapelysmooth`).
- **`ants_reg.calcVectorFieldAnts` samples an ANTs registration as a
  deformation vector field** on the fixed scan's grid and adds it to
  `planC.deform`, so `register.getDvfGrid`, `register.getDvfVectors` and the
  viewer's DVF overlay work with ANTs registrations. Also importable from
  `cerr.registration.register`.
- **`mask.getCouchLocationHough` takes a `seed`** (default 0) for its randomised
  line search, so couch detection and `getPatientOutline` are reproducible.
  Pass `seed=None` for the previous behaviour.

### Changed

- **Registration uses ANTs by default.** `register.registerScans` now registers
  with ANTs (`registrationTool='ants'`), mapping `deforAlgorithm` 'rigid',
  'affine' and 'bsplines'/'deformable' to the ANTs `Rigid`, `Affine` and
  `antsRegistrationSyNQuick[s]` presets; any other value is passed to ANTs as
  the preset. `warpScan`, `warpStructures` and `warpDose` apply ANTs transforms
  and NIfTI/MHA vector fields with ANTs and rigid transforms directly;
  `calcVectorField` and `calcJacobian` (now `tool='ants'` by default) work on
  ANTs registrations. ANTs remains an optional extra:
  `pip install "pycerr[ants]"`.

### Deprecated

- **plastimatch.** `registrationTool='plastimatch'`, `calcJacobian(...,
  tool='plastimatch')` and warping plastimatch B-spline transforms still work
  but issue a `FutureWarning`; plastimatch support will be removed in a future
  release.

### Fixed

- **`calcJacobian` returned `None`** for a deform object without a vector-field
  file instead of reporting the problem. It now raises `ValueError`.
- **The Sobel filter failed on 3D scans** (`convolve2d` given a 3D array). It
  now filters each slice.
- **The wavelet `Level` setting was ignored**: `processImage` checked for
  `'level'` but read `'Level'`, so the level was always 1. Both spellings are
  now read, and levels above 1 are computed. This needed a fix to the 2D
  stationary wavelet transform (`texture_filters.swt2`), which used the
  level-1 filter length and upsampled the filters twice per level, so levels 2
  and above were wrong; it now matches PyWavelets' `swt2` at every level.
  Level-1 results are unchanged.
- **`LawsEnergy` raised `NameError` without a `Padding` entry** in its
  parameters. It now defaults to no padding of the Laws response.
- **`getDvfGrid` and `getDvfVectors` raised an unrelated `ValueError`** for a
  deform object with no sampled vector field (ANTs, B-spline, rigid). They now
  say so and name the function that samples one.
- **`getPatientOutline` overwrote parts of the array passed to it.** It now
  works on a copy.
- **`ai_models.run_utils.listInputs` listed no model arguments** for models
  whose pre-processing runs as a subprocess: it read
  `execution.single.arguments` while the runner reads `execution.arguments`.
  It now reads the same place, with the old one as a fallback.
- **The error for a missing `model_installer` suggested
  `pip install pyCERR[model_installer]`**, an extra that does not exist. It now
  gives the GitHub install command.

## [2.4.1] - 2026-10-20

### Fixed

- **`image_proc.resizeScanAndMask` returned wrong output grids, so a resized
  scan imported back into planC did not line up with the original.** For
  `padorcrop3d` / `pad3d` the x and y vectors had the wrong length (the padding
  was halved, and row and column padding were swapped) and started half a voxel
  off; for `bilinear`, `bicubic` and `nearest` the coordinates were scaled about
  the origin instead of spanning the input's extent, and y ran the wrong way.
  The grids now give the position of every output voxel, so resized scans and
  masks register with the input. The bundled CT lung OAR model, which pads to
  512 x 512, gets the same arrays as before with a grid corrected by up to half
  a voxel.
- **`resizeScanAndMask` crashed for several options.** Cropping (`unpad3d`, or
  `padorcrop3d` to a smaller size) raised `TypeError`; `padorcrop3d` with
  `preserveAspectFlag=True`, the interpolating methods with
  `preserveAspectFlag=True`, and the interpolating methods with a
  single-structure mask raised as well. `padorcrop3d` now pads or crops rows
  and columns independently, and padding to a size and cropping back returns
  the original array.
- **`resizeScanAndMask` rescaled integer scans** when interpolating
  (`bilinear`, `bicubic`, `nearest`): skimage converted them to the 0-1 range.
  Intensities are now kept.

## [2.4.0] - 2026-10-16

### Added

- **`MOHx` and `MOCx` accept the cutoff as an absolute volume**, through a
  `volumeType` argument matching `Dx`: `volumeType=1` (default) reads the
  cutoff as a percentage of the structure, `volumeType=0` as cc. For example,
  `dvh.MOHx(doseBinsV, volsHistV, 2, 0)` is the mean dose of the hottest 2 cc.
- **Desktop viewer: File > Clear scene** (Ctrl+Shift+N) unloads all scans,
  structures and doses and closes the tool windows, so the next import starts a
  new planC instead of adding to the current one. Also callable as
  `viewer.clear_scene()`.

### Changed

- **Desktop viewer: Refresh from planC moved from the Tools menu to the File
  menu**, next to Clear scene.
- **Desktop viewer: with more than 30 structures in planC, structures start
  unchecked** (hidden) instead of all shown, so opening a large plan no longer
  rasterizes every structure first. On a 98-structure head-and-neck plan the
  viewer opens in 1.5 s instead of 53 s. Structures added after loading (e.g.
  saved from contouring) still start checked. The limit is
  `PyCerrViewer.MAX_DEFAULT_ON_STRUCTS`.
- Desktop viewer: the scan's default window and colorbar range are computed in
  one pass over a sample of at most 2 million voxels instead of two exact
  percentile passes over the whole volume.
- **The Qt GUIs run on Qt6 as well as Qt5.** `cerr.viewer.pycerr_gui`, the
  ROE GUI (`cerr.roe.launch`) and the IMRTP GUI now import Qt through
  [qtpy](https://github.com/spyder-ide/qtpy) instead of PyQt5 directly, and use
  matplotlib's binding-neutral `QtAgg` backend instead of `Qt5Agg`. They run
  with PyQt5, PyQt6, PySide2 or PySide6. qtpy takes the first binding it finds
  (PyQt5 before PyQt6); set `QT_API=pyqt6` to choose. The Qt5-only idioms (unscoped enums,
  `exec_()`, `pyqtSignal`, `QMouseEvent.pos()`) are replaced by forms that
  work on both. The `viewer` extra now installs `qtpy` plus PyQt5, or PyQt6 on
  aarch64 Linux, where PyQt5 has no wheel, so `pip install "pycerr[viewer]"`
  now works on ARM Linux too.
- **The `MOHx` / `MOCx` cutoff argument is renamed from `percent` to
  `volCutoff`, and their ROE model parameters to `volCutoff` and `volType`**,
  the names `Dx` uses. Calls that pass the cutoff positionally are unaffected.
  A model file still using the `percent` key now raises a `ValueError` naming
  the new keys, instead of a `KeyError`.
- `MOHx` and `MOCx` raise `ValueError` for a cutoff outside 0-100 percent,
  a cutoff larger than the structure volume, or an empty histogram, instead of
  returning 0.
- **`rasterseg.getStrMask` is about 18x faster** (98 structures of a
  512x512x386 head-and-neck CT: 46.5 s down to 2.5 s; median per structure
  128 ms down to 8 ms). It now writes the raster segments straight into the
  3-D mask instead of placing a stack of slices with fancy indexing, which
  alone took 40 s. `raster_to_mask` no longer loops over segments in Python.
  Both return exactly the same masks as before.
- **Behaviour change: `loadNiiScan` now reorients NIfTI scans to LPS by
  default** (`direction='LPS'`; it used to be `''`), so they come in with the
  same `imageOrientationPatient` as axial DICOM, `[1,0,0,0,1,0]`, and display
  the right way up in `pycerr_gui`. Before, a file stored RAS-style showed
  rotated 180 degrees. Physical coordinates are unchanged, but **scan arrays
  loaded from such a NIfTI may now be flipped** relative to earlier releases
  (rows and columns reversed for RAS files). Pass `direction=''` (or `None`) to
  keep the file's own voxel order. The registration helpers, `loadScanFromDB`
  and the AI-model pipelines pass `direction=''` explicitly, so their scans and
  exported masks keep the input file's grid. 4-D NIfTI scans are reoriented one
  volume at a time, since SimpleITK's `DICOMOrient` handles 3-D images only.

### Fixed

- `loadNiiDose` decided the slice order of the dose from `planC.scan[0]`
  instead of the associated scan, so a dose attached to any scan other than
  the first could come in with its slices reversed when scan 0 had a different
  slice order (for example a single-slice scan).
- `loadNiiStructure` did not resample 4-D label maps onto the associated scan,
  so their masks lined up only when the file shared the scan's exact grid and
  orientation. They are now resampled like 3-D label maps.
- **`MOCx` returned 0 whenever the coldest dose bin held more than the
  requested fraction of the volume**, e.g. MOC5 of a homogeneously irradiated
  structure, or of an organ with a low-dose plateau outside the field. The value
  looked like a plausible dose rather than an error.
- **`MOHx` and `MOCx` averaged the wrong volume.** The bin straddling the
  cutoff was included whole by `MOHx` and dropped whole by `MOCx`, so the
  averaged volume depended on how much volume shared that bin: MOH20 of a
  structure with 10% at 60 Gy and 90% at 10 Gy averaged the whole structure
  and returned 15 Gy instead of 35 Gy. Both now take exactly the requested
  volume, counting only the needed fraction of the boundary bin, which leaves
  only the half-bin resolution shared by all histogram metrics. Results on
  smooth dose distributions with fine bins change little (the user guide
  examples move by up to 0.03 Gy); results where much volume shares one bin
  can change substantially. MATLAB CERR's `calc_MOHx` / `calc_MOCx` use the
  previous logic, so the two now differ for these metrics.

## [2.3.3] - 2026-10-15

### Added

- **User guide in the Sphinx documentation.** New pages under `docs/`: a
  Quickstart, an end-to-end tutorial, the `planC` data model and coordinate
  systems, and guides for DVH metrics, outcome models (ROE), radiomics,
  registration and segmentation, each with worked examples and figures. The
  figures are generated from the bundled lung phantom by the scripts in
  `docs/_figure_scripts` (`python docs/_figure_scripts/make_all.py`); the
  dosimetry pages use a synthetic dose because no RTDOSE is bundled.
- **`Example:` sections in the docstrings of 32 commonly used functions**
  (import/export, DVH, outcome models, radiomics, structure operations,
  registration), and corrected argument descriptions for `dvh.getDVH`,
  `dvh.Dx`, `dvh.Vx`, `importScanArray`, `importStructureMask` and
  `registerScans`. Documentation only.
- **API reference pages for `cerr.gamma`, `cerr.contour.structure_consensus`,
  `cerr.segmentation` and `cerr.ai_models`**, which were missing. The docs
  build now also needs `sphinx-copybutton` and `pyyaml`
  (`docs/requirements.txt`).
- **`Scan.isSUV(suvType='BW')`**, which reports whether a scan actually holds
  SUV of the given normalization. When `convertToSUV` cannot convert an image
  the scanner already normalized (Units `GML` or `CM2ML`), the values it leaves
  behind are still an SUV, just of the scanner's normalization, so checking the
  units cannot tell a failed conversion from a successful one. `isSUV` checks
  the units and the SUV type recorded on every slice.
- **`SUVConversionWarning`** in `cerr.dataclasses.scan`, a `UserWarning`
  subclass issued on every path where `convertToSUV` cannot produce the
  requested SUV. Pipelines that must not continue without SUV can escalate it
  with `warnings.simplefilter('error', SUVConversionWarning)`. Warnings that
  only report an assumption made during a successful conversion, such as an
  administration date inferred from the acquisition date, remain plain
  `UserWarning`s.

### Changed

- **Promotion from `testing` to `main` is now a fast-forward, and release
  tags go on the commit both branches share.** Promotion used to create a
  merge commit on `main`, and releases were tagged there, so the tags were
  not reachable from `testing`: builds and editable installs from `testing`
  reported a stale version (`2.1.1.devN` after 2.3.2 had shipped). A one-time
  merge of `main` into `testing` joined the histories;
  `tools/sync-branches.sh` now fast-forwards `main` and refuses to promote if
  `main` has commits `testing` lacks. The new `tools/tag-release.sh vX.Y.Z`
  tags the shared commit after checking that both branches are on it and
  that the changelog has the section. Published packages are not affected;
  existing tags are unchanged.
- **`convertToSUV` refusal messages now say what was left behind.** Each ends
  by stating that the scan is left unconverted. When stored `GML` values cannot
  be converted, the message names the normalization that remains (for example
  "SUVbw not computed ... so the values remain SUVibw"). The message for
  unsupported units now names the units instead of listing only `BQML` and
  `CNTS`. Code that matched on the previous message text should match on
  `SUVConversionWarning` instead.

### Fixed

- **PET SUV refused for series whose Series and Acquisition Time differ only
  by rounding.** With Decay Correction `START` and no vendor private scan
  start datetime, the Acquisition DateTime is used as the scan start when it
  equals the Series DateTime, but the comparison was exact. A Series Time
  stored with fractional seconds (`154441.359`) against a truncated
  Acquisition Time (`154441`) therefore fell through to back-computing the
  scan start from frame timing, which needs Actual Frame Duration; when that
  was empty, `convertToSUV` warned and left the scan unconverted. The two are
  now treated as identical within 1.0 s, the tolerance the IBSI-SUV manual
  uses for rounding mismatches (`ACQ_SERIES_TOLERANCE_SECS`). Such series
  that did have Actual Frame Duration were previously converted using the
  back-computed scan start; they now use the Acquisition DateTime directly,
  so their SUVs may shift slightly.

## [2.3.2] - 2026-10-09

### Fixed

- **Shape features were wrong with in-plane resampling and a non-zero
  `resolutionZCm`.** With `inPlane: "yes"` only x and y are resampled, but the
  output grid was still built from `resolutionZCm`. When that differed from
  the slice spacing, the structure was squashed (or stretched) along z:
  `shape_volume`, `shape_filledVolume` and `firstOrder_totalEnergy` were off
  by the ratio of the two spacings, and the axis lengths, surface area,
  3D / sagittal / coronal diameters, sphericity, compactness, flatness and
  elongation were wrong as well. Other first-order features and the texture
  features (GLCM, GLRLM, GLSZM, GLDM, NGTDM) were not affected. In-plane
  resampling now always keeps the scan's slice spacing. `inPlane: "yes"` with
  `resolutionZCm: 0`, as in the IBSI settings files, was already correct.
- **The sample `original_settings.json` triggered the above.** It combined
  `inPlane: "yes"` with `resolutionZCm: 0.1`; for 3 mm slices the reported
  shape volume was a third of the true value. `resolutionZCm` is now `0`.
  **Re-extract shape features and total energy computed with this file.**
- **`dosimetric_models.runFromPredictors` failed for LKB models.** `LKBFn`
  did not use a supplied gEUD, so `runFromPredictors('Rectal bleeding (grade
  2+)', {'Rectum gEUD': 70})` raised `UnboundLocalError`.
- **`dvh.medianDose` was not a volume-weighted median.** It returned the
  middle of the non-empty dose bins regardless of how much volume each held.
  It now returns the dose at which half of the structure volume is reached,
  in agreement with `Dx(doseBinsV, volsHistV, 50, 1)`. Values returned by
  `medianDose` change for any non-symmetric DVH.

- **The `importDoseArray` docstring named a `doseInfo` key that is ignored.**
  It said the dictionary takes `'units'`; keys are `Dose` attribute names, so
  the one that sets the dose units is `'doseUnits'`. The docstring also said
  the function returns a planC with a scan imported; it imports a dose.
  Documentation only.

### Changed

- **`saveToH5` writes the whole `planC` by default.** Called without index
  lists it used to write a file with no scans, structures or doses. The
  defaults are now "all"; passing lists still selects a subset, and an empty
  list writes none of that type.

## [2.3.1] - 2026-10-09

### Fixed

- **`saveToH5` failed for structures with more than one contour on a slice.**
  Rings (an outer and an inner contour) and multi-part structures raised
  `ValueError: Unable to ... create group (name already exists)`, because the
  `segments` group was created once per contour instead of once per slice.
  Such structures now save and reload with identical masks. Files written
  for single-contour structures are unchanged, and existing HDF5 files load
  as before.

## [2.3.0] - 2026-10-09

### Added

- **Outcome models can be evaluated from pre-computed predictors.**
  `cerr.roe.dosimetric_models.runFromPredictors(modelFile, predictors)` takes
  a model name, JSON path or parameter dict plus a `{name: value}` dict and
  returns the model output without a `planC`. Dose metrics are named
  `"<structure> <metric>"` (e.g. `"Esophagus meanDose"`) and must already be
  fractionation-corrected if the model requires it; patient predictors use
  their parameter name (e.g. `"concurrentChemo"`). In a model file, a numeric
  `val` on a dose metric is likewise used as given instead of being computed
  from the DVH.

### Fixed

- **`parseDcmHeader` read PatientName into the PatientID column.** The tag list
  had Patient's Name (0010,0010) twice, so `loadDcmDir` never used Patient ID
  (0010,0020) when grouping files into scans. Files that share a patient name
  but have different patient IDs are now kept apart by ID as well as by their
  study and series UIDs.
- **A dose imported from NIfTI could not be exported.** `Dose.saveNii` (and
  `getSitkImage`) raised `IndexError` for a dose loaded with `loadNiiDose`,
  because the import did not store the image orientation and position. They
  are now set on import, and the dose round-trips with the same values and
  grid.
- **"Bronchial toxicity (Grade 5)" skipped its fraction-size correction.** The
  model file spelled `correctionType` as `"fsize"`, which was not recognised,
  so the model was evaluated on the uncorrected dose. It is now `"frxSize"`
  and the correction to 2 Gy fractions (alpha/beta = 3) is applied. Results
  for this model change whenever the input fraction size is not 2 Gy.
- **`cerr.roe` could not be imported without the `viewer` extra.** The package
  loaded the ROE GUI on import, so `from cerr.roe import dosimetric_models`
  failed with `No module named 'PyQt5'` on a base install (since 2.2.1, when
  PyQt5 became optional). The GUI is now loaded only by `cerr.roe.launch()`.
- **`cerr.ai_models` could not be imported on a base install.** It reads the
  models' `run_spec.yaml` with PyYAML, which was not a declared dependency and
  was present only when another package pulled it in. `pyyaml` is now a core
  dependency.
- **The `loadNiiScan` docstring gave `'HFS'` as an example `direction`.** The
  value is a 3-letter orientation code such as `'LPS'` or `'RAS'`; a patient
  position like `'HFS'` raises an error. Documentation only.

### Changed

- **Outcome models no longer assume a value for clinical predictors.** In the
  built-in model files, patient predictors that defaulted to `0` ("No",
  "Male", ...) are now unset, and `dosimetric_models.run` raises
  `ValueError: No value supplied for predictor(s): ...` until they are
  provided. Set `model['parameters'][name]['val']` on the parameter dict
  before calling `run`, or pass the values to `runFromPredictors`. Affected
  models: Esophagitis (Huang), Esophagitis (Wijsman), Pneumonitis (Appelt)
  and Xerostomia (grade 2+).
- **`dosimetric_models.get_corrected_dvbins` is renamed `getCorrectedDVbins`.**
  The old name is removed; update any code that calls it.
- **Model parameter files list dose metrics per structure.**
  `parameters.structures` is now a dict of
  `{structure: {metric: {"val": ..., "weight": ..., "params": ...}}}` in every
  built-in model, including the two that used a bare structure name
  (Pneumonitis (Appelt) and Rectal bleeding (grade 2+)). For the LKB model
  (Rectal bleeding), the volume parameter `n` moves from the top level into
  the `gEUD` metric's `params`. Custom model files in the old layout need the
  same change.
- **Dose metrics in model files are looked up by name, not evaluated as
  code.** A metric must be one of `meanDose`, `minDose`, `maxDose`, `Dx`,
  `Vx`, `gEUD`, `MOHx` or `MOCx`. `dosimetric_models.run` also works on a copy
  of a parameter dict passed to it, so the caller's dict is not modified.
- **Outcome-model tests are reorganised.** `tests/test_roe_models.py` is
  replaced by `tests/test_dosimetric_models.py`.
- **`loadDcmDir` raises `FileNotFoundError` for a path that does not exist.**
  It used to return an empty `PlanC`, so a mistyped path surfaced later as an
  unrelated `IndexError`. An existing directory with no DICOM files still
  returns an empty `PlanC`. A single file path containing spaces is now
  accepted as one file instead of being split on the spaces.

## [2.2.3] - 2026-09-28

### Changed

- **Faster GLRLM and GLSZM.** `calcRLM` walks all runs of every grey level
  together along flat-index strides, visiting each voxel once per direction
  instead of once per level. `calcSZM` labels the zones of all levels in a
  single `skimage.measure.label` pass, and `szmToScalarFeatures` drops empty
  zone-size columns before building its temporaries. Both matrices are
  identical to 2.2.2; about 10x faster on the IBSI 1 phantom.

## [2.2.2] - 2026-09-28

### Fixed

- **GLCM sum entropy dropped the p(x+y) = 2 term.** The emptiness check on the
  indices of grey-level sum 2 used `np.any`, and the only cell with that sum
  sits at index 0, so the term p(1,1)·log₂p(1,1) was left out whenever the
  lowest grey level neighboured itself. Sum entropy was underestimated for
  such structures. The same check in the difference-entropy loop is fixed too.
- **NGTDM contrast skipped grey-level shifts.** The contrast double sum
  skipped shift *k* whenever grey level *k* was empty, which dropped valid
  pairs for any structure with empty grey levels (typically homogeneous
  organs with fixed bin number).
- **NGTDM level probabilities now follow IBSI.** `p` counted every voxel in
  the structure but was normalised by the number of voxels with a valid
  neighbourhood (N<sub>v,c</sub>), so it could sum to more than 1 in 2D/2.5D.
  It now counts only voxels with at least one neighbour. All NGTDM features
  can change slightly for 2D/2.5D calculations. With both NGTDM fixes, contrast
  matches the IBSI 1 consensus values for configurations A, B and C.

### Changed

- **`polyFill` is vectorized**, 3-23x faster on typical contours, with
  pixel-identical output (checked against the previous implementation in
  `tests/test_poly_fill.py`). Contours extending past the image edge are now
  clipped; previously they raised `IndexError` past the far edge and wrapped
  around at negative indices.
- **`importStructureMask` pads a uint8 mask** instead of an int64 copy,
  cutting its memory use 8x. Output is unchanged.

## [2.2.1] - 2026-09-26

### Changed

- **The Qt desktop viewer's dependencies are now an optional extra.** `PyQt5`,
  `pyvista` and `pyvistaqt` moved out of the base install into
  `pip install "pycerr[viewer]"`. PyQt5 publishes no aarch64 Linux wheel, so
  `pip install pycerr` on arm64 Linux (Apple Silicon Docker images, ARM
  servers) tried to build it from source and failed for want of `qmake`.
  Everything that does not draw a Qt window is unaffected: the Python API,
  batch/headless processing in containers, and the Jupyter viewer
  (`cerr.viewer.pycerr_nbviewer`), which uses `ipywidgets` + matplotlib and
  keeps `ipywidgets` as a base dependency. Launching the desktop viewer without
  the extra now raises an ImportError naming the install command instead of
  `No module named 'PySide2'`.

## [2.2.0] - 2026-09-17

### Added

- **Deformation vector field display in pyCERR-GUI**, in the Registration QA
  tool (Tools > Registration QA). A stored `planC.deform` is drawn as a quiver
  on all three 2D views and in the 3D scene - the counterpart of the napari
  `Vectors` layer that `showNapari(..., vectors_dict=...)` builds. Arrows can be
  drawn at true 1:1 scale (a 3 mm displacement is a 3 mm arrow) or normalized to
  the field of view; sampled at a chosen resolution, restricted to a structure
  or to its surface, with the median (bulk) displacement optionally subtracted
  to leave the local deformation; and coloured by `length`, `|dx|`, `|dy|`,
  `|dz|` or their signed forms, in mm. Scriptable via
  `PyCerrViewer.set_dvf_overlay()` / `clear_dvf_overlay()` and the new
  `deform`/`dvf_*` keywords of `start_reg_qa()`. Only deformations that carry a
  vector field (`deformOutFileType` `'dvf'` or `'vf'`) are offered - a rigid,
  ANTs or B-spline-coefficient transform has no per-voxel displacements.
- `cerr.dataclasses.deform.hasDvfMatrix()` and `DVF_FILE_TYPES`, the shared
  check for whether a `Deform` carries a sampled vector field.
- `cerr.registration.register.getDvfGrid()`, which samples a `Deform` on a
  regular grid as three dense component arrays in pyCERR virtual cm - the grid
  twin of `getDvfVectors()`, which returns the same vectors scattered, and
  taking the same `outputResV` / `structNum` / `surfFlag` controls. The shared
  DICOM-LPS-mm to virtual-cm conversion is now `dvfToCerrVirtual()`, used by
  both.
- **Enhanced PET Image import** (SOP Class `1.2.840.10008.5.1.4.1.1.130`).
  Functional-group macros are now resolved through `getFunctionalGroupItem()`,
  which reads the Per-Frame Functional Groups Sequence first and falls back to
  the Shared Functional Groups Sequence, per the DICOM rule that a macro appears
  in exactly one of the two. This covers Plane Position, Plane Orientation,
  Pixel Measures, Pixel Value Transformation, Real World Value Mapping and
  Frame VOI LUT. Previously the parser read these only from the per-frame group
  and raised `AttributeError` on `PlaneOrientationSequence` for any encoder that
  placed orientation in the shared group.
- **`suvType='AS_STORED'`** in `Scan.convertToSUV()` and the `loadDcmDir`
  options, which keeps the normalization the scanner already applied instead of
  converting to body weight. Because the result then depends on the acquisition
  protocol rather than on the request, it should not be used to pool
  measurements across a cohort.
- Datetime helpers `parseDcmDateTime()`, `parseDcmTimeOfDay()` and
  `combineDcmDateAndTime()` for DICOM DA/TM/DT values, including fractional
  seconds and UTC offsets.
- `getDecayReferenceDateTime()`, `getAdministrationDateTime()` and
  `getAverageCountRateTime()`, implementing the scan-start and average
  count-rate-time strategies from the IBSI-SUV manual.
- `getSuvNormalizationFactor()`, providing the body weight, lean body mass
  (Morgan, James/Morgan, Janmahasatian), ideal body weight and body surface
  area factors in one place.
- `ScanInfo` fields required by the above: `frameReferenceTime`,
  `actualFrameDuration`, `decayFactor`, `injectionDateTime`,
  `petDecayCorrected` and `frameAcquisitionDateTime`.

### Changed

- **SUV computation now follows the
  [IBSI-SUV manual](https://oncoray.github.io/suv_computation/suv.html).**
  Stored values are brought to a body-weight SUV through an explicit
  decay-correction reference datetime rather than time-of-day arithmetic.
- **Images the scanner already normalized are re-scaled rather than passed
  through.** When Units are `GML` or `CM2ML`, the normalization recorded in SUV
  Type (0054,1006) is divided out and body weight re-applied. Previously such
  images were returned as stored, so an image normalized by lean body mass,
  ideal body weight or body surface area was reported as though it were
  SUVbw.
- **`suvType` is now always a concrete type.** It defaults to `'BW'`; `None`
  and `''` are rejected with `ValueError` as ambiguous, since they cannot be
  distinguished from an unset option and guessing between body weight and the
  stored normalization would silently change the values. Unrecognized types
  raise instead of failing quietly.
- **Missing or invalid attributes now warn and leave the scan unconverted**
  instead of returning a value derived from incomplete metadata. This applies
  to absent patient weight, radionuclide total dose, half life, frame duration
  and unusable units.
- Patient's Weight of 1000 or greater is interpreted as grams, and Patient's
  Sex of `'O'` uses the mean of the sex-specific factors for the normalizations
  that require one.
- `Scan.convertToSUV()` and `loadDcmDir()` documentation now describes
  `suvType` in terms of the requested output normalization rather than the
  value stored in the file, and lists the full set of supported types.

### Fixed

- `cerr.dataclasses.structure.getJsonList()` / `saveJson()` raised
  `TypeError: Unexpected type int64` on any structure given a default color -
  those imported from NIfTI or a mask, smoothed with B-splines, or read from an
  RTSTRUCT without `ROIDisplayColor`. `getColorForStructNum()` now returns
  native ints, and the JSON encoders convert numpy scalars, arrays and pydicom
  sequences, so structures restored from HDF5 or pickles serialize too.
- `cerr.registration.register.getDvfVectors()` raised `AttributeError` when
  `structNum` was omitted, although the argument is documented as optional: the
  structure mask was built before the check that needs it.
- DICOM CT import raised `TypeError` when a series had no `SliceThickness`
  (0018,0050) value. `parseScanInfoFields()` now falls back to
  `SpacingBetweenSlices`, matching the guard in `loadSortedScanInfo()`.
- **Scan start datetime resolution when `DecayCorrection` is `START`.** The
  reference time is now taken, in order of decreasing reliability, from the
  vendor private scan start datetime (Siemens `0071,1022`, GE `0009,100D`) or
  Decay Correction DateTime (`0018,9701`); from the Acquisition DateTime when
  it equals the Series DateTime; and otherwise by back-computation from the
  frame timing attributes, using `t_acq - dt` for GE and `t_acq + T_ave - dt`
  for other manufacturers. Previously Series Time was used, falling back to the
  earliest Acquisition Time whenever that was earlier, which produced incorrect
  SUVs for series whose Series Time had been shifted during processing.
- **Uptake periods spanning midnight, and administration dates inconsistent
  with the acquisition date.** All time arithmetic now carries a date
  component; previously it used seconds since midnight, so an administration on
  the preceding day produced a decay factor several orders of magnitude too
  small.
- **`DecayCorrection` of `NONE`.** The administered dose is now corrected to the
  frame measurement time `t_acq + T_ave`. Previously no correction was applied
  at all, leaving the result wrong by the whole uptake decay factor.
- **Contour matching for multi-frame images.** Every frame of a multi-frame
  image shares one SOP Instance UID, so a referenced SOP Instance UID cannot
  identify a slice. Contours now fall back to matching by z-coordinate when the
  UID does not uniquely identify one, which previously yielded empty masks.
- Rescale Type is now read from the Pixel Value Transformation macro, and image
  units are derived from it for PET images that omit the top-level Units
  (0054,1001) attribute, as Enhanced PET does.

### Validation

Verified against the
[IBSI-SUV digital reference objects](https://github.com/oncoray/suv_computation),
a public collection of synthetic phantoms that encode one object many different
ways (units `BQML`, `CNTS`, `GML` and `CM2ML`; decay correction `START`,
`ADMIN` and `NONE`; vendor private tags; dose in Bq and MBq; and the Enhanced
PET Image IOD).

- All 43 reference DROs return SUVbw of 0.2, 1.0 and 4.0 for the minimum,
  median and maximum within the supplied mask.
- Every supported `suvType` reproduces the DRO that stores that normalization
  natively, matched on Patient's Sex.
- All 15 `error` DROs, which omit attributes SUV computation requires, warn and
  decline to produce a value.

A notebook reproducing these results is available in
[pyCERR-Notebooks](https://github.com/cerr/pyCERR-Notebooks) at
`09_functional_imaging/compute_suv_from_dro.ipynb`.

## [2.1.0]

See the [release notes](https://github.com/cerr/pyCERR/releases) for versions
up to and including 2.1.0.
