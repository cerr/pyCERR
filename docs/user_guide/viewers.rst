Viewing a plan
==============

pyCERR has two viewers that display the same ``planC``:

* the **desktop viewer** (:mod:`cerr.viewer.pycerr_gui`), a Qt window with
  linked axial, sagittal and coronal views, a 3-D view, and tools for
  contouring, DVH, registration QA, dose comparison, IMRTP and ROE;
* the **notebook viewer** (:mod:`cerr.viewer.pycerr_nbviewer`), three linked
  views inside Jupyter, JupyterLab, VS Code or Colab, with no Qt needed.

Both show scans with window presets, structure contours, dose colorwash and
DVHs, and both can be driven from Python and save screenshots.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * -
     - Desktop viewer
     - Notebook viewer
   * - Runs on
     - A machine with a display
     - Any notebook, including headless servers and Colab
   * - Install
     - ``pip install "pycerr[viewer]"``
     - Included in ``pip install pycerr``
   * - 3-D view, contouring, registration QA, IMRTP, ROE
     - Yes
     - No
   * - Edits come back to ``planC``
     - Yes (contours, imported data)
     - Display only

The desktop viewer
------------------

.. figure:: ../_static/img/viewer_desktop.png
   :width: 100%

   The desktop viewer on the phantom with a dose added: panels for the scan,
   structures and dose on the left, three linked views with crosshairs and
   orientation labels, and the dose colorbar on the right.

Opening it
~~~~~~~~~~

From a terminal, optionally with a DICOM folder to load:

.. code-block:: bash

   python -m cerr.viewer.pycerr_gui C:\data\patient1

From Python, :func:`~cerr.viewer.pycerr_gui.launch` opens a ``planC`` and waits
until the window is closed, then returns the plan with anything you contoured or
imported in the viewer:

.. code-block:: python

   from cerr import plan_container as pc
   from cerr.viewer.pycerr_gui import launch

   planC = pc.loadDcmDir(dcmDir)
   planC = launch(planC)

In IPython or Jupyter, run ``%gui qt`` first, then use
:func:`~cerr.viewer.pycerr_gui.show`, which returns the live viewer without
blocking so you can keep scripting it (see `Scripting`_):

.. code-block:: python

   from cerr.viewer.pycerr_gui import show

   v = show(planC)

You can also drag a DICOM folder, a NIfTI or NRRD file, or a saved ``.pkl``
plan onto the window to load it. A NIfTI or NRRD dropped onto a loaded scan is
read as a dose when its file name contains ``dose``, and as structures when it
contains ``mask``, ``label``, ``seg``, ``struct`` or ``roi``.

The window
~~~~~~~~~~

**Left panels.** *Scan* selects the base scan; its ``...`` button sets the
window and level, colormap and opacity. *Structures* turns structures on and
off. *Dots* marks contour vertices, *Line* sets the contour width, and
double-clicking a structure centres every view on it. *Dose* selects the dose,
its colormap and colorwash opacity, and switches between colorwash and isodose
lines at chosen levels. With more than one scan loaded, *Scan overlays* fuses
the other scans over the base scan, each with its own colormap and opacity.

**Views.** The default layout is one large view and two stacked views.
**View → Layout** offers one view, two side by side, three columns, or a 2x2
grid whose fourth window is 3-D. Right-click a view to change its orientation
(including 3-D), choose the scan, dose or structures shown in that view only,
or draw a ruler.

**Colorbar.** The yellow handles on the left set the colormap range and the
cyan handles on the right the displayed dose range; dose outside it is hidden.
Right-click the colorbar for the CERR colormaps and exact values.

**3-D view.** The three slice planes, structure surfaces and isodose surfaces.
Drag a plane to scroll through slices. **View → 3D Visualization** opens a
separate volume rendering.

Mouse and keyboard:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Action
     - Effect
   * - Scroll, or arrow keys over a view
     - Change slice
   * - Left or middle drag
     - Pan
   * - Right-drag up or down
     - Zoom
   * - Drag a crosshair line
     - Move the other views to that point
   * - Double-click, or ``R``
     - Reset pan and zoom
   * - ``X``, ``O``, ``L``
     - Crosshairs, orientation labels, lock slices across views showing the
       same orientation
   * - ``Ctrl+Shift+N``
     - Clear all data

Menus
~~~~~

**File** imports DICOM folders and NIfTI or NRRD scans, doses and structures,
exports scans, doses and structures to NIfTI, and opens and saves the plan as
``.pkl``. *Refresh from planC* updates the lists after the plan was changed
from Python (see `Scripting`_).

**Tools** opens the tools, each working on the viewer's ``planC``:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Tool
     - Purpose
   * - Contouring
     - Draw and edit structures on the axial view: freehand, polygon or brush,
       with erase, copy from the neighbouring slice and undo. *Save to planC*
       adds or replaces the structure.
   * - DVH
     - Cumulative DVHs of the displayed dose (:doc:`dvh`).
   * - Gamma 3D
     - Gamma comparison of two doses.
   * - Registration QA
     - Compare two scans and show deformation vector fields
       (:doc:`registration_qa`).
   * - Structure consensus
     - Compare observers' contours and build a STAPLE consensus
       (:doc:`structure_consensus`).
   * - IMRTP
     - Beamlet dose calculation; *Show* displays the result here and beams can
       be drawn in every view (:doc:`imrtp`).
   * - ROE
     - Radiotherapy outcome models (:doc:`roe`).
   * - Tools of add-on packages
     - Installed packages can add entries here (:mod:`cerr.viewer.pycerr_gui.plugins`).
       `urOMT <https://github.com/cerr/urOMT>`_ adds tracer transport on
       longitudinal scans.

Scripting
~~~~~~~~~

The viewer returned by ``show`` has methods for everything in the panels; each
one also updates the controls on screen:

.. code-block:: python

   v.set_layout('grid')                  # 'single', 'two', 'default', 'columns', 'grid'
   v.set_window_preset('Lung')           # or v.set_window_level(center, width)
   v.set_dose(0)
   v.set_dose_alpha(0.4)
   v.set_structures_visible('all')       # 'all', 'none' or a list of indices
   v.goto_structure(0)                   # centre all views on structure 0
   v.set_slice('Axial', 30)
   doseAxisV, dvhDict = v.export_dvh('dvh.csv', doseNum=0, structNums=[0])

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Area
     - Methods
   * - Scan
     - ``set_scan``, ``set_window_preset``, ``set_window_level``,
       ``set_scan_colormap``, ``set_scan_opacity``
   * - Dose
     - ``set_dose`` (``None`` or a negative number hides it),
       ``set_dose_alpha``, ``display_dose``
   * - Structures
     - ``set_structures_visible``, ``set_structure_dots``,
       ``set_contour_linewidth``, ``goto_structure``
   * - Views
     - ``set_layout``, ``set_orientation(window, orientation)``,
       ``set_slice(orientation, k)``, ``set_crosshairs``,
       ``set_orientation_labels``, ``set_lock_views``, ``reset_all_views``
   * - DVH
     - ``compute_dvh``, ``export_dvh``
   * - Overlays
     - ``start_reg_qa``, ``set_dvf_overlay`` (:doc:`registration_qa`),
       ``set_result_overlay``
   * - Plan
     - ``getPlanC``, ``setPlanC``, ``after_load``, ``refresh_views``

Window presets are ``'Abd/Med'``, ``'Head'``, ``'Liver'``, ``'Lung'``,
``'Spine'``, ``'Vrt/Bone'``, ``'Soft Tissue'``, ``'Brain'`` and ``'PET SUV'``.
Windows are named ``'A'`` to ``'D'``; orientations are ``'Axial'``,
``'Sagittal'``, ``'Coronal'`` and ``'3D'``.

The viewer and your script share one ``planC``. After changing it from Python,
tell the viewer:

* ``v.after_load(keep_view=True)`` after adding or removing scans, structures
  or doses. It rebuilds the lists and keeps the current slices; it is the same
  as **File → Refresh from planC**.
* ``v.refresh_views()`` after changing values only, such as editing a dose
  array, to redraw.

Screenshots
~~~~~~~~~~~

``v.save_screenshot(path, target=...)`` saves the whole window
(``'window'``), the views (``'views'``), or one view by window name or
orientation:

.. code-block:: python

   v.save_screenshot('axial.png', target='Axial', dpi=200)

To make a figure without opening a window you interact with,
:func:`~cerr.viewer.pycerr_gui.capture` builds a viewer, runs a setup function,
saves one screenshot and closes. On a machine without a display, set the Qt
platform to offscreen first. The 2-D views render offscreen; the 3-D view needs
an OpenGL context, so capture it on a desktop. The figure above was made this
way:

.. code-block:: python

   import os
   os.environ['QT_QPA_PLATFORM'] = 'offscreen'      # only without a display
   from cerr.viewer.pycerr_gui import capture

   def prep(v):
       v.set_window_level(40, 400)
       v.set_dose(0)
       v.set_dose_alpha(0.4)
       v.goto_structure(0)

   capture(planC, 'viewer.png', target='window', setup=prep, size=(1400, 860))

The notebook viewer
-------------------

.. figure:: ../_static/img/viewer_notebook.png
   :width: 100%

   The notebook viewer on the same plan.

:func:`~cerr.viewer.pycerr_nbviewer.showNB` shows the viewer in the cell and
returns it:

.. code-block:: python

   from cerr.viewer.pycerr_nbviewer import showNB

   viewer = showNB(planC, doseNum=0, windowPreset='Abd/Med')

Under the views are slice sliders, window presets and level, the scan colormap
and opacity, structure toggles with a *Center* button, the dose with its
colormap, opacity and colorbar and display ranges, and DVH controls that plot
cumulative DVHs and write them to CSV. ``showNB`` can also set the initial
state with ``structNums``, ``windowCenter`` and ``windowWidth``.

The same methods as the desktop viewer are available for the scan, dose,
structures, slices, crosshairs, orientation labels and DVH, plus
``save_screenshot(path, dpi=150)``, which saves the three views:

.. code-block:: python

   viewer.set_dose_alpha(0.4)
   viewer.goto_structure(0)
   viewer.save_screenshot('views.png', dpi=80)
   doseAxisV, dvhDict = viewer.export_dvh('dvh.csv')

After editing scans, structures or doses that are already in ``planC``, call
``viewer.refresh()`` to redraw; it also returns the sliders to the middle
slices. Structures or doses added after the viewer was created don't appear in
its lists; call ``showNB`` again to see them.

API reference
-------------

:mod:`cerr.viewer.pycerr_gui` and :mod:`cerr.viewer.pycerr_nbviewer`
(:doc:`/cerr.viewer`).
