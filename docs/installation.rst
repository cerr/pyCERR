Installation
============

pyCERR is published on PyPI as `pycerr <https://pypi.org/project/pycerr/>`_
and supports Python 3.9 to 3.13 (3.12 recommended). Install it into its own
virtual environment.

Quick install
-------------

With pip:

.. code-block:: bash

   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install "pycerr[viewer]"

or with `uv <https://docs.astral.sh/uv/>`_, which can also download the Python
version for you:

.. code-block:: bash

   uv venv --python 3.12
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   uv pip install "pycerr[viewer]"

Install uv with ``curl -LsSf https://astral.sh/uv/install.sh | sh`` on macOS
and Linux, ``winget install --id=astral-sh.uv`` on Windows, or
``brew install uv``.

Optional extras
---------------

The core install covers the whole Python API and the notebook viewer. Add
extras for the rest:

.. list-table::
   :header-rows: 1
   :widths: 14 40 46

   * - Extra
     - Adds
     - Needed for
   * - *(none)*
     - core dependencies, ``ipywidgets``
     - The Python API, batch and headless processing, containers, and the
       notebook viewer (Jupyter, VS Code, Colab)
   * - ``viewer``
     - ``qtpy``, ``PyQt5`` (``PyQt6`` on aarch64 Linux), ``pyvista``,
       ``pyvistaqt``
     - The desktop viewer with its 3-D view, and the ROE and IMRTP windows
   * - ``napari``
     - ``napari[all]``, ``napari-animation``
     - The napari viewer
   * - ``ants``
     - ``antspyx``
     - Image registration (:doc:`user_guide/registration`)
   * - ``gpu``
     - ``cupy-cuda13x`` and the NVIDIA CUDA 13 runtime wheels
     - GPU acceleration of the urOMT solver (:doc:`user_guide/uromt`)

Combine extras with commas:

.. code-block:: bash

   pip install "pycerr[viewer,ants]"

Qt versions
~~~~~~~~~~~

The desktop windows use Qt through `qtpy <https://github.com/spyder-ide/qtpy>`_,
so they run on Qt5 or Qt6 with PyQt5, PyQt6, PySide2 or PySide6. The
``viewer`` extra installs PyQt5, or PyQt6 on aarch64 Linux, where PyQt5 has no
wheel. To use Qt6 elsewhere, install ``PyQt6`` and set ``QT_API=pyqt6`` if
PyQt5 is also installed; qtpy otherwise picks PyQt5 first. Qt is left out of
the core install so that servers and containers need no Qt binding; opening the
desktop viewer without one raises an ``ImportError`` that names the install
command.

AI segmentation models
~~~~~~~~~~~~~~~~~~~~~~

The AI models in ``cerr.ai_models`` also need ``git`` and
`uv <https://docs.astral.sh/uv/>`_ on the ``PATH``. Each model repository, such
as `SMIT <https://github.com/cerr/smit>`_, is cloned and run in its own uv
environment; see :doc:`user_guide/ai_inference`.

Jupyter and Colab
-----------------

Install JupyterLab in the same environment to use the notebook viewer and the
`example notebooks <https://github.com/cerr/pyCERR-Notebooks>`_:

.. code-block:: bash

   pip install jupyterlab
   jupyter lab

In Google Colab, run ``!pip install pycerr``; the notebook viewer needs no
extra.

Development version
-------------------

To install the latest code from GitHub:

.. code-block:: bash

   pip install "pycerr[viewer] @ git+https://github.com/cerr/pyCERR.git@main"

To work on pyCERR itself, clone the repository and make an editable install
with the test tools:

.. code-block:: bash

   git clone https://github.com/cerr/pyCERR.git
   cd pyCERR
   python -m venv .venv
   source .venv/bin/activate
   pip install -e ".[viewer,ants]" pytest
   git config core.hooksPath tools/git-hooks   # PHI check before each commit

Then run the tests with ``pytest tests``; :doc:`tests` describes the test
suite. The pre-commit hook runs ``tools/check_phi.py`` on staged files and stops
a commit that looks like it contains patient data (names, record numbers or
scan dates in paths, institutional UIDs). Use the bundled phantom or made-up
values in examples and tests.

Checking the install
--------------------

.. code-block:: python

   from importlib.metadata import version
   from cerr import plan_container as pc     # imports without error
   print(version('pycerr'))

The :doc:`quickstart` then loads a bundled sample and computes features with
no download.
