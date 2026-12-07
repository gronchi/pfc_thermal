Examples and verification
=========================

Run these commands from the repository root after installing the package.
The figure-generating examples write under ``examples/<example>/output/``.

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Calculation
     - Command
   * - Compare radial heat-flux profiles
     - ``python examples/heat_flux_profiles/run.py``
   * - Simulate a probe time series and export results
     - ``python examples/langmuir_time_series/run.py``
   * - Compare tungsten and evaporating lithium
     - ``python examples/liquid_lithium_cps/run.py``
   * - Solve the coupled button and graphite holder
     - ``python examples/dimes_1_button/run.py``
   * - Seven-button shot with finite volumes
     - ``python -m examples.dimes_7_buttons.run``
   * - Seven-button shot with tetrahedral finite elements
     - ``python -m examples.dimes_7_buttons_cad.run``
   * - WEST square and stepped inserts
     - ``python -m examples.west_sample.run``
   * - Coupled WEST CAD assembly
     - ``python -m examples.west_sample_cad.run``

:download:`Dimensioned button cross section (PDF) <../figures/button_section.pdf>`

The one-button example draws and solves the same geometry. Set its dimensions,
mesh spacings and rendering options at the top of the script. The seven-button
and WEST examples use the MDSplus configuration described in :doc:`shot_data`.
Install ``.[render-web]`` for the default PyVista HTML outputs and ``.[cad]``
with Python 3.11 or newer for the CAD assembly builders. OpenFOAM comparisons
require an external OpenFOAM installation.

OpenFOAM benchmark outputs
--------------------------

Run ``Allrun.bat`` on Windows or ``sh Allrun`` in an OpenFOAM shell from
the benchmark's example directory. The mesh, time directories, probe
histories and comparison plot go under ``examples/<example-name>/output/``.
For the stepped button, the default case is
``examples/openfoam_single_button/output/default/``.

Verification
------------

.. code-block:: console

   python -m pip install -e ".[dev]"
   python -m pytest -q

The tests cover slab temperatures, energy balance, flux projection, CSV units
and DIII-D tree conventions. The PDF manual describes the analytical and
OpenFOAM comparisons and the boundary conditions used for each.
