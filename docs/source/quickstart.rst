Installation and first run
==========================

The distribution name is ``pfc-thermal``. Its Python import is ``pfc_thermal``.

Clone the repository and install the package into your Python environment
(Python 3.9 or newer):

.. code-block:: console

   git clone https://github.com/gronchi/pfc_thermal.git
   cd pfc_thermal
   python -m pip install -e .

Optional extras
---------------

The base installation covers 1D, 3D structured finite-volume, axisymmetric, and
coupled multi-button head models, as well as PyVista 3D rendering. Add optional
extras for CAD finite elements, faster linear solves, interactive HTML export,
or live DIII-D shot data:

.. list-table::
   :header-rows: 1
   :widths: 16 30 54

   * - Extra
     - Packages
     - Purpose
   * - ``accelerate``
     - ``pyamg``
     - Algebraic multigrid (AMG) preconditioner to speed up large 3D structured
       and tetrahedral CAD solves.
   * - ``cad``
     - ``cadquery`` (Python 3.11+), ``gmsh``, ``meshio``
     - Parametric STEP B-rep geometry generation and adaptive conformal
       tetrahedral FEM (:doc:`cad_fem`).
   * - ``render-web``
     - ``trame-pyvista``, ``pyvista[jupyter]``
     - Interactive 3D HTML export from PyVista scenes.
   * - ``diiid``
     - ``mdsplus`` (or install ``mdsthin`` separately)
     - Live DIII-D Langmuir probe and EFIT data access (:doc:`shot_data`).

Extras can be combined in a single command, for example:

.. code-block:: console

   python -m pip install -e ".[cad,accelerate,render-web]"

Bare tungsten tile
------------------

A flat tungsten tile starts at 300 K. A 20 MW/m² field-aligned heat flux at a 3° grazing angle deposits about 1.05 MW/m² on its top face. All faces radiate to 300 K surroundings.

.. code-block:: python

   from pfc_thermal import PFCSimulation

   tile = PFCSimulation(
       material="tungsten", cross_section="rectangular",
       width_mm=100.0, length_mm=50.0, thickness_mm=10.0,  # millimeters
       bevel_type="flat", toroidal_tilt_deg=0,
       q_parallel=20e6, alpha_B_deg=3,              # W/m², degrees
       h_contact=0, T_vessel=300, T_graphite=300, emissivity_graphite=1,
       nx=15, ny=15, nz=10,
   )
   result = tile.run(t_total=0.2, dt=0.02, T_initial=300)
   print(result.T_max_surface[-1])  # hottest top face after 0.2 s, kelvin

The side and back faces have zero contact conductance. The parameters ``T_graphite`` and ``emissivity_graphite`` describe their radiative surroundings. An emissivity of 1 models a black enclosure.

Heating and cooldown from CSV
-----------------------------

Save the following rows as ``discharge_q_parallel.csv`` in your working
directory. Time is in seconds and field-aligned flux is in W/m².
The last row ends the pulse at 0.5 s.

.. code-block:: text

   time_s,q_parallel_W_m2
   0.0,0
   0.1,20000000
   0.4,20000000
   0.5,0

.. code-block:: python

   from pfc_thermal import PFCSimulation, load_langmuir_time_series

   source = load_langmuir_time_series("discharge_q_parallel.csv", alpha_B_deg=2.0)
   sim = PFCSimulation(plasma_source=source, nx=15, ny=15, nz=10)
   result = sim.run(t_total=0.8, dt=0.01)

For probe input, specify how the current density was normalized. Use
``jsat_convention="parallel"`` for DIII-D LANGMUIR tree JSAT and
``"floor_normal"`` for current divided by physical floor-probe area.
