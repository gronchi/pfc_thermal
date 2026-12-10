Python API
==========

Simulation, geometry, and cooling
---------------------------------

.. autoclass:: pfc_thermal.simulation.PFCSimulation
   :members: run

.. autoclass:: pfc_thermal.simulation.SampleSimulation
   :members: run, run_1d, plot_overview

.. autoclass:: pfc_thermal.mesh.SampleSpec
   :members: mesh

.. autoclass:: pfc_thermal.mesh.StructuredMesh
   :members: from_sample

.. autoclass:: pfc_thermal.boundary.ConvectiveCooling
   :members: coolant_temperature, flux_and_derivative

Results
-------

.. autoclass:: pfc_thermal.solver_3d.SimulationResult

.. autoclass:: pfc_thermal.solver_1d.Result1D

Measured data and exports
-------------------------

.. autofunction:: pfc_thermal.data_io.load_langmuir_time_series

.. autofunction:: pfc_thermal.data_io.load_spatiotemporal_profile

.. autofunction:: pfc_thermal.data_io.export_results_to_csv

.. autofunction:: pfc_thermal.data_io.export_results_to_npz

DiMES sample head
-----------------

.. autoclass:: pfc_thermal.dimes_head.geometry.DiMESHeadGeometry

.. autoclass:: pfc_thermal.dimes_head.solver.DiMESHeadSolver
   :members: solve

Multi-button geometry and shot loads
------------------------------------

The finite-volume and tetrahedral examples share the layout. The center
calorimeter is graphite; indices 1 through 6 select the tungsten samples.

.. code-block:: python

   from pfc_thermal.dimes_head import DiMESMultiButtonGeometry, hexagonal_button_layout
   from pfc_thermal import DiMESHeadSolver

   buttons = hexagonal_button_layout(pitch_mm=10.92, tilted=(1, 2, 3, 4), flow_sign=-1)
   geometry = DiMESMultiButtonGeometry(buttons, sample_indices=range(1, 7))
   solver = DiMESHeadSolver(geometry, spacing_mm=1.0, dz_mm=1.0, surface_dz_mm=0.5)

For a measured exposure, ``pfc_thermal.diiid.fetch_shot_history`` accepts
a shot number and probe labels. With one probe, the result includes
``probe_time`` (s), ``parallel`` (W/m²), ``field_time`` (s) and ``field``
(R, toroidal and vertical components in tesla). Cached archives validate
their metadata against the requested shot, probe, location, and heat-flux
settings; set ``refresh=True`` to force a live re-fetch. Machine-agnostic
signal and SOL profile helpers live in ``pfc_thermal.tools``:
``piecewise_linear_bin_average`` preserves the integral of the probe
waveform over each thermal step, ``fit_eich_decay_length`` and
``reconstruct_eich_profile`` fit a radial Eich SOL profile, and
``normalize_downward_bfield`` restores the physical downward field direction.
The finite-volume solver accepts ``solve(face_flux=callback)``, where the
callback returns incident W/m² in solver-face order at time *t* in seconds.

WEST and CAD assemblies
-----------------------

.. code-block:: python

   from pfc_thermal.dimes_head import TiltedInsertHeadGeometry, build_tilted_head_cad
   from pfc_thermal.cad import MeshOptions, mesh_assembly
   from pfc_thermal.cad.thermal import CADAssemblySolver

   layout = TiltedInsertHeadGeometry(head_tilt_deg=-5)
   assembly = build_tilted_head_cad("tilted_head.step", geometry=layout)
   mesh = mesh_assembly(assembly, MeshOptions(sample_size_mm=0.7, head_size_mm=2.5))
   cad = CADAssemblySolver(mesh, h_contact=750, T_vessel=300, T_fixed=300)
   result = cad.solve(q_perp=4e6, duration=0.02, dt=0.01)

CAD coordinates and mesh sizes are in millimeters. The thermal solve uses
seconds, kelvin and incident flux in W/m². For the seven-button STEP
assembly use ``pfc_thermal.cad.build_dimes_head_cad(buttons, step_path)``.
For a spatially resolved load, ``cad.assemble_nodal_power(flux_fn)``
integrates normal flux evaluated on each part's heated triangles. The
callback receives the part name, triangle centers in meters and outward
unit normals. Pass the resulting watts per degree of freedom through
``solve(nodal_power=...)`` as a function of time. The shot example uses
``cad.make_directional_flux_callback`` to assemble this function directly
from the button layout, probe waveform, time-bin edges and field history.
For general 3D STEP assemblies or curved tokamak field lines, use
``cad.make_raytraced_flux_callback(q_parallel, incoming_direction=...)``
(Level 1 BVH straight-ray shadowing via ``SurfaceOccluder``) or pass
``field_fn=EFITFieldAdapter(efit, time_ms)`` and ``frame=TokamakFrame(...)``
(Level 2 vectorized RK4 curved 3D field-line tracing via ``trace_efit_field_lines``).
The optional desktop GUI launches via ``pfc-gui`` (``pfc_thermal.gui.launch_gui``).

Visualization
-------------

For time histories, ``pfc_thermal.visualization.plot_sample_history``
takes times in seconds and a dictionary of equally long arrays keyed
by sample name. Use kelvin for ``quantity="temperature"`` and MW/m² for
``quantity="heat_flux"``. The CAD result above has a maximum nodal
temperature for each part at every step.

.. code-block:: python

   from pfc_thermal.visualization import plot_sample_history
   from pfc_thermal.cad.pyvista import render_cad_snapshot

   plot_sample_history(result.time, result.part_max, samples=["square_sample", "button"],
                       quantity="temperature", save_path="insert_history.png")
   result.save_snapshot("west_final.npz", cad, snapshot=-1)
   render_cad_snapshot("west_final.npz", x_cuts=(-6.1, 10.2), y_cuts=(0.4,),
                       out_sections_png="west_sections.png")

Use ``result.time`` for histories and ``result.snapshot_time`` to select
stored CAD fields. The section coordinates are millimeters. Request
``out_sections_html`` for a rotatable browser view.

For a shot snapshot, the same surface data drive a Matplotlib flux map
and a PyVista rendering. Given the layout above and a snapshot returned by
``pfc_thermal.diiid.head_snapshot.fetch_head_snapshot``:

.. code-block:: python

   from pfc_thermal.dimes_head import compute_multi_button_flux
   from pfc_thermal.visualization import plot_surface_flux_overview

   labels = ("S0", "S3", "S4", "S5", "S6", "S1", "S2")
   flux = compute_multi_button_flux(snapshot, buttons, labels, profile_mode="eich")
   plot_surface_flux_overview(flux["top_surfaces"], buttons, labels, flux["incoming"],
                              sidewalls=flux["sidewalls"], save_path="surface_flux.png")

For the single-button solver, ``pfc_thermal.dimes_head.pyvista`` provides
``render_head_heat_flux``, ``render_head_temperature`` and
``head_temperature_grid``. The grid exports the solved cell temperatures
to VTU. Install ``.[render]`` for PyVista or ``.[render-web]`` for HTML.


Machine-agnostic tools
----------------------

.. autofunction:: pfc_thermal.tools.eich.fit_eich_decay_length

.. autofunction:: pfc_thermal.tools.eich.reconstruct_eich_profile

.. autofunction:: pfc_thermal.tools.signals.normalize_downward_bfield

.. autofunction:: pfc_thermal.tools.signals.piecewise_linear_bin_average

.. autoclass:: pfc_thermal.tools.signals.BinnedFlux

Tilted insert head and axisymmetric solvers
-------------------------------------------

.. autoclass:: pfc_thermal.dimes_head.tilted_head.TiltedInsertHeadGeometry

.. autoclass:: pfc_thermal.dimes_head.axisymmetric.SteppedButtonSolver
   :members: solve

Plotting helpers
----------------

.. autofunction:: pfc_thermal.visualization.plot_sample_schematic

.. autofunction:: pfc_thermal.visualization.plot_sample_history

.. autofunction:: pfc_thermal.visualization.plot_evaporation_history

.. autofunction:: pfc_thermal.visualization.plot_surface_flux_overview
