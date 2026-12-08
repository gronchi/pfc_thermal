Usage and workflow
==================

Every simulation in ``pfc_thermal`` follows the same five-stage workflow, from
defining geometry in millimeters to inspecting temperatures, energy balance, and
3D visualizations.

Workflow overview
-----------------

1. **Choose the geometry and solver backend**

   .. list-table::
      :header-rows: 1
      :widths: 30 34 36

      * - Problem
        - Geometry & solver API
        - When to use
      * - Bare tile or 1D slab
        - ``SampleSpec`` + ``StructuredMesh`` + ``SampleSimulation`` (or ``PFCSimulation``)
        - Fast scoping, IR flux comparison, liquid-metal CPS (:doc:`model`, :doc:`liquid_metal`)
      * - Single stepped button in graphite
        - ``DiMESHeadGeometry`` + ``DiMESHeadSolver``
        - Structured FV with lip contact and tilted ramp (:doc:`coupled_head`)
      * - Axisymmetric round insert
        - ``SteppedButtonSolver``
        - Fast 2D ``(r, z)`` thermal validation for flush circular buttons
      * - Multi-button DiMES head (FV)
        - ``hexagonal_button_layout`` + ``DiMESMultiButtonGeometry`` + ``DiMESHeadSolver``
        - Full 7-button head with directional flux and shadowing
      * - Exact B-rep CAD assembly (FEM)
        - ``build_dimes_head_cad`` / ``build_tilted_head_cad`` + ``load_or_mesh_assembly`` + ``CADAssemblySolver``
        - Inclined ramps, retaining lips, open rear cavities, tilted holders (:doc:`cad_fem`)

   All public geometry and mesh spacing parameters use **millimeters**
   (``*_mm``); internal physics, heat fluxes (W/m²), and temperatures (K) use
   **SI units**.

2. **Assign materials and thermal boundary conditions**

   - Select built-in temperature-dependent materials by name or object
     (``"tungsten"``, ``"graphite"``, ``"copper"``, ``"liquid_lithium"``, etc.),
     or provide a custom ``Material``.
   - Configure contact conductance ``h_contact`` (W/(m²·K)), vessel and holder
     radiation temperatures (``T_vessel``, ``T_graphite``), and rear boundary
     conditions (``rear_bc="graphite"`` or ``"vacuum"``).
   - For CAD assemblies, every face is classified as ``heated``,
     ``side_contact``, ``bonded``, ``vacuum``, ``fixed_temperature``, or
     ``convective`` (paired with ``ConvectiveCooling(h_coolant, T_coolant)``
     for actively cooled coolant tubes) and saved in a companion JSON manifest
     alongside the STEP file.

3. **Build or load the plasma heat flux**

   - **Uniform / analytic:** pass ``q_parallel`` (W/m²) and ``alpha_B_deg``
     (degrees), or a prescribed 2D ``surface_flux`` array/callable.
   - **Experimental CSV / IR data:** load time series or 2D maps with
     ``load_langmuir_time_series`` and ``load_spatiotemporal_profile``.
   - **Live DIII-D shot data:** configure MDSplus (:doc:`shot_data`), fetch
     Langmuir probe and EFIT histories via ``fetch_shot_history``, reconstruct
     radial SOL profiles with ``reconstruct_eich_profile``, and project
     directional loads with ``compute_multi_button_flux`` or
     ``CADAssemblySolver.make_directional_flux_callback``.

4. **Solve and verify**

   - Run the transient implicit time integration (``sim.run(duration=..., dt=...)``
     or ``solver.solve(duration=..., dt=...)``). Install ``.[accelerate]``
     (``pyamg``) to speed up large 3D structured and tetrahedral FEM solves.
   - Verify conservation and mesh quality: check
     ``result.max_energy_residual``, ``result.peak_temperature``,
     ``sim.summary()``, and (for CAD runs) ``mesh.validate_measures()``.
   - Reuse cached tetrahedral meshes across parameter sweeps with
     ``load_or_mesh_assembly(..., reuse=True)``.

5. **Visualize and export**

   - Plot temperature, heat-flux, and evaporation histories with
     ``plot_sample_history``, ``plot_surface_flux_overview``, and
     ``plot_evaporation_history`` (:doc:`visualization`).
   - Save and render 3D CAD temperature fields and cutaway sections with
     ``result.save_snapshot``, ``render_cad_snapshot``, and
     ``render_cad_section_views``.
   - Export interactive HTML scenes via ``export_plotter_html`` (requires
     ``.[render-web]``).

Full worked workflow (multi-button CAD)
---------------------------------------

The snippet below illustrates the complete five-stage pipeline for a coupled
multi-button DiMES head using synthetic plasma parameters (no MDSplus server
required):

.. code-block:: python

   from pathlib import Path
   import numpy as np

   from pfc_thermal.cad import (
       CADAssemblySolver,
       MeshOptions,
       build_dimes_head_cad,
       load_or_mesh_assembly,
       render_cad_snapshot,
   )
   from pfc_thermal.dimes_head import hexagonal_button_layout
   from pfc_thermal.materials import Graphite, Tungsten
   from pfc_thermal.visualization import plot_sample_history

   outdir = Path("output_workflow")
   outdir.mkdir(exist_ok=True)

   # 1. Geometry: 7-button hexagonal layout (center flush, 4 buttons tilted 15 deg)
   buttons = hexagonal_button_layout(pitch_mm=10.92, tilted=(1, 2, 3, 4), flow_sign=-1)

   # 2. CAD B-rep + adaptive tetrahedral mesh (uses CadQuery or gmsh.model.occ)
   opts = MeshOptions(sample_size_mm=1.0, head_size_mm=3.5, threads=4)
   assembly, mesh, _ = load_or_mesh_assembly(
       outdir / "head.step",
       outdir / "head.vtu",
       opts,
       builder_fn=lambda p: build_dimes_head_cad(
           buttons,
           p,
           button_materials={0: Graphite, **{i: Tungsten for i in range(1, 7)}},
           contact_mode="lip",
       ),
       reuse=True,
   )
   print("Mesh QA:", mesh.validate_measures())

   # 3. Directional heat-flux callback (synthetic 1 s pulse, 25 MW/m^2 parallel)
   solver = CADAssemblySolver(mesh, h_contact=750.0, T_vessel=300.0, T_fixed=300.0)
   nodal_power = solver.make_directional_flux_callback(
       buttons,
       probe_time=np.array([0.0, 1.0, 1.5]),
       probe_q_parallel=np.array([25e6, 25e6, 0.0]),
       edges=np.linspace(0.0, 1.5, 16),
       field_time=np.array([0.0, 1.5]),
       field_r_phi_z=np.array([[0.0, -2.0, 0.07], [0.0, -2.0, 0.07]]),
   )

   # 4. Transient solve
   result = solver.solve(t_total=1.5, dt=0.05, T_initial=300.0, nodal_power=nodal_power)
   print(f"Peak surface T: {result.T_max_surface.max():.1f} K")

   # 5. Plot histories and render 3D snapshot
   plot_sample_history(
       result.time,
       {"Button 1 (W, 15 deg)": result.part_max["button_1"], "Center (C)": result.part_max["button_0"]},
       quantity="temperature",
       save_path=outdir / "temperature_history.png",
   )
   snap = outdir / "temperature_snapshot.npz"
   result.save_snapshot(snap, solver)
   render_cad_snapshot(snap, outdir / "temperature_3d.png", title="Peak Temperature [K]")

For full shot-driven scripts using live DIII-D diagnostics, see
:doc:`shot_data` and :doc:`examples`.
