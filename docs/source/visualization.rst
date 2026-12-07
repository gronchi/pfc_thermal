Visualization guide
===================

``pfc_thermal`` separates static publication plots (Matplotlib) from interactive
3D views and section cuts (PyVista).

2D schematics and 1D/2D Matplotlib plots
----------------------------------------

- **Sample geometry schematic**: ``plot_sample_schematic(geometry, alpha_B_deg=..., material_name=...)``
  draws a 2-panel top-down plan and rigidly tilted toroidal cross-section for
  any ``SampleGeometry``.
- **Stepped button cross-section**: ``plot_button_section(geometry)`` draws the
  dimensioned 6/8 mm stepped DiMES button and retaining lip.
- **1D sample evolution**: ``plot_sample_history(time, series_by_sample, samples=..., quantity="temperature" | "heat_flux")``
  plots maximum temperature or perpendicular heat flux by sample name.
- **Evaporation & divertlet diagnostics**: ``plot_evaporation_history(result)``
  plots surface temperature, evaporation mass flux, cumulative mass loss, and
  evaporative cooling or vapor shielding / cavity pressure.
- **2D plan + 3D surface heat-flux overview**: ``plot_surface_flux_overview(top_surfaces, buttons, sample_labels, incoming, flip_y=True)``
  renders the 2D plan and 3D exposed-surface overview in a consistent
  orientation.

3D interactive PyVista plots and section cuts
---------------------------------------------

- **Multi-button surface heat flux**: ``render_multi_button_flux_3d(snapshot, buttons, sample_labels, data, outdir)``
  exports interactive HTML and PNG views with ``Radial`` and ``Magnetic field``
  arrows and projected outer strike-point line.
- **CAD temperature, sample sections, and arbitrary cuts**:
  ``render_cad_snapshot(snapshot_path, ..., in_subprocess=True)`` safely runs
  PyVista in an isolated subprocess (avoiding Gmsh/VTK OpenGL DLL conflicts on
  Windows) and supports:

  - ``samples=("S6", "S5")`` (or ``None`` for the two hottest samples) with
    ``section_axis="tangential"`` (default) or ``"radial"`` through each sample
    center.
  - Arbitrary planar section cuts ``x_cuts=(...)`` (tangential :math:`y\text{-}z` planes)
    and ``y_cuts=(...)`` (radial :math:`x\text{-}z` planes) via ``render_cad_section_views``.
  - Mesh inspection panels via ``out_mesh_png`` / ``out_mesh_html``.
