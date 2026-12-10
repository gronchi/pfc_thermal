# PFC Thermal

Model transient heating and cooling of plasma-facing components in Python, from a bare tungsten tile to a sample mounted in a DiMES head.

## Install

Clone the repository and install with Python 3.9 or newer:

```sh
git clone https://github.com/gronchi/pfc_thermal.git
cd pfc_thermal
python -m pip install -e .
```

Optional extras can be combined as needed:

| Extra | Packages | Purpose |
| --- | --- | --- |
| `accelerate` | `pyamg`, `embreex` | Algebraic multigrid (AMG) preconditioner for large 3D solves and Intel Embree acceleration for 3D ray tracing |
| `cad` | `gmsh`, `meshio`, `cadquery` (Python 3.11–3.14; automatic `gmsh.model.occ` fallback on 3.9–3.10 and 3.15+) | Parametric STEP B-rep geometry and adaptive tetrahedral FEM (`pfc_thermal.cad`) |
| `raytrace` | `trimesh`, `rtree` | General 3D CAD BVH straight-ray shadowing and curved 3D tokamak field-line tracing (`pfc_thermal.cad.raytrace`) |
| `gui` | `PySide6`, `pyvistaqt` | Interactive desktop thermal workbench (`pfc-gui`) |
| `render-web` | `trame-pyvista`, `pyvista[jupyter]` | Interactive 3D HTML export from PyVista scenes |
| `diiid` | `mdsplus` (or install `mdsthin` separately) | Live DIII-D Langmuir probe and EFIT data access |

For example, to install with CAD support, 3D ray tracing, solver acceleration, and the desktop GUI:

```sh
python -m pip install -e ".[cad,raytrace,accelerate,gui]"
```

## Bare tungsten tile

Heat a flat tile for 0.2 seconds with a prescribed plasma load. All faces radiate to 300 K surroundings. Use `PFCSimulation` directly (or compose `SampleSpec`, `StructuredMesh`, `BoundaryConditions`, and `SampleSimulation` / `PFCSimulation` for multi-material or actively cooled CAD setups).

```python
from pfc_thermal import (
    BoundaryConditions, PFCSimulation, PlasmaHeatSource, SampleSpec, Tungsten,
)

spec = SampleSpec(
    cross_section="rectangular",
    width_mm=100.0, length_mm=50.0, thickness_mm=10.0,  # millimeters
    bevel_type="flat",
)
mesh = spec.mesh(nx=15, ny=15, nz=10)
boundary = BoundaryConditions(
    T_vessel=300.0, T_graphite=300.0, emissivity_graphite=1.0,
)
plasma = PlasmaHeatSource(q_parallel=20e6, alpha_B_deg=3.0)  # W/m², degrees

tile = PFCSimulation(mesh=mesh, material=Tungsten, boundary=boundary, plasma_source=plasma)
result = tile.run(duration=0.2, dt=0.02, T_initial=300.0)
print(result.peak_temperature)  # hottest top face after 0.2 s, kelvin
```

For a prescribed incident surface flux, pass an array in W/m² indexed by radial and toroidal cell, or a function of time returning that array. This also accepts IR-derived flux after reconstruction and registration to the sample grid. The load already includes the surface projection.

```python
import numpy as np

q_xy = np.where(mesh.centroid_x < 0, 2e6, 1e6)
result = tile.run(duration=0.2, dt=0.02, surface_flux=q_xy)
```

## Button and holder models

| Calculation | API and worked example |
| --- | --- |
| One stepped button in graphite | Build a `DiMESHeadGeometry` in millimeters (`*_mm`) and pass it to `DiMESHeadSolver`. Use `sample_spacing_mm` for local transverse refinement and `surface_dz_mm` for the lip and ramp. [Single-button example](examples/dimes_1_button/run.py) |
| Seven-button head | Use `hexagonal_button_layout` and `DiMESMultiButtonGeometry` for the finite-volume mesh. Supply a projected load in W/m² per solver face through `solve(face_flux=...)`. [Shot 187181 example](examples/dimes_7_buttons/run.py) |
| Tilted rectangular + button head | Define the layout with `TiltedInsertHeadGeometry` in millimeters. The example uses `Solver3D(rear_bc="vacuum")` for the square and the axisymmetric `SteppedButtonSolver` for the round insert. [WEST example](examples/west_sample/run.py) |
| Coupled CAD assembly | Generate the STEP geometry with `build_tilted_head_cad` or `build_dimes_head_cad`, mesh with `MeshOptions` in millimeters, and solve with `CADAssemblySolver`. Use `q_perp` for uniform normal flux, `make_directional_flux_callback` for analytic multi-button shadowing, or `make_raytraced_flux_callback` for general 3D CAD BVH shadowing and curved 3D EFIT field-line tracing. [WEST CAD](examples/west_sample_cad/run.py) · [Seven-button CAD](examples/dimes_7_buttons_cad/run.py) |
| Interactive Desktop GUI | Launch the interactive `PySide6` + `pyvistaqt` desktop workbench with `pfc-gui` (or `python -m pfc_thermal.gui.app`): import `.step` files or parametric presets, edit built-in/custom $k(T), c_p(T), \rho(T), \varepsilon(T)$ materials, click faces in 3D to assign boundary conditions, preview angled heat-flux arrows, run non-blocking solves with live progress, and inspect 3D material/temperature sections and multi-study comparisons. |

The shot examples use `pfc_thermal.diiid.fetch_shot_history` for probe and magnetic-field histories and `pfc_thermal.tools.reconstruct_eich_profile` for a radial load shape. For live data, configure the MDSplus connection as described in the [shot-data guide](docs/source/shot_data.rst).

## Visualization

Plot a reconstructed surface temperature history and the final surface map from the tile run above. Time is in seconds and temperature is in kelvin.

```python
from pfc_thermal.visualization import plot_sample_history

plot_sample_history(result.time, {"Tile": result.T_max_surface},
                    quantity="temperature", save_path="tile_history.png")
tile.plot_surface(snapshot_idx=-1, save_path="tile_surface.png")
```

For shot heat flux, `compute_multi_button_flux` evaluates the projected load on the head and `plot_surface_flux_overview` draws plan and 3D views in MW/m². For a coupled CAD run, `result.save_snapshot(path, solver)` saves the mesh and nodal temperatures for `render_cad_snapshot`. PyVista is included by default; install `.[render-web]` for interactive HTML export. The [visualization reference](docs/source/api.rst#visualization) includes a CAD section example.

[User guide](docs/source/index.rst) · [PDF manual](docs/manual.pdf) · [Examples](examples/README.md) · [MIT license](LICENSE)
