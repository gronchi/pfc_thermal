"""WEST sample head: reference heat load and decoupled 3D square / axisymmetric button thermal run.

Edit the configuration constants below and run directly:
    python examples/west_sample/run.py
"""
import json
from pathlib import Path
import numpy as np

from pfc_thermal import PFCSimulation
from pfc_thermal.diiid import fetch_shot_history
from pfc_thermal.diiid.head_snapshot import fetch_head_snapshot, save_head_snapshot
from pfc_thermal.dimes_head import (
    SteppedButtonSolver,
    TiltedInsertHeadGeometry,
    plot_tilted_head_geometry,
    prepare_tilted_head_shot_load,
    project_tilted_head_load,
    surface_meshes,
)
from pfc_thermal.dimes_head.pyvista import configure_camera, export_plotter_html, make_plotter, make_scalar_bar
from pfc_thermal.dimes_head.tilted_head import attach_tilted_head_flux, tilted_head_flux_color_limits
from pfc_thermal.materials import Tungsten
from pfc_thermal.solver_3d import Solver3D
from pfc_thermal.tools import BinnedFlux
from pfc_thermal.visualization import plot_sample_history

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
OUTDIR = Path(__file__).resolve().parent / "output"
SHOT = 207739
PROBES = ("S-6", "S-7")
SNAPSHOT_TIME_MS = 3500.0

# Geometry, materials & mesh
HEAD_TILT_DEG = -5.0
SAMPLE_MATERIAL = Tungsten
SQUARE_NX, SQUARE_NY, SQUARE_NZ = 21, 21, 15
BUTTON_DR_MM, BUTTON_DZ_MM = 0.25, 0.25

# Physics & boundary conditions
H_SIDE = 750.0         # W/(m^2 K) cylindrical/side graphite contact
T_GRAPHITE = 300.0     # K prescribed holder temperature
T_VESSEL = 300.0       # K enclosure radiation temperature
T_INITIAL = 300.0      # K
DT = 0.02              # s time step for full-discharge solve

# Visualization options
PLOT_SAMPLES_1D = ("Square W", "Button W")
EXPORT_PYVISTA_HTML = True
INTERACTIVE_3D = False
REFRESH_DATA = False


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 2. Geometry, Materials & Mesh
    # -----------------------------------------------------------------------
    geo = TiltedInsertHeadGeometry(head_tilt_deg=HEAD_TILT_DEG)
    plot_tilted_head_geometry(geo, save_path=OUTDIR / "geometry_2d.png")
    sim = PFCSimulation(
        material=SAMPLE_MATERIAL,
        cross_section="square",
        width_mm=geo.sample_width_mm,
        length_mm=geo.sample_length_mm,
        thickness_mm=geo.sample_depth_mm,
        toroidal_tilt_deg=0.0,
        q_parallel=1.0,
        alpha_B_deg=90.0,
        h_contact_side=H_SIDE,
        h_contact_bottom=0.0,
        T_graphite=T_GRAPHITE,
        T_vessel=T_VESSEL,
        evaporation=False,
        nx=SQUARE_NX,
        ny=SQUARE_NY,
        nz=SQUARE_NZ,
    )
    square_solver = Solver3D(
        sim.geometry, sim.material, sim.plasma, sim.profile, sim.boundary, rear_bc="vacuum"
    )
    button_solver = SteppedButtonSolver(
        geo,
        h_side=H_SIDE,
        T_graphite=T_GRAPHITE,
        T_vessel=T_VESSEL,
        dr_mm=BUTTON_DR_MM,
        dz_mm=BUTTON_DZ_MM,
        material=SAMPLE_MATERIAL,
    )

    # -----------------------------------------------------------------------
    # 3. Experimental Data (full DIII-D shot 207739 discharge + 3D snapshot)
    # -----------------------------------------------------------------------
    raw = fetch_shot_history(
        SHOT, PROBES, cache_path=OUTDIR / f"shot_{SHOT}_history.npz", refresh=REFRESH_DATA
    )
    edges, parallel, perpendicular, _ = prepare_tilted_head_shot_load(raw, geo, dt=DT)
    duration_s = float(edges[-1] - edges[0])
    flux_fn = BinnedFlux(edges, perpendicular, relative=True)

    snap_path = OUTDIR / f"shot_{SHOT}_snapshot.json"
    if REFRESH_DATA or not snap_path.exists():
        snapshot = fetch_head_snapshot(SHOT, SNAPSHOT_TIME_MS)
        save_head_snapshot(snapshot, snap_path)
    else:
        snapshot = json.loads(snap_path.read_text(encoding="utf8"))
    load = project_tilted_head_load(geo, snapshot)
    q_perp_snap = load["q_perp_W_m2"]

    # -----------------------------------------------------------------------
    # 4. Compute (full discharge)
    # -----------------------------------------------------------------------
    square_solver.top_flux = lambda t: np.full(len(square_solver.top_areas), flux_fn(t))
    square_res = square_solver.solve(t_total=duration_s, dt=DT, T_initial=T_INITIAL)
    button_res = button_solver.solve(q_perp=flux_fn, duration=duration_s, dt=DT, T_initial=T_INITIAL)

    summary = {
        "shot": SHOT,
        "discharge_window_s": [round(float(edges[0]), 3), round(float(edges[-1]), 3)],
        "peak_q_perp_MW_m2": round(float(np.max(perpendicular)) / 1e6, 3),
        "snapshot_q_perp_MW_m2": round(q_perp_snap / 1e6, 3),
        "square_peak_K": round(float(square_res.peak_temperature), 2),
        "button_peak_K": round(float(button_res.peak_surface), 2),
    }
    (OUTDIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2))

    # -----------------------------------------------------------------------
    # 5. Visualize (1D Matplotlib history + 3D PyVista surface flux)
    # -----------------------------------------------------------------------
    t_shot = edges[0] + square_res.time
    series_T = {
        "Square W": square_res.T_max_surface,
        "Button W": button_res.surface_temperature.max(axis=1),
    }
    plot_sample_history(
        t_shot,
        series_T,
        samples=PLOT_SAMPLES_1D,
        quantity="temperature",
        melting_point_K=SAMPLE_MATERIAL.melting_point,
        melting_label=f"W melt ({SAMPLE_MATERIAL.melting_point:.0f} K)",
        heat_flux_time=0.5 * (edges[:-1] + edges[1:]),
        heat_flux_mw_m2=perpendicular / 1e6,
        title=f"WEST inserts  |  DIII-D {SHOT} full discharge",
        save_path=OUTDIR / "temperature_history.png",
    )

    meshes = surface_meshes(geo, world=True)
    attach_tilted_head_flux(geo, meshes, q_perp_snap, load)
    clim = tilted_head_flux_color_limits(meshes)
    p = make_plotter(off_screen=not INTERACTIVE_3D)
    first = True
    for name, mesh in meshes.items():
        if "q_perp_MW_m2" in mesh.cell_data:
            p.add_mesh(
                mesh,
                scalars="q_perp_MW_m2",
                cmap="inferno",
                clim=clim,
                lighting=False,
                show_scalar_bar=first,
                scalar_bar_args=make_scalar_bar("Perpendicular heat flux [MW/m²]"),
            )
            first = False
        else:
            p.add_mesh(mesh, color="#495664", smooth_shading=True, specular=0.2)
    p.add_text(f"WEST sample head  /  q_perp = {q_perp_snap / 1e6:.2f} MW/m²", position="upper_left", font_size=18, color="white")
    configure_camera(p, (0.0, 0.0, 0.0), geo.outer_diameter_mm * 1.15)
    p.screenshot(str(OUTDIR / "flux.png"))
    if EXPORT_PYVISTA_HTML:
        export_plotter_html(p, OUTDIR / "flux.html")
    if INTERACTIVE_3D:
        p.show()
    else:
        p.close()


if __name__ == "__main__":
    main()
