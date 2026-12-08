"""WEST sample head: coupled 4-part adaptive tetrahedral CAD/FEM simulation.

Edit the configuration constants below and run directly:
    python examples/west_sample_cad/run.py
"""
import json
import os
from pathlib import Path
import numpy as np

from pfc_thermal.cad import MeshOptions, load_or_mesh_assembly
from pfc_thermal.cad.pyvista import render_cad_snapshot
from pfc_thermal.cad.thermal import CADAssemblySolver
from pfc_thermal.diiid import fetch_shot_history
from pfc_thermal.dimes_head import (
    TiltedInsertHeadGeometry,
    build_tilted_head_cad,
    plot_tilted_head_geometry,
    prepare_tilted_head_shot_load,
    require_exposed_inserts,
)
from pfc_thermal.materials import Graphite, Tungsten
from pfc_thermal.tools import BinnedFlux
from pfc_thermal.visualization import plot_sample_history

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
OUTDIR = Path(__file__).resolve().parent / "output"
SHOT = 207739
PROBES = ("S-6", "S-7")

# Geometry, materials & adaptive Gmsh mesh
HEAD_TILT_DEG = -5.0
SAMPLE_SIZE_MM = 0.7
HEAD_SIZE_MM = 2.5
REUSE_MESH = True
GMSH_THREADS = min(os.cpu_count() or 4, 8)
PART_MATERIALS = {
    "square_sample": Tungsten,
    "button": Tungsten,
    "center_head": Graphite,
    "outer_head": Graphite,
}

# Physics & solver parameters
H_CONTACT = 750.0      # W/(m^2 K) side contact conductance
T_VESSEL = 300.0       # K enclosure radiation temperature
T_FIXED = 300.0        # K holder underside heat sink
T_INITIAL = 300.0      # K
DT = 0.05              # s time step for full-discharge solve
SNAPSHOT_INTERVAL_S = 0.25

# Visualization options: arbitrary radial (y=const) and tangential (x=const) cuts [mm]
X_CUTS_MM = (-6.1, 10.2)  # tangential cuts through square center and button center
Y_CUTS_MM = (0.4,)        # radial cut through both inserts
PLOT_SAMPLES_1D = ("square_sample", "button", "center_head")
INTERACTIVE_3D = False
REFRESH_DATA = False


def validate_mesh(mesh, g):
    """Verify meshed part volumes against exact CAD and analytic insert dimensions."""
    records = mesh.validate_measures()
    expected = dict(
        square_sample=g.sample_width_mm * g.sample_length_mm * g.sample_depth_mm,
        button=np.pi / 4 * (
            g.feature_diameter_mm**2 * g.button_neck_depth_mm
            + g.button_body_diameter_mm**2 * g.button_body_depth_mm
        ),
    )
    for name, volume in expected.items():
        if not np.isclose(records[name]["cad_volume_mm3"], volume, rtol=1e-8):
            raise AssertionError("CAD insert volume differs from supplied dimensions")
    return records


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 2. Geometry, Materials & Adaptive Tetrahedral Mesh
    # -----------------------------------------------------------------------
    geo = TiltedInsertHeadGeometry(head_tilt_deg=HEAD_TILT_DEG)
    plot_tilted_head_geometry(geo, save_path=OUTDIR / "geometry_2d.png")
    require_exposed_inserts(geo)
    assembly, mesh, cad_s = load_or_mesh_assembly(
        OUTDIR / "head.step",
        OUTDIR / "head.vtu",
        MeshOptions(sample_size_mm=SAMPLE_SIZE_MM, head_size_mm=HEAD_SIZE_MM, threads=GMSH_THREADS),
        builder_fn=lambda p: build_tilted_head_cad(p, geo),
        reuse=REUSE_MESH,
        msh_path=OUTDIR / "head.msh",
        material_overrides=PART_MATERIALS,
    )
    validate_mesh(mesh, geo)
    print(f"CAD & mesh ready: {len(mesh.tetrahedra):,} tets, {len(mesh.points_mm):,} nodes ({cad_s + mesh.elapsed_s:.2f} s)")

    # -----------------------------------------------------------------------
    # 3. Physics & Boundary Conditions
    # -----------------------------------------------------------------------
    solver = CADAssemblySolver(mesh, h_contact=H_CONTACT, T_vessel=T_VESSEL, T_fixed=T_FIXED, exact_measures=True)

    # -----------------------------------------------------------------------
    # 4. Experimental Data (full DIII-D shot 207739 discharge)
    # -----------------------------------------------------------------------
    raw = fetch_shot_history(
        SHOT, PROBES, cache_path=OUTDIR / f"shot_{SHOT}_history.npz", refresh=REFRESH_DATA
    )
    edges, parallel, perpendicular, _ = prepare_tilted_head_shot_load(raw, geo, dt=DT)
    duration_s = float(edges[-1] - edges[0])
    flux_fn = BinnedFlux(edges, perpendicular, relative=True)

    # -----------------------------------------------------------------------
    # 5. Compute (full discharge)
    # -----------------------------------------------------------------------
    result = solver.solve(
        q_perp=flux_fn,
        duration=duration_s,
        dt=DT,
        T_initial=T_INITIAL,
        snapshot_interval=SNAPSHOT_INTERVAL_S,
        allow_above_melting=True,
    )
    peak_snap_idx = int(np.argmax(result.temperature.max(axis=1)))
    snap_npz = OUTDIR / "temperature_peak.npz"
    result.save_snapshot(snap_npz, solver, snapshot=peak_snap_idx)

    summary = {
        "shot": SHOT,
        "discharge_window_s": [round(float(edges[0]), 3), round(float(edges[-1]), 3)],
        "tetrahedra": int(len(mesh.tetrahedra)),
        "dofs": int(solver.n_dofs),
        "solve_s": round(result.solve_seconds, 3),
        "peak_q_perp_MW_m2": round(float(np.max(perpendicular)) / 1e6, 3),
        "part_peaks_K": {name: round(float(np.max(arr)), 2) for name, arr in result.part_max.items()},
        "max_energy_residual_J": float(np.abs(result.balance_error_J).max()),
    }
    (OUTDIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2))

    # -----------------------------------------------------------------------
    # 6. Visualize (1D Matplotlib history + 3D PyVista radial & tangential cuts)
    # -----------------------------------------------------------------------
    t_shot = edges[0] + result.time
    plot_sample_history(
        t_shot,
        result.part_max,
        samples=PLOT_SAMPLES_1D,
        quantity="temperature",
        melting_point_K=Tungsten.melting_point,
        melting_label=f"W melt ({Tungsten.melting_point:.0f} K)",
        melting_samples=("square_sample", "button"),
        heat_flux_time=0.5 * (edges[:-1] + edges[1:]),
        heat_flux_mw_m2=perpendicular / 1e6,
        title=f"WEST coupled CAD/FEM  |  DIII-D {SHOT} full discharge",
        save_path=OUTDIR / "temperature_history.png",
    )
    render_cad_snapshot(
        snap_npz,
        x_cuts=X_CUTS_MM,
        y_cuts=Y_CUTS_MM,
        shot_label=f"WEST CAD/FEM  |  DIII-D {SHOT}",
        out_sections_png=OUTDIR / "temperature_sections.png",
        out_sections_html=OUTDIR / "temperature_sections.html",
        interactive=INTERACTIVE_3D,
        in_subprocess=True,
    )


if __name__ == "__main__":
    main()
