"""Seven-button DiMES head (DIII-D shot 187181): adaptive tetrahedral CAD/FEM simulation.

Edit the configuration constants below and run directly:
    python examples/dimes_7_buttons_cad/run.py
"""
import json
import os
from pathlib import Path
import numpy as np

from pfc_thermal.cad import (
    MeshOptions,
    build_dimes_head_cad,
    load_or_mesh_assembly,
)
from pfc_thermal.cad.pyvista import render_cad_snapshot
from pfc_thermal.cad.thermal import CADAssemblySolver
from pfc_thermal.diiid import DIMES_R_NOMINAL, DIMES_Z_NOMINAL, fetch_shot_history
from pfc_thermal.diiid.head_snapshot import fetch_head_snapshot, save_head_snapshot
from pfc_thermal.tools import normalize_downward_bfield, reconstruct_eich_profile
from pfc_thermal.dimes_head import hexagonal_button_layout
from pfc_thermal.materials import Graphite, Tungsten
from pfc_thermal.visualization import plot_sample_history

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
OUTDIR = Path(__file__).resolve().parent / "output"
SHOT = 187181
SNAPSHOT_TIME_MS = 3400.0
EVALUATION_TIME_S = 4.8

SAMPLE_LABELS = ("S0", "S3", "S4", "S5", "S6", "S1", "S2")
PITCH_MM = 10.92
TILTED_INDICES = (1, 2, 3, 4)
FLOW_SIGN = -1  # Bt < 0, Ip > 0: field-aligned flow travels along -y

# Materials: S0 (center calorimeter) = Graphite; S1-S6 = Tungsten
BUTTON_MATERIALS = {0: Graphite, **{i: Tungsten for i in range(1, 7)}}

# Adaptive Gmsh mesh parameters
SAMPLE_SIZE_MM = 0.5
HEAD_SIZE_MM = 2.5
REUSE_MESH = True
GMSH_THREADS = min(os.cpu_count() or 4, 8)

# Physics & solver parameters
CONTACT_MODE = "lip"   # "lip" (retaining lip only) or "all"
H_CONTACT = 750.0      # W/(m^2 K)
T_INITIAL = 400.0      # K
T_VESSEL = 300.0       # K
DT = 0.02              # s
PROFILE_MODE = "eich"  # "eich" or "uniform"
EICH_SPREADING_MM = 3.0

# Visualization options
PLOT_SAMPLES_1D = ("S0", "S1", "S2", "S3", "S4", "S5", "S6", "Graphite")
PLOT_SAMPLES_3D = None         # e.g. ("S6", "S5") or None for top-2 hottest
SECTION_AXIS = "tangential"    # "tangential" (x = sample_x) or "radial" (y = sample_y)
INTERACTIVE_3D = False
REFRESH_DATA = False


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 2. Geometry, Materials & Adaptive Tetrahedral Mesh
    # -----------------------------------------------------------------------
    buttons = hexagonal_button_layout(
        pitch_mm=PITCH_MM, tilted=TILTED_INDICES, flow_sign=FLOW_SIGN, tilt_deg=15.0
    )
    material_overrides = {
        **{f"button_{i}": mat for i, mat in BUTTON_MATERIALS.items()},
        "graphite_head": Graphite,
    }
    assembly, mesh, cad_s = load_or_mesh_assembly(
        OUTDIR / "head.step",
        OUTDIR / "head.vtu",
        MeshOptions(sample_size_mm=SAMPLE_SIZE_MM, head_size_mm=HEAD_SIZE_MM, threads=GMSH_THREADS),
        builder_fn=lambda p: build_dimes_head_cad(
            buttons, p, button_materials=BUTTON_MATERIALS, contact_mode=CONTACT_MODE,
            assembly_name="dimes_7_buttons",
        ),
        reuse=REUSE_MESH,
        msh_path=OUTDIR / "head.msh",
        material_overrides=material_overrides,
    )
    print(f"CAD & mesh ready: {len(mesh.tetrahedra):,} tets, {len(mesh.points_mm):,} nodes ({cad_s + mesh.elapsed_s:.2f} s)")

    # -----------------------------------------------------------------------
    # 3. Physics & Boundary Conditions
    # -----------------------------------------------------------------------
    solver = CADAssemblySolver(mesh, h_contact=H_CONTACT, T_vessel=T_VESSEL, T_fixed=T_VESSEL, exact_measures=True)

    # -----------------------------------------------------------------------
    # 4. Experimental Data
    # -----------------------------------------------------------------------
    snap_path = OUTDIR / "shot_inputs.json"
    if REFRESH_DATA or not snap_path.exists():
        snapshot = fetch_head_snapshot(SHOT, SNAPSHOT_TIME_MS, allow_distant_probes=True)
        save_head_snapshot(snapshot, snap_path)
    else:
        snapshot = json.loads(snap_path.read_text(encoding="utf8"))

    hist_path = OUTDIR / "shot_187181_history.npz"
    if REFRESH_DATA or not hist_path.exists():
        fetch_shot_history(
            SHOT, probes=["S-1"], r_m=DIMES_R_NOMINAL, z_m=DIMES_Z_NOMINAL,
            cache_path=hist_path, refresh=True,
        )

    q_par_fn, profile_info = reconstruct_eich_profile(snapshot, mode=PROFILE_MODE, spreading_mm=EICH_SPREADING_MM)
    radial_scale_fn = (
        None if PROFILE_MODE == "uniform"
        else (lambda x_m: q_par_fn(x_m) / (profile_info["anchor_q_parallel_MW_m2"] * 1e6))
    )

    # -----------------------------------------------------------------------
    # 5. Compute
    # -----------------------------------------------------------------------
    with np.load(hist_path) as raw:
        end = float(np.ceil(raw["probe_time"][-1] / DT) * DT)
        steps = int(round(end / DT))
        edges = np.linspace(0.0, end, steps + 1)
        nodal_power = solver.make_directional_flux_callback(
            buttons,
            probe_time=raw["probe_time"],
            probe_q_parallel=raw["parallel"],
            edges=edges,
            field_time=raw["field_time"],
            field_r_phi_z=raw["field"],
            radial_scale_fn=radial_scale_fn,
        )
        result = solver.solve(
            duration=end, dt=DT, T_initial=T_INITIAL, snapshot_interval=0.1,
            nodal_power=nodal_power, allow_above_melting=True,
        )

    snap_idx = int(np.argmin(np.abs(result.snapshot_time - EVALUATION_TIME_S)))
    snap_npz = OUTDIR / "temperature_4800ms_tet.npz"
    result.save_snapshot(snap_npz, solver, snapshot=snap_idx)

    series_T = {
        **{SAMPLE_LABELS[i]: result.part_max[f"button_{i}"] for i in range(len(buttons))},
        "Graphite": result.part_max["graphite_head"],
    }
    t48_idx = int(np.argmin(np.abs(result.time - EVALUATION_TIME_S)))
    summary = {
        "tetrahedra": int(len(mesh.tetrahedra)),
        "dofs": int(solver.n_dofs),
        "solve_s": round(result.solve_seconds, 3),
        "samples_at_4p8_K": {lbl: float(series_T[lbl][t48_idx]) for lbl in SAMPLE_LABELS},
        "graphite_at_4p8_K": float(series_T["Graphite"][t48_idx]),
        "max_energy_residual_J": float(np.abs(result.balance_error_J).max()),
    }
    (OUTDIR / "thermal_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2))

    # -----------------------------------------------------------------------
    # 6. Visualize (1D Matplotlib history + 3D PyVista temperature & mesh)
    # -----------------------------------------------------------------------
    styles = {
        **{SAMPLE_LABELS[i]: {"ls": "-" if i in TILTED_INDICES else "--"} for i in range(len(buttons))},
        "Graphite": {"color": ".35", "ls": ":"},
    }
    plot_sample_history(
        result.time, series_T, samples=PLOT_SAMPLES_1D, quantity="temperature",
        reference_time_s=EVALUATION_TIME_S, styles=styles,
        title=f"DIII-D {SHOT}  |  Adaptive tetrahedral FEM (S1-S6 tungsten, S0/head graphite)",
        save_path=OUTDIR / "maximum_temperature_history.png",
    )

    b_down, incoming = normalize_downward_bfield(snapshot["field"]["B_R_phi_Z_T"])
    render_cad_snapshot(
        snap_npz,
        buttons=buttons,
        sample_labels=SAMPLE_LABELS,
        samples=PLOT_SAMPLES_3D,
        section_axis=SECTION_AXIS,
        incoming_direction=incoming,
        magnetic_direction=b_down,
        strike_radius_offset=snapshot["outer_strike_point"]["radius_offset_m"],
        shot_label=f"DIII-D {SHOT}",
        out_temp_png=OUTDIR / "temperature_pyvista.png",
        out_temp_html=OUTDIR / "temperature_pyvista.html",
        out_mesh_png=OUTDIR / "mesh_section.png",
        out_mesh_html=OUTDIR / "mesh_section.html",
        interactive=INTERACTIVE_3D,
        in_subprocess=True,
    )


if __name__ == "__main__":
    main()
