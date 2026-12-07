"""Seven-button DiMES head (DIII-D shot 187181): finite-volume thermal & surface heat flux.

Edit the configuration constants below and run directly:
    python examples/dimes_7_buttons/run.py
"""
import json
from pathlib import Path
import numpy as np

from pfc_thermal.diiid import DIMES_R_NOMINAL, DIMES_Z_NOMINAL, fetch_shot_history
from pfc_thermal.diiid.head_snapshot import fetch_head_snapshot, save_head_snapshot
from pfc_thermal.tools import (
    normalize_downward_bfield,
    piecewise_linear_bin_average,
    reconstruct_eich_profile,
)
from pfc_thermal.dimes_head import (
    DiMESMultiButtonGeometry,
    compute_multi_button_flux,
    hexagonal_button_layout,
    render_multi_button_flux_3d,
)
from pfc_thermal.dimes_head.solver import DiMESHeadSolver
from pfc_thermal.materials import Graphite, Tungsten
from pfc_thermal.visualization import plot_sample_history, plot_surface_flux_overview

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
OUTDIR = Path(__file__).resolve().parent / "output"
SHOT = 187181
SNAPSHOT_TIME_MS = 3400.0
EVALUATION_TIME_S = 4.8

# S0 = center graphite calorimeter, S1-S2 = flush tungsten, S3-S6 = 15-deg angled tungsten.
SAMPLE_LABELS = ("S0", "S3", "S4", "S5", "S6", "S1", "S2")
PITCH_MM = 10.92
TILTED_INDICES = (1, 2, 3, 4)
FLOW_SIGN = -1  # Bt < 0, Ip > 0: field-aligned flow travels along -y

# Mesh and physics parameters
SURFACE_RESOLUTION = 240
FV_SPACING_MM = 1.0
FV_DZ_MM = 1.0
FV_SURFACE_DZ_MM = 0.5
PROFILE_MODE = "eich"  # "eich" or "uniform"
EICH_SPREADING_MM = 3.0
H_SIDE = 0.0           # W/(m^2 K) cylindrical sidewall contact
H_LIP = 750.0          # W/(m^2 K) retaining-lip contact
T_INITIAL = 400.0      # K (inter-shot ratcheting)

# Visualization options
PLOT_SAMPLES_1D = ("S0", "S1", "S2", "S3", "S4", "S5", "S6", "Graphite")
EXPORT_PYVISTA_HTML = True
INTERACTIVE_3D = False
REFRESH_DATA = False


def build_fv_shot_load(solver, raw, edges, radial_scale_fn=None):
    """Piecewise-linear bin-averaged probe load with midpoint EFIT shadowing."""
    t, q = raw["probe_time"], raw["parallel"]
    ft, field = raw["field_time"], raw["field"]
    mean_flux = piecewise_linear_bin_average(t, q, edges)
    faces = solver.faces
    exposed = faces[:, 2] == 0
    origins = faces[exposed, 3:6].copy()
    wall = solver.is_sample[solver.fc[exposed]] & (faces[exposed, 8] == 0)
    for button in solver.geometry.buttons:
        delta = origins[:, :2] - [button.sample_x, button.sample_y]
        dist = np.linalg.norm(delta, axis=1)
        near = wall & (dist < button.sample_diameter / 2 + solver.dx)
        origins[near, :2] = (
            [button.sample_x, button.sample_y]
            + delta[near] / dist[near, None] * button.sample_diameter / 2 * (1 + 1e-10)
        )
    radial_scale = (
        np.ones(len(origins))
        if radial_scale_fn is None
        else np.asarray(radial_scale_fn(origins[:, 0]), float)
    )

    def incident(time_s):
        idx = int(np.clip(np.searchsorted(edges, time_s) - 1, 0, len(mean_flux) - 1))
        flux = np.zeros(len(faces))
        if mean_flux[idx] > 0:
            b_vec = np.array([np.interp(time_s, ft, comp) for comp in field.T])
            _, d = normalize_downward_bfield(b_vec)
            visible = np.logical_and.reduce([b.visible_along(*origins.T, d) for b in solver.geometry.buttons])
            flux[exposed] = mean_flux[idx] * radial_scale * np.maximum(0.0, -faces[exposed, 6:9] @ d) * visible
        return flux

    return incident


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 2. Geometry, Materials & Mesh
    # -----------------------------------------------------------------------
    buttons = hexagonal_button_layout(
        pitch_mm=PITCH_MM, tilted=TILTED_INDICES, flow_sign=FLOW_SIGN, tilt_deg=15.0
    )
    # S0 (index 0) is Graphite; S1-S6 (indices 1..6) are Tungsten.
    assembly_geo = DiMESMultiButtonGeometry(buttons, sample_indices=range(1, 7))
    solver = DiMESHeadSolver(
        assembly_geo,
        sample_material=Tungsten,
        holder_material=Graphite,
        spacing_mm=FV_SPACING_MM,
        dz_mm=FV_DZ_MM,
        surface_dz_mm=FV_SURFACE_DZ_MM,
        h_side=H_SIDE,
        h_lip=H_LIP,
    )

    # -----------------------------------------------------------------------
    # 3. Experimental Data (DIII-D shot 187181 snapshot + full-shot history)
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

    # -----------------------------------------------------------------------
    # 4. Physics & Compute (Surface Heat Flux + Transient FV Thermal)
    # -----------------------------------------------------------------------
    flux_data = compute_multi_button_flux(
        snapshot, buttons, SAMPLE_LABELS,
        resolution=SURFACE_RESOLUTION, profile_mode=PROFILE_MODE, spreading_mm=EICH_SPREADING_MM,
    )
    (OUTDIR / "flux_summary.json").write_text(json.dumps(flux_data["summary"], indent=2) + "\n", encoding="utf8")

    q_par_fn, profile_info = reconstruct_eich_profile(snapshot, mode=PROFILE_MODE, spreading_mm=EICH_SPREADING_MM)
    radial_scale_fn = (
        None if PROFILE_MODE == "uniform"
        else (lambda x_m: q_par_fn(x_m) / (profile_info["anchor_q_parallel_MW_m2"] * 1e6))
    )

    with np.load(hist_path) as raw:
        end = float(np.ceil(raw["probe_time"][-1] * 50) / 50)
        steps = round(end * 50)
        edges = np.linspace(0.0, end, steps + 1)
        load_cb = build_fv_shot_load(solver, raw, edges, radial_scale_fn=radial_scale_fn)
        result = solver.solve(
            t_total=end, dt=np.nextafter(end / steps, np.inf), T_initial=T_INITIAL, face_flux=load_cb
        )

    centers = np.column_stack([solver.x[solver.coords[:, 0]], solver.y[solver.coords[:, 1]]])
    nearest = np.argmin([np.linalg.norm(centers - [b.sample_x, b.sample_y], axis=1) for b in buttons], axis=0)
    s0_mask = buttons[0].sample_solid_mask(centers[:, 0], centers[:, 1], solver.z)
    series_T = {
        SAMPLE_LABELS[0]: result.temperatures[:, s0_mask].max(axis=1),
        **{SAMPLE_LABELS[i]: result.temperatures[:, solver.is_sample & (nearest == i)].max(axis=1) for i in range(1, 7)},
        "Graphite": result.temperatures[:, ~solver.is_sample].max(axis=1),
    }

    eval_idx = int(np.argmin(np.abs(edges - EVALUATION_TIME_S)))
    result.save_snapshot(OUTDIR / "temperature_4800ms.npz", snapshot=eval_idx)
    summary = {
        "samples_at_4p8_K": {lbl: float(series_T[lbl][eval_idx]) for lbl in SAMPLE_LABELS},
        "graphite_at_4p8_K": float(series_T["Graphite"][eval_idx]),
        "incident_energy_J": float(result.energy_in[-1]),
        "max_energy_residual_J": float(np.abs(result.energy_balance_error).max()),
        "profile": profile_info,
    }
    (OUTDIR / "thermal_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2))

    # -----------------------------------------------------------------------
    # 5. Visualize (Matplotlib 1D & 2D/3D overview + PyVista 3D flux)
    # -----------------------------------------------------------------------
    styles = {
        **{SAMPLE_LABELS[i]: {"ls": "-" if i in TILTED_INDICES else "--"} for i in range(7)},
        "Graphite": {"color": ".35", "ls": ":"},
    }
    plot_sample_history(
        edges, series_T, samples=PLOT_SAMPLES_1D, quantity="temperature",
        reference_time_s=EVALUATION_TIME_S, styles=styles,
        title=f"DIII-D {SHOT}  |  FV temperature evolution (S1-S6 tungsten, S0/head graphite)",
        save_path=OUTDIR / "maximum_temperature_history.png",
    )
    plot_surface_flux_overview(
        flux_data["top_surfaces"], buttons, SAMPLE_LABELS, flux_data["incoming"],
        sidewalls=flux_data["sidewalls"],
        osp_offset_mm=snapshot["outer_strike_point"]["radius_offset_m"] * 1e3,
        title=f"DiMES 7-button head  |  DIII-D {SHOT}  |  {SNAPSHOT_TIME_MS:g} ms",
        subtitle=f"{profile_info['description']}  |  EFIT {snapshot['field']['time_ms']:g} ms",
        flip_y=True,
        save_path=OUTDIR / "perpendicular_heat_flux.png",
    )
    render_multi_button_flux_3d(
        snapshot, buttons, SAMPLE_LABELS, flux_data, OUTDIR,
        html=EXPORT_PYVISTA_HTML, interactive=INTERACTIVE_3D,
    )


if __name__ == "__main__":
    main()
