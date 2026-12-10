"""Subprocess worker for Gmsh CAD/meshing, DIII-D fetching, and CAD FEM solves.

Running Gmsh and thermal solves in a separate process prevents Windows OpenGL
DLL conflicts with PyVista/Qt, keeps the GUI responsive, and enables clean
cancellation and live progress streaming over stdout JSON lines.
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .state import ProjectState


def _emit(event_type: str, **payload: Any) -> None:
    print(json.dumps({"type": event_type, **payload}), flush=True)


def _buttons_from_geometry(state: ProjectState):
    if state.geometry.source != "preset":
        return None
    from ..dimes_head import DiMESHeadGeometry, hexagonal_button_layout

    preset = state.geometry.preset_name
    p = state.geometry.params
    if preset == "dimes_7_buttons":
        return hexagonal_button_layout(
            pitch_mm=float(p.get("pitch_mm", 10.92)),
            tilted=tuple(int(i) for i in p.get("tilted_indices", [1, 2, 3, 4])),
            flow_sign=int(p.get("flow_sign", -1)),
            tilt_deg=float(p.get("tilt_deg", 15.0)),
        )
    if preset == "single_button":
        return [
            DiMESHeadGeometry(
                head_diameter_mm=float(p.get("head_diameter_mm", 50.0)),
                head_depth_mm=float(p.get("head_depth_mm", 10.0)),
                sample_diameter_mm=float(p.get("sample_diameter_mm", 6.0)),
                tilt_deg=float(p.get("tilt_deg", 15.0)),
                protrusion_mm=float(p.get("protrusion_mm", 1.19)),
                ramp_sign=int(p.get("flow_sign", -1)),
            )
        ]
    return None


def _apply_state_to_assembly(assembly, state: ProjectState):
    """Apply part materials (built-in or custom) and surface BC kinds from ProjectState."""
    for part_name, mat_name in state.part_materials.items():
        if part_name in assembly.parts and mat_name:
            assembly.parts[part_name].assign_material(state.resolve_material(mat_name))
    for s_info in state.surfaces:
        if s_info.part_name in assembly.parts:
            surfs = assembly.parts[s_info.part_name].surfaces
            if 0 <= s_info.surface_id < len(surfs):
                surfs[s_info.surface_id].kind = s_info.kind


def _extract_assembly_info(assembly) -> Dict[str, Any]:
    part_names = list(assembly.parts.keys())
    part_materials = {}
    surfaces = []
    for name, part in assembly.parts.items():
        part_materials[name] = part.material_name or "tungsten"
        for idx, s in enumerate(part.surfaces):
            surfaces.append(
                {
                    "part_name": name,
                    "surface_id": idx,
                    "name": s.name or f"{name}_surf_{idx}",
                    "kind": s.kind,
                    "area_mm2": float(s.area_mm2),
                    "geometry_type": str(s.geometry_type),
                    "neighbors": list(s.neighbors),
                    "center_mm": [float(c) for c in s.center_mm],
                }
            )
    return {
        "part_names": part_names,
        "part_materials": part_materials,
        "surfaces": surfaces,
    }


def cmd_build_geometry(state: ProjectState) -> Dict[str, Any]:
    from ..cad import CADAssembly, build_dimes_head_cad, tessellate_assembly_surfaces
    from ..dimes_head.tilted_head import TiltedInsertHeadGeometry, build_tilted_head_cad
    from ..materials import Graphite, Tungsten

    work = Path(state.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    step_path = work / "model.step"

    if state.geometry.source == "step":
        src = Path(state.geometry.step_path).resolve()
        if not src.exists():
            raise FileNotFoundError(f"STEP file not found: {src}")
        step_path = src
        _emit("log", text=f"Importing STEP assembly: {step_path}")
        assembly = CADAssembly.from_step(step_path)
    else:
        preset = state.geometry.preset_name
        p = state.geometry.params
        _emit("log", text=f"Building parametric preset '{preset}'...")
        if preset == "single_button":
            buttons = _buttons_from_geometry(state)
            assembly = build_dimes_head_cad(
                buttons,
                step_path,
                button_materials=[Tungsten],
                contact_mode=str(p.get("contact_mode", "lip")),
                assembly_name="single_button",
            )
        elif preset == "dimes_7_buttons":
            buttons = _buttons_from_geometry(state)
            mats = {0: Graphite, **{i: Tungsten for i in range(1, len(buttons))}}
            assembly = build_dimes_head_cad(
                buttons,
                step_path,
                button_materials=mats,
                contact_mode=str(p.get("contact_mode", "lip")),
                assembly_name="dimes_7_buttons",
            )
        elif preset == "tilted_head":
            geo = TiltedInsertHeadGeometry(
                head_tilt_deg=float(p.get("head_tilt_deg", -5.0)),
                outer_diameter_mm=float(p.get("outer_diameter_mm", 47.75)),
                holder_depth_mm=float(p.get("holder_depth_mm", 8.0)),
            )
            assembly = build_tilted_head_cad(step_path, geo)
        else:
            raise ValueError(f"Unknown preset: {preset!r}")

    pick_path = work / "pick_mesh.npz"
    _emit("log", text="Tessellating B-rep surfaces for 3D viewport & face picking...")
    tessellate_assembly_surfaces(assembly, max_size_mm=2.0, threads=state.mesh.threads, out_path=pick_path)
    info = _extract_assembly_info(assembly)
    info["step_path"] = str(step_path)
    info["pick_mesh_path"] = str(pick_path)
    _emit("log", text=f"Geometry ready: {len(info['part_names'])} parts, {len(info['surfaces'])} B-rep faces.")
    return info


def cmd_mesh(state: ProjectState) -> Dict[str, Any]:
    from ..cad import CADAssembly, MeshOptions, mesh_assembly

    work = Path(state.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    step_path = Path(state.step_path)
    if not step_path.exists():
        raise FileNotFoundError(f"STEP file not found: {step_path}")

    assembly = CADAssembly.from_step(step_path)
    _apply_state_to_assembly(assembly, state)
    # Only save manifest if all materials are built-in (custom materials live in ProjectState).
    from ..materials import MATERIAL_REGISTRY
    if all(m in MATERIAL_REGISTRY for m in state.part_materials.values()):
        assembly.save_manifest()

    opts = MeshOptions(
        sample_size_mm=float(state.mesh.sample_size_mm),
        head_size_mm=float(state.mesh.head_size_mm),
        threads=int(state.mesh.threads),
    )
    _emit("log", text=f"Meshing assembly (sample={opts.sample_size_mm} mm, head={opts.head_size_mm} mm)...")
    vtu_path = work / "model.vtu"
    msh_path = work / "model.msh"
    mesh = mesh_assembly(assembly, options=opts, msh_path=msh_path)
    mesh.write(vtu_path)
    measures = mesh.validate_measures()
    stats = {
        "tetrahedra": int(len(mesh.tetrahedra)),
        "nodes": int(len(mesh.points_mm)),
        "elapsed_s": round(float(mesh.elapsed_s), 3),
        "quality": mesh.quality,
        "measures": measures,
    }
    _emit("log", text=f"Mesh complete: {stats['tetrahedra']:,} tets, {stats['nodes']:,} nodes ({stats['elapsed_s']:.2f} s).")
    return {"mesh_vtu_path": str(vtu_path), "mesh_stats": stats}


def cmd_fetch_shot(state: ProjectState) -> Dict[str, Any]:
    from ..diiid import DIMES_R_NOMINAL, DIMES_Z_NOMINAL, fetch_shot_history
    from ..diiid.head_snapshot import fetch_head_snapshot, save_head_snapshot

    work = Path(state.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    shot = int(state.physics.shot)
    t_ms = float(state.physics.snapshot_time_ms)
    probes = list(state.physics.probes) or ["S-1"]

    snap_path = work / f"shot_{shot}_snapshot.json"
    hist_path = work / f"shot_{shot}_history.npz"
    _emit("log", text=f"Fetching DIII-D shot {shot} snapshot at {t_ms:g} ms...")
    snapshot = fetch_head_snapshot(shot, t_ms, allow_distant_probes=True)
    save_head_snapshot(snapshot, snap_path)
    _emit("log", text=f"Fetching DIII-D shot {shot} full history for probes {probes}...")
    raw = fetch_shot_history(
        shot, probes=probes, r_m=DIMES_R_NOMINAL, z_m=DIMES_Z_NOMINAL, cache_path=hist_path, refresh=False
    )
    _emit("log", text=f"Shot {shot} cached ({len(raw['probe_time'])} probe samples, {len(raw['field_time'])} EFIT slices).")
    return {
        "shot_snapshot_path": str(snap_path),
        "shot_history_path": str(hist_path),
        "alpha_B_deg": float(snapshot["field"]["alpha_B_deg"]),
        "B_R_phi_Z_T": snapshot["field"]["B_R_phi_Z_T"],
    }


def cmd_solve(state: ProjectState) -> Dict[str, Any]:
    from ..boundary import ConvectiveCooling
    from ..cad import CADAssembly, CADMesh
    from ..cad.thermal import CADAssemblySolver
    from ..tools import reconstruct_eich_profile

    work = Path(state.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    step_path = Path(state.step_path)
    vtu_path = Path(state.mesh_vtu_path)
    if not vtu_path.exists():
        raise FileNotFoundError("Generate the 3D mesh before running a study.")

    assembly = CADAssembly.from_step(step_path)
    _apply_state_to_assembly(assembly, state)
    mesh = CADMesh.read(vtu_path, assembly=assembly)

    conv = None
    if state.physics.use_convective:
        conv = ConvectiveCooling(
            h_coolant=float(state.physics.h_coolant),
            T_coolant=float(state.physics.T_coolant),
        )

    _emit("log", text=f"Initializing CADAssemblySolver ({len(mesh.tetrahedra):,} tets)...")
    solver = CADAssemblySolver(
        mesh,
        h_contact=float(state.physics.h_contact),
        T_vessel=float(state.physics.T_vessel),
        T_fixed=float(state.physics.T_fixed),
        exact_measures=True,
        convective_cooling=conv,
    )

    q_perp: Any = 0.0
    nodal_power = None
    duration = float(state.study.duration_s)
    dt = float(state.study.dt_s)
    flux_meta: Dict[str, Any] = {}

    if state.physics.load_mode == "uniform":
        q_perp = float(state.physics.q_perp_MW_m2) * 1e6
        flux_meta["q_peak_MW_m2"] = float(state.physics.q_perp_MW_m2)
    elif state.physics.load_mode == "directional":
        d = state.physics.incoming_unit_vector()
        q_par = float(state.physics.q_parallel_MW_m2) * 1e6
        buttons = _buttons_from_geometry(state)

        if buttons:
            def _dir_flux(name, centers_m, normals):
                proj = np.maximum(0.0, -(normals @ d))
                origins = centers_m.copy()
                sidewall = np.abs(normals[:, 2]) < 0.25
                if np.any(sidewall) and name.startswith("button_"):
                    b = buttons[int(name[len("button_"):])]
                    origins[sidewall, :2] = (
                        np.array([b.sample_x, b.sample_y])
                        + normals[sidewall, :2] * (b.sample_diameter * 0.5 * (1.0 + 1e-7))
                    )
                else:
                    origins += normals * 1e-7
                vis = np.logical_and.reduce([b.visible_along(*origins.T, d) for b in buttons])
                return q_par * proj * vis

            fixed_load = solver.assemble_nodal_power(_dir_flux)
            nodal_power = lambda _t, _load=fixed_load: _load
        else:
            # General 3D BVH ray tracing for tilted_head and arbitrary imported STEP assemblies!
            nodal_power, rt = solver.make_raytraced_flux_callback(q_par, incoming_direction=d)
            _emit(
                "log",
                text=(
                    f"3D BVH ray tracing ({rt.backend}): "
                    f"{int(rt.visible.sum())}/{len(rt.visible)} heated faces wetted ({rt.elapsed_s:.2f} s)."
                ),
            )
            flux_meta["raytrace_visible"] = rt.visible
        flux_meta["incoming"] = d
        flux_meta["b_down"] = d
        flux_meta["buttons"] = buttons
        flux_meta["q_par_fn"] = lambda x, _q=q_par: np.full_like(np.asarray(x, dtype=float), _q, dtype=float)
    elif state.physics.load_mode == "csv":
        csv_path = Path(state.physics.csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV waveform not found: {csv_path}")
        arr = np.loadtxt(csv_path, delimiter=",", comments="#")
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError("CSV waveform must have two columns: time_s, q_perp_W_m2")
        t_csv, q_csv = arr[:, 0], np.maximum(arr[:, 1], 0.0)
        q_perp = lambda t, _t=t_csv, _q=q_csv: float(np.interp(t, _t, _q, left=0.0, right=0.0))
        flux_meta["q_peak_MW_m2"] = float(np.max(q_csv)) / 1e6
    elif state.physics.load_mode == "diiid_shot":
        buttons = _buttons_from_geometry(state)
        if not buttons:
            raise ValueError("DIII-D directional shot mode requires a DiMES button preset.")
        snap_path = Path(state.physics.shot_snapshot_path)
        hist_path = Path(state.physics.shot_history_path)
        if not snap_path.exists() or not hist_path.exists():
            raise FileNotFoundError("Fetch or select DIII-D shot snapshot and history files first.")
        snapshot = json.loads(snap_path.read_text(encoding="utf-8"))
        q_par_fn, profile_info = reconstruct_eich_profile(
            snapshot, mode=state.physics.profile_mode, spreading_mm=float(state.physics.spreading_mm)
        )
        radial_scale_fn = (
            None
            if state.physics.profile_mode == "uniform"
            else (lambda x_m: q_par_fn(x_m) / (profile_info["anchor_q_parallel_MW_m2"] * 1e6))
        )
        with np.load(hist_path) as raw:
            end = float(np.ceil(raw["probe_time"][-1] / dt) * dt)
            duration = min(duration, end) if duration > 0 else end
            steps = max(1, int(round(duration / dt)))
            edges = np.linspace(0.0, duration, steps + 1)
            nodal_power = solver.make_directional_flux_callback(
                buttons,
                probe_time=raw["probe_time"],
                probe_q_parallel=raw["parallel"],
                edges=edges,
                field_time=raw["field_time"],
                field_r_phi_z=raw["field"],
                radial_scale_fn=radial_scale_fn,
            )
            # Capture snapshot directional flux for 3D heat-flux & arrow visualization.
            from ..tools import normalize_downward_bfield
            b_down, incoming = normalize_downward_bfield(snapshot["field"]["B_R_phi_Z_T"])
            flux_meta["b_down"] = b_down
            flux_meta["incoming"] = incoming
            flux_meta["buttons"] = buttons
            flux_meta["q_par_fn"] = q_par_fn
    else:
        raise ValueError(f"Unknown load_mode: {state.physics.load_mode!r}")

    def _on_progress(step: int, total: int, time_s: float, part_max: Dict[str, float]):
        _emit("progress", step=step, total=total, time_s=time_s, part_max=part_max)
        return True

    _emit("log", text=f"Solving '{state.study.name}' (duration={duration:g} s, dt={dt:g} s, DOFs={solver.n_dofs:,})...")
    result = solver.solve(
        q_perp=q_perp,
        duration=duration,
        dt=dt,
        T_initial=float(state.study.T_initial_K),
        snapshot_interval=float(state.study.snapshot_interval_s),
        nodal_power=nodal_power,
        allow_above_melting=bool(state.study.allow_above_melting),
        preconditioner=str(state.study.preconditioner),
        progress_callback=_on_progress,
    )

    safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in state.study.name).strip("_") or "study"
    result_npz = work / f"result_{safe_name}.npz"
    arrays: Dict[str, Any] = {
        "time": result.time,
        "snapshot_time": result.snapshot_time,
        "temperature": result.temperature,
        "points_mm": solver.mesh.points_mm,
        "tetrahedra": solver.mesh.tetrahedra,
        "part_ids": solver.mesh.part_ids,
        "part_names": np.array(solver.part_names),
        "energy_in": result.energy_in,
        "energy_radiated": result.energy_radiated,
        "energy_fixed": result.energy_fixed,
        "energy_internal": result.energy_internal,
        "balance_error_J": result.balance_error_J,
    }
    for name in solver.part_names:
        arrays[f"{name}_nodes"] = solver.part_nodes[name]
        arrays[f"{name}_dofs"] = solver.part_dofs[name]
        arrays[f"{name}_part_max"] = result.part_max[name]

    # Save heated-face triangles, outward normals, and q_perp [MW/m^2] for 3D flux & arrow view.
    if solver.heated_faces and solver.heated_geometry:
        h_tris, h_centers, h_normals, h_q = [], [], [], []
        rt_vis = flux_meta.get("raytrace_visible")
        rt_cursor = 0
        for (name, tri_nodes, _, _, _), (_, centers_m, normals, _, _, _) in zip(
            solver.heated_faces, solver.heated_geometry
        ):
            n_tri = len(tri_nodes)
            h_tris.append(tri_nodes)
            h_centers.append(centers_m * 1e3)
            h_normals.append(normals)
            if "incoming" in flux_meta:
                d = flux_meta["incoming"]
                buttons = flux_meta.get("buttons")
                q_par_fn = flux_meta["q_par_fn"]
                proj = np.maximum(0.0, -(normals @ d))
                if buttons:
                    origins = centers_m.copy()
                    sidewall = np.abs(normals[:, 2]) < 0.25
                    if np.any(sidewall) and name.startswith("button_"):
                        b = buttons[int(name[len("button_"):])]
                        origins[sidewall, :2] = (
                            np.array([b.sample_x, b.sample_y])
                            + normals[sidewall, :2] * (b.sample_diameter * 0.5 * (1.0 + 1e-7))
                        )
                    else:
                        origins += normals * 1e-7
                    vis = np.logical_and.reduce([b.visible_along(*origins.T, d) for b in buttons])
                    q_mw = (q_par_fn(centers_m[:, 0]) / 1e6) * proj * vis
                elif rt_vis is not None:
                    vis = rt_vis[rt_cursor : rt_cursor + n_tri]
                    q_mw = (q_par_fn(centers_m[:, 0]) / 1e6) * proj * vis
                else:
                    q_mw = (q_par_fn(centers_m[:, 0]) / 1e6) * proj
            else:
                q_mw = np.full(n_tri, float(flux_meta.get("q_peak_MW_m2", 0.0)), dtype=float)
            rt_cursor += n_tri
            h_q.append(q_mw)
        arrays["heated_triangles"] = np.vstack(h_tris).astype(np.int64)
        arrays["heated_centers_mm"] = np.vstack(h_centers).astype(np.float64)
        arrays["heated_normals"] = np.vstack(h_normals).astype(np.float64)
        arrays["heated_q_perp_MW_m2"] = np.concatenate(h_q).astype(np.float64)
        if "incoming" in flux_meta:
            arrays["flux_incoming_dir"] = np.asarray(flux_meta["incoming"], dtype=np.float64)
            arrays["flux_b_down"] = np.asarray(flux_meta["b_down"], dtype=np.float64)

    np.savez_compressed(result_npz, **arrays)

    summary = {
        "peak_temperature_K": float(result.peak_temperature),
        "solve_seconds": round(float(result.solve_seconds), 3),
        "iterations": int(result.iterations),
        "max_energy_residual_J": float(result.max_energy_residual),
        "part_peaks_K": {name: float(np.max(vals)) for name, vals in result.part_max.items()},
        "time_s": [float(t) for t in result.time],
        "part_max_histories": {name: [float(v) for v in vals] for name, vals in result.part_max.items()},
    }
    _emit(
        "log",
        text=(
            f"Solve complete in {summary['solve_seconds']:.2f} s: "
            f"peak T = {summary['peak_temperature_K']:.1f} K, "
            f"max energy residual = {summary['max_energy_residual_J']:.2e} J."
        ),
    )
    return {
        "name": state.study.name,
        "config": state.to_dict()["study"],
        "result_npz": str(result_npz),
        "summary": summary,
    }


COMMANDS = {
    "build_geometry": cmd_build_geometry,
    "mesh": cmd_mesh,
    "fetch_shot": cmd_fetch_shot,
    "solve": cmd_solve,
}


def _run_one(cmd: str, req_path: Path) -> int:
    try:
        state = ProjectState.load(req_path)
        payload = COMMANDS[cmd](state)
        _emit("result", payload=payload)
        return 0
    except InterruptedError as exc:
        _emit("cancelled", message=str(exc))
        return 1
    except Exception as exc:
        _emit("error", message=str(exc), traceback=traceback.format_exc())
        return 1


def _serve_loop() -> int:
    """Persistent worker loop reading JSON {cmd, req_path} lines from stdin."""
    _emit("ready")
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            _emit("error", message=f"Malformed worker request: {exc}")
            _emit("done")
            continue
        if msg.get("cmd") == "quit":
            break
        cmd = msg.get("cmd", "")
        req_path = Path(msg.get("req_path", ""))
        if cmd not in COMMANDS:
            _emit("error", message=f"Unknown worker command: {cmd!r}")
        else:
            _run_one(cmd, req_path)
        _emit("done")
    return 0


def main(argv: List[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args == ["--serve"]:
        return _serve_loop()
    if len(args) != 2 or args[0] not in COMMANDS:
        _emit("error", message=f"Usage: python -m pfc_thermal.gui.worker [--serve | <{'|'.join(COMMANDS)}> <state.json>]")
        return 2
    return _run_one(args[0], Path(args[1]))


if __name__ == "__main__":
    raise SystemExit(main())
