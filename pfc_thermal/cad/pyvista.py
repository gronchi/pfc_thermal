"""PyVista 3D visualization helpers for adaptive tetrahedral CAD thermal assemblies.

All coordinates are in millimeters; temperatures are in Kelvin.
Use :func:`render_cad_snapshot` (which defaults to ``in_subprocess=True``) when
calling from a script that also imported Gmsh on Windows, avoiding OpenGL DLL
conflicts without requiring a separate render script or CLI.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np

from ..dimes_head.geometry import DiMESHeadGeometry
from ..dimes_head.pyvista import add_head_directions, configure_camera, export_plotter_html, make_plotter, make_scalar_bar


def _pv():
    try:
        import pyvista
    except ImportError as exc:
        raise ImportError('PyVista rendering requires: pip install -e ".[render]"') from exc
    return pyvista


def _resolve_sample_indices(
    samples: Optional[Sequence[Union[str, int]]],
    sample_labels: Sequence[str],
    btn_peaks: Sequence[float],
    default_count: int = 2,
) -> list[int]:
    """Resolve sample names (e.g. ``('S6', 'S5')``) or integer IDs to button indices."""
    n = len(sample_labels)
    if samples is None:
        return [int(i) for i in np.argsort(btn_peaks)[::-1][: min(default_count, n)]]
    label_to_idx = {str(lbl): i for i, lbl in enumerate(sample_labels)}
    resolved: list[int] = []
    for item in samples:
        if isinstance(item, str):
            if item not in label_to_idx:
                raise ValueError(f"Unknown sample label {item!r}; available: {list(sample_labels)}")
            idx = label_to_idx[item]
        else:
            idx = int(item)
            if not 0 <= idx < n:
                raise ValueError(f"Sample index {idx} out of range 0..{n - 1}")
        if idx not in resolved:
            resolved.append(idx)
    return resolved


def part_tet_grid(points_mm, tetrahedra, part_ids, part_idx, part_nodes, part_T):
    """Build a PyVista UnstructuredGrid of tetrahedra for one CAD part with nodal temperature_K."""
    pv = _pv()
    tets = tetrahedra[part_ids == part_idx]
    local_tets = np.searchsorted(part_nodes, tets)
    n = len(local_tets)
    cells = np.column_stack((np.full(n, 4, dtype=np.int64), local_tets))
    grid = pv.UnstructuredGrid(
        cells.ravel(),
        np.full(n, pv.CellType.TETRA, np.uint8),
        points_mm[part_nodes],
    )
    grid.point_data["temperature_K"] = part_T
    return grid


def load_cad_snapshot_grids(snapshot_path: Union[str, Path]) -> Tuple[float, np.ndarray, np.ndarray, Dict[str, object]]:
    """Load a snapshot archive written by ``AssemblyResult.save_snapshot`` into per-part PyVista grids."""
    with np.load(snapshot_path) as data:
        time_s = float(data["time_s"])
        points_mm = data["points_mm"].copy()
        tetrahedra = data["tetrahedra"].copy()
        part_ids = data["part_ids"].copy()
        part_names = [str(name) for name in data["part_names"]]
        grids = {}
        for idx, name in enumerate(part_names):
            grids[name] = part_tet_grid(
                points_mm,
                tetrahedra,
                part_ids,
                idx,
                data[f"{name}_nodes"],
                data[f"{name}_T"],
            )
    return time_s, points_mm, tetrahedra, grids


def render_cad_temperature(
    grids: Dict[str, object],
    buttons: Sequence[object],
    sample_labels: Sequence[str],
    time_s: float,
    *,
    samples: Optional[Sequence[Union[str, int]]] = None,
    button_ids: Optional[Sequence[int]] = None,
    section_axis: str = "tangential",
    incoming_direction: Optional[Sequence[float]] = None,
    magnetic_direction: Optional[Sequence[float]] = None,
    strike_radius_offset: Optional[float] = None,
    head_part_name: str = "graphite_head",
    button_prefix: str = "button_",
    shot_label: str = "",
    show_edges: bool = True,
    out_png: Optional[Union[str, Path]] = None,
    out_html: Optional[Union[str, Path]] = None,
    interactive: bool = False,
):
    """Render a multi-panel 3D PyVista view: whole head + 3D & center section of selected samples.

    Parameters
    ----------
    samples : sequence of str or int, optional
        Sample names (e.g. ``("S6", "S5")``) or integer indices to show in the
        right-hand 3D + section panels. Defaults to the 2 hottest samples.
    section_axis : {'tangential', 'radial', 'y', 'x'}
        Orientation of each sample's center section cut. ``'tangential'``
        (default, alias ``'y'``) slices the toroidal ``y-z`` plane through
        ``x = sample_x``; ``'radial'`` (alias ``'x'``) slices the radial
        ``x-z`` plane through ``y = sample_y``.
    incoming_direction, magnetic_direction, strike_radius_offset : optional
        If ``incoming_direction`` is provided, overlays the radial, magnetic
        field, heat-travel arrows, and outer strike-point line on the whole-head
        panel.
    """
    pv = _pv()
    if section_axis not in ("tangential", "radial", "y", "x"):
        raise ValueError("section_axis must be 'tangential' ('y') or 'radial' ('x')")
    is_tangential = section_axis in ("tangential", "y")

    n_buttons = len(buttons)
    btn_peaks = [float(grids[f"{button_prefix}{i}"].point_data["temperature_K"].max()) for i in range(n_buttons)]
    requested = samples if samples is not None else button_ids
    selected_ids = _resolve_sample_indices(requested, sample_labels, btn_peaks, default_count=2)
    n_rows = max(1, len(selected_ids))

    all_T = np.concatenate([g.point_data["temperature_K"] for g in grids.values()])
    clim = (float(all_T.min()), max(float(all_T.max()), float(all_T.min()) + 1.0))

    groups = [(slice(0, n_rows), 0)]
    for row in range(n_rows):
        groups.append((row, 1))
        groups.append((row, 2))
    p = pv.Plotter(
        shape=(n_rows, 3),
        groups=groups,
        off_screen=not interactive,
        window_size=(2250, 600 * n_rows),
        border=False,
    )
    for renderer in p.renderers:
        renderer.set_background("#111b2c", top="#25334a")
    p.enable_anti_aliasing("fxaa")

    try:
        # Left tall panel: whole head
        p.subplot(0, 0)
        first = True
        for grid in grids.values():
            surf = grid.extract_surface(algorithm=None)
            p.add_mesh(
                surf,
                scalars="temperature_K",
                cmap="inferno",
                clim=clim,
                lighting=False,
                show_edges=False,
                show_scalar_bar=first,
                scalar_bar_args=make_scalar_bar("Temperature [K]"),
            )
            first = False

        label_pts, label_txts = [], []
        for i, b in enumerate(buttons):
            top_z = b.height_and_slope(b.sample_x, b.sample_y)[0] * 1e3
            label_pts.append([b.sample_x * 1e3, b.sample_y * 1e3, top_z + 1.0])
            label_txts.append(sample_labels[i])
        p.add_point_labels(
            label_pts,
            label_txts,
            font_size=13,
            text_color="#ffffff",
            shape_color="#1b2638",
            shape_opacity=0.65,
            show_points=False,
            always_visible=True,
        )

        if incoming_direction is not None:
            class _CompositeHead:
                head_diameter = buttons[0].head_diameter
                protrusion = max(b.protrusion for b in buttons)

                @staticmethod
                def height_and_slope(x, y):
                    hs = [b.height_and_slope(x, y) for b in buttons]
                    return np.max([h[0] for h in hs], axis=0), np.sum([h[1] for h in hs], axis=0)

            head_r_mm = buttons[0].head_diameter * 500.0
            osp_sign = -1.0 if (strike_radius_offset or 0.0) <= 0.0 else 1.0
            add_head_directions(
                p,
                _CompositeHead(),
                incoming_direction,
                magnetic_direction=magnetic_direction,
                strike_radius_offset=strike_radius_offset,
                magnetic_center_mm=(osp_sign * (head_r_mm + 9.0), 0.0, 2.5),
                radial_center_mm=(0.0, -(head_r_mm + 7.5), 2.5),
            )

        p.add_text(f"DiMES {n_buttons}-button head (adaptive tet)", position="upper_left", font_size=18, color="white")
        prefix = f"{shot_label}  /  " if shot_label else ""
        p.add_text(
            f"{prefix}t = {time_s:g} s  /  adaptive P1 tetrahedral FEM\n"
            "Geometry in mm; shared temperature scale",
            position=(20, 145),
            font_size=11,
            color="#c3d2e9",
        )
        head_d = buttons[0].head_diameter * 1e3
        head_depth = buttons[0].head_depth * 1e3
        flow_sign = int(getattr(buttons[0], "ramp_sign", 1))
        configure_camera(
            p,
            (0.0, 0.0, -head_depth * 0.22),
            head_d,
            flow_sign=flow_sign,
            scale_factor=0.84,
        )

        # Right panels: 3D isolated + center section cut for each selected sample
        for row, btn_id in enumerate(selected_ids):
            selected = buttons[btn_id]
            sel_name = f"{button_prefix}{btn_id}"
            label = sample_labels[btn_id]
            peak_k = btn_peaks[btn_id]

            p.subplot(row, 1)
            sel_surf = grids[sel_name].extract_surface(algorithm=None)
            p.add_mesh(
                sel_surf,
                scalars="temperature_K",
                cmap="inferno",
                clim=clim,
                lighting=False,
                show_edges=show_edges,
                edge_color="#1d2736",
                edge_opacity=0.28,
                show_scalar_bar=False,
            )
            p.add_text(f"{label} — 3D ({peak_k:.0f} K)", position="upper_left", font_size=17, color="white")
            configure_camera(
                p,
                (selected.sample_x * 1e3, selected.sample_y * 1e3, -selected.sample_depth * 1e3 * 0.45),
                selected.sample_body_diameter * 1.45 * 1e3,
            )

            p.subplot(row, 2)
            if is_tangential:
                section_x = float(selected.sample_x * 1e3)
                normal = (1, 0, 0)
                origin = (section_x, 0.0, 0.0)
                cam_offset = np.array([30.0, 0.0, 0.0])
                cut_label = f"{label} — Tangential cut (x = {section_x:.2f} mm)"
            else:
                section_y = float(selected.sample_y * 1e3)
                normal = (0, 1, 0)
                origin = (0.0, section_y, 0.0)
                cam_offset = np.array([0.0, -30.0, 0.0])
                cut_label = f"{label} — Radial cut (y = {section_y:.2f} mm)"

            btn_slice = grids[sel_name].slice(normal=normal, origin=origin)
            head_slice = grids[head_part_name].slice(normal=normal, origin=origin)
            btn_outline = btn_slice.extract_feature_edges(
                boundary_edges=True, feature_edges=False, manifold_edges=False, non_manifold_edges=False
            )
            for sl in (head_slice, btn_slice):
                p.add_mesh(
                    sl,
                    scalars="temperature_K",
                    cmap="inferno",
                    clim=clim,
                    lighting=False,
                    show_edges=show_edges,
                    edge_color="#1b2432",
                    edge_opacity=0.35,
                    show_scalar_bar=False,
                )
            p.add_mesh(btn_outline, color="#dce7f7", line_width=2.2)
            p.add_text(cut_label, position="upper_left", font_size=17, color="white")
            center = np.array([selected.sample_x * 1e3, selected.sample_y * 1e3, -selected.sample_depth * 1e3 * 0.45])
            p.camera_position = [center + cam_offset, center, (0.0, 0.0, 1.0)]
            p.enable_parallel_projection()
            p.camera.parallel_scale = max(
                (selected.sample_depth + selected.protrusion) * 1e3 * 0.8,
                selected.sample_body_diameter * 1e3 * 0.9,
            )

        if out_png is not None:
            p.screenshot(str(out_png))
        if out_html is not None:
            export_plotter_html(p, out_html)
        if interactive:
            p.show()
        return out_html or out_png
    finally:
        p.close()


def render_cad_section_views(
    grids: Dict[str, object],
    *,
    x_cuts: Sequence[float] = (),
    y_cuts: Sequence[float] = (),
    scalar_name: str = "temperature_K",
    bar_title: str = "Temperature [K]",
    title: str = "3D CAD temperature and section cuts",
    show_edges: bool = True,
    out_png: Optional[Union[str, Path]] = None,
    out_html: Optional[Union[str, Path]] = None,
    interactive: bool = False,
):
    """Render a 3D overview plus arbitrary radial (``y=const``) and/or tangential (``x=const``) cuts.

    Parameters
    ----------
    x_cuts : sequence of float
        Positions in mm for constant-``x`` planes (``y-z`` tangential sections).
    y_cuts : sequence of float
        Positions in mm for constant-``y`` planes (``x-z`` radial sections).
    """
    pv = _pv()
    cuts = [("x", float(v)) for v in x_cuts] + [("y", float(v)) for v in y_cuts]
    n_panels = 1 + len(cuts)
    all_vals = np.concatenate([g.point_data[scalar_name] for g in grids.values()])
    clim = (float(all_vals.min()), max(float(all_vals.max()), float(all_vals.min()) + 1.0))

    p = make_plotter(shape=(1, n_panels), off_screen=not interactive, window_size=(750 * n_panels, 750))
    try:
        # Panel 0: full 3D view
        p.subplot(0, 0)
        first = True
        bounds = []
        for grid in grids.values():
            surf = grid.extract_surface(algorithm=None)
            bounds.append(surf.bounds)
            p.add_mesh(
                surf,
                scalars=scalar_name,
                cmap="inferno",
                clim=clim,
                lighting=False,
                show_edges=False,
                show_scalar_bar=first,
                scalar_bar_args=make_scalar_bar(bar_title),
            )
            first = False
        b_arr = np.asarray(bounds)
        center_3d = (
            0.5 * (b_arr[:, 0].min() + b_arr[:, 1].max()),
            0.5 * (b_arr[:, 2].min() + b_arr[:, 3].max()),
            0.5 * (b_arr[:, 4].min() + b_arr[:, 5].max()),
        )
        span = max(b_arr[:, 1].max() - b_arr[:, 0].min(), b_arr[:, 3].max() - b_arr[:, 2].min(), 10.0)
        p.add_text(title, position="upper_left", font_size=16, color="white")
        configure_camera(p, center_3d, span * 1.2)

        for idx, (axis, coord) in enumerate(cuts, start=1):
            p.subplot(0, idx)
            if axis == "x":
                normal, origin, cam_dir = (1, 0, 0), (coord, 0.0, 0.0), np.array([1.0, 0.0, 0.0])
                panel_title = f"Tangential cut (x = {coord:.2f} mm)"
            else:
                normal, origin, cam_dir = (0, 1, 0), (0.0, coord, 0.0), np.array([0.0, -1.0, 0.0])
                panel_title = f"Radial cut (y = {coord:.2f} mm)"
            for grid in grids.values():
                sl = grid.slice(normal=normal, origin=origin)
                if sl.n_cells == 0:
                    continue
                p.add_mesh(
                    sl,
                    scalars=scalar_name,
                    cmap="inferno",
                    clim=clim,
                    lighting=False,
                    show_edges=show_edges,
                    edge_color="#1b2432",
                    edge_opacity=0.35,
                    show_scalar_bar=False,
                )
            p.add_text(panel_title, position="upper_left", font_size=16, color="white")
            cut_center = np.array(
                [coord if axis == "x" else center_3d[0], coord if axis == "y" else center_3d[1], center_3d[2]]
            )
            p.camera_position = [cut_center + cam_dir * span * 1.6, cut_center, (0.0, 0.0, 1.0)]
            p.enable_parallel_projection()
            p.camera.parallel_scale = span * 0.55

        if out_png is not None:
            p.screenshot(str(out_png))
        if out_html is not None:
            export_plotter_html(p, out_html)
        if interactive:
            p.show()
        return out_html or out_png
    finally:
        p.close()


def render_cad_mesh_section(
    grids: Dict[str, object],
    buttons: Sequence[object],
    sample_labels: Sequence[str],
    n_tets: int,
    n_nodes: int,
    *,
    sample: Optional[Union[str, int]] = None,
    button_id: Optional[int] = None,
    section_axis: str = "tangential",
    graphite_parts: Sequence[str] = ("graphite_head", "button_0"),
    head_part_name: str = "graphite_head",
    button_prefix: str = "button_",
    cut_title: str = "01 / Radial cutaway (y <= 0)",
    legend_note: str = "Light: tungsten samples  /  Gray: graphite head & calorimeter",
    out_png: Optional[Union[str, Path]] = None,
    out_html: Optional[Union[str, Path]] = None,
    interactive: bool = False,
):
    """Render a 2-panel adaptive tetrahedral mesh section view (3D crinkle cutaway + planar slice)."""
    n_buttons = len(buttons)
    btn_peaks = [float(grids[f"{button_prefix}{i}"].point_data["temperature_K"].max()) for i in range(n_buttons)]
    requested = [sample] if sample is not None else ([button_id] if button_id is not None else None)
    selected_id = _resolve_sample_indices(requested, sample_labels, btn_peaks, default_count=1)[0]
    selected = buttons[selected_id]
    sel_name = f"{button_prefix}{selected_id}"
    label = sample_labels[selected_id]
    graphite_set = set(graphite_parts)
    is_tangential = section_axis in ("tangential", "y")

    p = make_plotter(shape=(1, 2), off_screen=not interactive, window_size=(1800, 900))
    try:
        # Panel 01: 3D crinkle cutaway (y <= 0) preserving full tetrahedra
        p.subplot(0, 0)
        for name, grid in grids.items():
            clipped = grid.clip(normal=(0, 1, 0), origin=(0.0, 0.0, 0.0), invert=True, crinkle=True)
            if clipped.n_cells == 0:
                continue
            if name == head_part_name:
                color = "#5a6875"
            elif name in graphite_set:
                color = "#748494"
            else:
                color = "#d6e2ec"
            p.add_mesh(
                clipped,
                color=color,
                show_edges=True,
                edge_color="#16202b",
                line_width=0.8,
                smooth_shading=False,
                specular=0.1,
            )
        p.add_text(cut_title, position="upper_left", font_size=18, color="white")
        p.add_text(
            f"Adaptive Gmsh tetrahedra: {n_tets:,} tets, {n_nodes:,} nodes\n{legend_note}",
            position=(20, 40),
            font_size=12,
            color="#c3d2e9",
        )
        p.camera_position = [(18.0, 62.0, 28.0), (0.0, -5.0, -4.0), (0.0, 0.0, 1.0)]
        p.enable_parallel_projection()
        p.camera.parallel_scale = 26.0

        # Panel 02: Planar slice through selected sample center
        p.subplot(0, 1)
        if is_tangential:
            coord = float(selected.sample_x * 1e3)
            normal, origin, cam_offset = (1, 0, 0), (coord, 0.0, 0.0), np.array([30.0, 0.0, 0.0])
            panel_title = f"02 / Tangential mesh section ({label} at x={coord:.2f} mm)"
        else:
            coord = float(selected.sample_y * 1e3)
            normal, origin, cam_offset = (0, 1, 0), (0.0, coord, 0.0), np.array([0.0, -30.0, 0.0])
            panel_title = f"02 / Radial mesh section ({label} at y={coord:.2f} mm)"

        head_sl = grids[head_part_name].slice(normal=normal, origin=origin)
        btn_sl = grids[sel_name].slice(normal=normal, origin=origin)
        btn_outline = btn_sl.extract_feature_edges(
            boundary_edges=True, feature_edges=False, manifold_edges=False, non_manifold_edges=False
        )
        p.add_mesh(head_sl, color="#5a6875", show_edges=True, edge_color="#101820", line_width=1.1, lighting=False)
        p.add_mesh(btn_sl, color="#d6e2ec", show_edges=True, edge_color="#101820", line_width=1.1, lighting=False)
        p.add_mesh(btn_outline, color="#ffd48b", line_width=2.5, lighting=False)
        p.add_text(panel_title, position="upper_left", font_size=18, color="white")
        p.add_text(
            "Exact 15° ramp, flattop, retaining lip & open rear cavity\n"
            "Conformal non-rectangular elements (fine in W -> graded in C)",
            position=(20, 40),
            font_size=12,
            color="#c3d2e9",
        )
        center = np.array([selected.sample_x * 1e3, selected.sample_y * 1e3, -selected.sample_depth * 1e3 * 0.48])
        p.camera_position = [center + cam_offset, center, (0.0, 0.0, 1.0)]
        p.enable_parallel_projection()
        p.camera.parallel_scale = 7.5

        if out_png is not None:
            p.screenshot(str(out_png))
        if out_html is not None:
            export_plotter_html(p, out_html)
        if interactive:
            p.show()
        return out_html or out_png
    finally:
        p.close()


def _serialize_button(b) -> dict:
    return {
        "head_diameter_mm": float(b.head_diameter_mm),
        "head_depth_mm": float(b.head_depth_mm),
        "sample_diameter_mm": float(b.sample_diameter_mm),
        "sample_depth_mm": float(b.sample_depth_mm),
        "tilt_deg": float(b.tilt_deg),
        "protrusion_mm": float(b.protrusion_mm),
        "sample_x_mm": float(b.sample_x_mm),
        "sample_y_mm": float(b.sample_y_mm),
        "sample_body_diameter_mm": float(b.sample_body_diameter_mm),
        "lip_depth_mm": float(b.lip_depth_mm),
        "ramp_sign": int(b.ramp_sign),
    }


def render_cad_snapshot(
    snapshot_path: Union[str, Path],
    *,
    buttons: Optional[Sequence[object]] = None,
    sample_labels: Optional[Sequence[str]] = None,
    samples: Optional[Sequence[Union[str, int]]] = None,
    section_axis: str = "tangential",
    x_cuts: Sequence[float] = (),
    y_cuts: Sequence[float] = (),
    incoming_direction: Optional[Sequence[float]] = None,
    magnetic_direction: Optional[Sequence[float]] = None,
    strike_radius_offset: Optional[float] = None,
    shot_label: str = "",
    graphite_parts: Sequence[str] = ("graphite_head", "button_0"),
    out_temp_png: Optional[Union[str, Path]] = None,
    out_temp_html: Optional[Union[str, Path]] = None,
    out_mesh_png: Optional[Union[str, Path]] = None,
    out_mesh_html: Optional[Union[str, Path]] = None,
    out_sections_png: Optional[Union[str, Path]] = None,
    out_sections_html: Optional[Union[str, Path]] = None,
    interactive: bool = False,
    in_subprocess: bool = True,
):
    """Render PyVista 3D views from a saved CAD snapshot, safely isolated in a subprocess by default.

    Set ``in_subprocess=True`` (default) when calling after Gmsh meshing on
    Windows so VTK/OpenGL runs in a clean Python process.
    """
    payload = {
        "snapshot_path": str(Path(snapshot_path).resolve()),
        "buttons": [_serialize_button(b) for b in buttons] if buttons is not None else None,
        "sample_labels": list(sample_labels) if sample_labels is not None else None,
        "samples": list(samples) if samples is not None else None,
        "section_axis": section_axis,
        "x_cuts": [float(v) for v in x_cuts],
        "y_cuts": [float(v) for v in y_cuts],
        "incoming_direction": [float(v) for v in incoming_direction] if incoming_direction is not None else None,
        "magnetic_direction": [float(v) for v in magnetic_direction] if magnetic_direction is not None else None,
        "strike_radius_offset": float(strike_radius_offset) if strike_radius_offset is not None else None,
        "shot_label": shot_label,
        "graphite_parts": list(graphite_parts),
        "out_temp_png": str(Path(out_temp_png).resolve()) if out_temp_png else None,
        "out_temp_html": str(Path(out_temp_html).resolve()) if out_temp_html else None,
        "out_mesh_png": str(Path(out_mesh_png).resolve()) if out_mesh_png else None,
        "out_mesh_html": str(Path(out_mesh_html).resolve()) if out_mesh_html else None,
        "out_sections_png": str(Path(out_sections_png).resolve()) if out_sections_png else None,
        "out_sections_html": str(Path(out_sections_html).resolve()) if out_sections_html else None,
        "interactive": bool(interactive),
    }
    if in_subprocess:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf8") as fh:
            json.dump(payload, fh)
            cfg_path = fh.name
        try:
            subprocess.run([sys.executable, "-m", "pfc_thermal.cad.pyvista", cfg_path], check=True)
        finally:
            Path(cfg_path).unlink(missing_ok=True)
        return
    _run_render_payload(payload)


def _run_render_payload(payload: dict) -> None:
    time_s, points_mm, tetrahedra, grids = load_cad_snapshot_grids(payload["snapshot_path"])
    buttons = [DiMESHeadGeometry(**kw) for kw in payload["buttons"]] if payload["buttons"] else None
    labels = payload["sample_labels"]

    if (payload["out_temp_png"] or payload["out_temp_html"]) and buttons is not None and labels is not None:
        render_cad_temperature(
            grids,
            buttons,
            labels,
            time_s,
            samples=payload["samples"],
            section_axis=payload["section_axis"],
            incoming_direction=payload["incoming_direction"],
            magnetic_direction=payload["magnetic_direction"],
            strike_radius_offset=payload["strike_radius_offset"],
            shot_label=payload["shot_label"],
            out_png=payload["out_temp_png"],
            out_html=payload["out_temp_html"],
            interactive=payload["interactive"],
        )

    if (payload["out_mesh_png"] or payload["out_mesh_html"]) and buttons is not None and labels is not None:
        first_sample = payload["samples"][0] if payload["samples"] else None
        render_cad_mesh_section(
            grids,
            buttons,
            labels,
            len(tetrahedra),
            len(points_mm),
            sample=first_sample,
            section_axis=payload["section_axis"],
            graphite_parts=payload["graphite_parts"],
            out_png=payload["out_mesh_png"],
            out_html=payload["out_mesh_html"],
            interactive=False,
        )

    if payload["out_sections_png"] or payload["out_sections_html"]:
        render_cad_section_views(
            grids,
            x_cuts=payload["x_cuts"],
            y_cuts=payload["y_cuts"],
            title=payload["shot_label"] or f"3D CAD temperature (t = {time_s:g} s)",
            out_png=payload["out_sections_png"],
            out_html=payload["out_sections_html"],
            interactive=payload["interactive"] and not (payload["out_temp_png"] or payload["out_temp_html"]),
        )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m pfc_thermal.cad.pyvista <payload.json>")
    _run_render_payload(json.loads(Path(sys.argv[1]).read_text(encoding="utf8")))
