"""Multi-button DiMES head surface triangulation, optical shadowing, and 3D PyVista flux rendering."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
from scipy.spatial import Delaunay

from ..tools import normalize_downward_bfield, reconstruct_eich_profile


def triangulate_multi_button_surfaces(buttons: Sequence[object], resolution: int = 240):
    """Yield ``(xyz_triangles_m, button_or_None)`` for graphite top and all button tops."""
    if not isinstance(resolution, (int, np.integer)) or resolution < 40:
        raise ValueError("resolution must be an integer >= 40")
    head_r = buttons[0].head_diameter / 2
    rim_n = max(240, int(resolution))
    btn_rim_n = max(120, int(round(resolution * 0.75)))
    head_theta = np.linspace(0.0, 2.0 * np.pi, rim_n, endpoint=False)
    btn_theta = np.linspace(0.0, 2.0 * np.pi, btn_rim_n, endpoint=False)
    head_rim = head_r * np.column_stack((np.cos(head_theta), np.sin(head_theta)))
    btn_circle = np.column_stack((np.cos(btn_theta), np.sin(btn_theta)))

    grid = np.linspace(-head_r, head_r, int(resolution) + 1)
    xy = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    xy = xy[np.linalg.norm(xy, axis=1) < head_r - 1e-6]
    rings = []
    for b in buttons:
        r_b = b.sample_diameter / 2
        xy = xy[~b.sample_mask(*xy.T)]
        rings.append(r_b * btn_circle + [b.sample_x, b.sample_y])
    points = np.vstack([xy, head_rim, *rings])
    faces = Delaunay(points).simplices
    centers = points[faces].mean(axis=1)
    keep = (np.linalg.norm(centers, axis=1) < head_r) & ~np.any(
        [b.sample_mask(*centers.T) for b in buttons], axis=0
    )
    yield np.column_stack((points, np.zeros(len(points))))[faces[keep]], None

    n_rings = max(16, int(round(resolution / 12)))
    radii = np.linspace(1.0 / n_rings, 1.0, n_rings)
    for b, ring in zip(buttons, rings):
        r_b = b.sample_diameter / 2
        center = np.array([b.sample_x, b.sample_y])
        pts = np.vstack([center, *(center + (ring - center) * r for r in radii)])
        tan_t = np.tan(np.deg2rad(b.tilt_deg))
        if tan_t:
            offset = b.ramp_sign * (b.protrusion / tan_t - r_b)
            if abs(offset) < r_b:
                half = np.sqrt(r_b**2 - offset**2)
                n_junc = max(60, btn_rim_n // 2)
                pts = np.vstack((
                    pts,
                    np.column_stack((np.linspace(-half, half, n_junc), np.full(n_junc, offset))) + center,
                ))
        pts = np.unique(np.round(pts, 12), axis=0)
        z = np.clip((b.ramp_sign * (pts[:, 1] - b.sample_y) + r_b) * tan_t, 0.0, b.protrusion)
        yield np.column_stack((pts, z))[Delaunay(pts).simplices], b


def _protruding_sidewall(button, n_circ: int = 180, n_z: int = 8):
    tan_t = np.tan(np.deg2rad(button.tilt_deg))
    if not tan_t or button.protrusion <= 0:
        return np.empty((0, 4, 3)), np.empty((0, 3))
    r_b = button.sample_diameter / 2
    theta = np.linspace(0.0, 2.0 * np.pi, n_circ + 1)
    cx, cy = np.cos(theta), np.sin(theta)
    rx = button.sample_x + r_b * cx
    ry = button.sample_y + r_b * cy
    rz = np.clip((button.ramp_sign * (ry - button.sample_y) + r_b) * tan_t, 0.0, button.protrusion)

    quads, normals = [], []
    fracs = np.linspace(0.0, 1.0, n_z + 1)
    mid_theta = 0.5 * (theta[:-1] + theta[1:])
    nx_arr, ny_arr = np.cos(mid_theta), np.sin(mid_theta)
    for k in range(n_circ):
        z0_top, z1_top = rz[k], rz[k + 1]
        if max(z0_top, z1_top) <= 1e-12:
            continue
        for f0, f1 in zip(fracs[:-1], fracs[1:]):
            quads.append((
                (rx[k], ry[k], z0_top * f0),
                (rx[k + 1], ry[k + 1], z1_top * f0),
                (rx[k + 1], ry[k + 1], z1_top * f1),
                (rx[k], ry[k], z0_top * f1),
            ))
            normals.append((nx_arr[k], ny_arr[k], 0.0))
    return np.asarray(quads, dtype=float), np.asarray(normals, dtype=float)


def compute_multi_button_flux(
    snapshot: dict,
    buttons: Sequence[object],
    sample_labels: Optional[Sequence[str]] = None,
    *,
    resolution: int = 240,
    profile_mode: str = "eich",
    spreading_mm: float = 3.0,
) -> dict:
    """Compute perpendicular heat flux [MW/m²] on tops and protruding sidewalls with optical shadowing."""
    labels = tuple(sample_labels) if sample_labels is not None else tuple(f"B{i}" for i in range(len(buttons)))
    b_down, incoming = normalize_downward_bfield(snapshot["field"]["B_R_phi_Z_T"])
    q_par_fn, profile_info = reconstruct_eich_profile(snapshot, mode=profile_mode, spreading_mm=spreading_mm)

    top_surfaces, button_stats = [], []
    graphite_max = 0.0
    for idx_surface, (xyz, b) in enumerate(triangulate_multi_button_surfaces(buttons, resolution=resolution)):
        x, y, z = xyz.mean(axis=1).T
        slope = np.zeros_like(x) if b is None else b.height_and_slope(x, y)[1]
        visible = np.logical_and.reduce([button.visible_along(x, y, z, incoming) for button in buttons])
        q_par_mw = q_par_fn(x) / 1e6
        flux = q_par_mw * np.maximum(0.0, slope * incoming[1] - incoming[2]) / np.hypot(1.0, slope) * visible
        top_surfaces.append((xyz, flux, b))
        if b is None:
            graphite_max = float(flux.max()) if flux.size else 0.0
        else:
            btn_id = idx_surface - 1
            exposed_mask = visible & (flux > 0)
            button_stats.append({
                "id": btn_id,
                "sample": labels[btn_id],
                "radial_mm": round(b.sample_x * 1e3, 3),
                "toroidal_mm": round(b.sample_y * 1e3, 3),
                "tilt_deg": float(b.tilt_deg),
                "top_q_perp_min_MW_m2": float(flux[exposed_mask].min()) if np.any(exposed_mask) else 0.0,
                "top_q_perp_mean_MW_m2": float(flux.mean()) if flux.size else 0.0,
                "top_q_perp_max_MW_m2": float(flux.max()) if flux.size else 0.0,
            })

    sidewalls = []
    btn_rim_n = max(120, int(round(resolution * 0.75)))
    for i, b in enumerate(buttons):
        quads, normals = _protruding_sidewall(b, n_circ=btn_rim_n, n_z=8)
        if not len(quads):
            button_stats[i]["sidewall_q_perp_max_MW_m2"] = 0.0
            continue
        centers = quads.mean(axis=1)
        origins = centers.copy()
        origins[:, :2] = (
            np.array([b.sample_x, b.sample_y])
            + normals[:, :2] * (b.sample_diameter * 0.5 * (1.0 + 1e-9))
        )
        visible = np.logical_and.reduce([btn.visible_along(*origins.T, incoming) for btn in buttons])
        proj = np.maximum(0.0, -(normals @ incoming))
        flux = (q_par_fn(centers[:, 0]) / 1e6) * proj * visible
        sidewalls.append((quads, flux, b, i))
        button_stats[i]["sidewall_q_perp_max_MW_m2"] = float(flux.max()) if flux.size else 0.0

    max_top_flux = max(float(flux.max()) for _, flux, _ in top_surfaces)
    max_sidewall_flux = max((float(flux.max()) for _, flux, _, _ in sidewalls), default=0.0)
    summary = {
        "shot": int(snapshot["shot"]),
        "target_time_ms": float(snapshot["target_time_ms"]),
        "resolution": int(resolution),
        "profile": profile_info,
        "alpha_B_deg": float(snapshot["field"]["alpha_B_deg"]),
        "outer_strike_radius_offset_mm": float(snapshot["outer_strike_point"]["radius_offset_m"] * 1e3),
        "graphite_top_max_q_perp_MW_m2": graphite_max,
        "angled_top_max_q_perp_MW_m2": max_top_flux,
        "sidewall_max_q_perp_MW_m2": max_sidewall_flux,
        "buttons": button_stats,
    }
    return {
        "magnetic_field": b_down,
        "incoming": incoming,
        "top_surfaces": top_surfaces,
        "sidewalls": sidewalls,
        "max_top_flux": max_top_flux,
        "summary": summary,
    }


def render_multi_button_flux_3d(
    snapshot: dict,
    buttons: Sequence[object],
    sample_labels: Sequence[str],
    data: dict,
    outdir: Union[str, Path],
    *,
    html: bool = True,
    interactive: bool = False,
    log_scale: bool = False,
):
    """Render an interactive 3D PyVista heat-flux scene with arrows and OSP line."""
    import pyvista as pv
    from .pyvista import (
        add_chunked_mesh,
        add_head_directions,
        compute_flux_clim,
        configure_camera,
        export_plotter_html,
        make_plotter,
        make_scalar_bar,
    )

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    p = make_plotter(off_screen=not interactive)
    all_top_flux = np.concatenate([flux for _, flux, _ in data["top_surfaces"]])
    clim = compute_flux_clim(all_top_flux, log_scale=log_scale)

    bar_title = "Perpendicular heat flux  q_perp [MW/m²]" + (" / log scale" if log_scale else "")
    bar = make_scalar_bar(bar_title)
    if log_scale:
        bar["fmt"] = "%.2g"

    def _tris_pd(xyz_m, flux_mw):
        n = len(xyz_m)
        pts = (xyz_m * 1e3).reshape(-1, 3)
        faces = np.column_stack((np.full(n, 3, dtype=np.int64), np.arange(3 * n, dtype=np.int64).reshape(n, 3)))
        mesh = pv.PolyData(pts, faces.ravel())
        mesh.cell_data["q_perp_MW_m2"] = np.asarray(flux_mw, dtype=float)
        return mesh

    def _quads_pd(quads_m, flux_mw):
        n = len(quads_m)
        pts = (quads_m * 1e3).reshape(-1, 3)
        faces = np.column_stack((np.full(n, 4, dtype=np.int64), np.arange(4 * n, dtype=np.int64).reshape(n, 4)))
        mesh = pv.PolyData(pts, faces.ravel())
        mesh.cell_data["q_perp_MW_m2"] = np.asarray(flux_mw, dtype=float)
        return mesh

    flux_meshes = [_tris_pd(xyz, flux) for xyz, flux, _ in data["top_surfaces"]]
    for quads, flux, *_ in data["sidewalls"]:
        flux_meshes.append(_quads_pd(quads, flux))

    first = True
    for mesh in flux_meshes:
        scalar = "q_perp_MW_m2"
        if log_scale:
            scalar = "q_perp_log_MW_m2"
            q = mesh.cell_data["q_perp_MW_m2"]
            mesh.cell_data[scalar] = np.where(q > 0, q, np.nan)
        add_chunked_mesh(
            p,
            mesh,
            scalars=scalar,
            preference="cell",
            cmap="inferno",
            clim=clim,
            log_scale=log_scale,
            nan_color="#64717d",
            nan_opacity=1.0,
            lighting=False,
            show_scalar_bar=first,
            scalar_bar_args=bar,
        )
        first = False

    head_d = buttons[0].head_diameter
    head_depth = buttons[0].head_depth
    theta = np.linspace(0.0, 2.0 * np.pi, 240, endpoint=False)
    r_mm = head_d * 500.0
    x, y = r_mm * np.cos(theta), r_mm * np.sin(theta)
    ids = np.arange(240, dtype=np.int64)
    skirt_faces = np.column_stack((np.full(240, 4, dtype=np.int64), ids, (ids + 1) % 240, (ids + 1) % 240 + 240, ids + 240))
    skirt = pv.PolyData(
        np.vstack((np.column_stack((x, y, np.full(240, -head_depth * 1e3))), np.column_stack((x, y, np.zeros(240))))),
        skirt_faces.ravel(),
    )
    p.add_mesh(skirt, color="#384253", smooth_shading=True, specular=0.25)

    circle = np.linspace(0.0, 2.0 * np.pi, 181)
    label_points, label_texts = [], []
    for i, b in enumerate(buttons):
        rb_mm = b.sample_diameter * 500.0
        cx, cy = b.sample_x * 1e3, b.sample_y * 1e3
        rx, ry = cx + rb_mm * np.cos(circle), cy + rb_mm * np.sin(circle)
        rz = np.clip((b.ramp_sign * (ry - cy) + rb_mm) * np.tan(np.deg2rad(b.tilt_deg)), 0.0, b.protrusion * 1e3) + 0.03
        p.add_mesh(pv.lines_from_points(np.column_stack((rx, ry, rz))), color="#dbe5f3", line_width=1.5, lighting=False)
        top_z = b.height_and_slope(b.sample_x, b.sample_y)[0] * 1e3
        label_points.append([cx, cy, top_z + 0.6])
        label_texts.append(sample_labels[i])
    p.add_point_labels(
        label_points, label_texts, font_size=13, text_color="#ffffff",
        shape_color="#1b2638", shape_opacity=0.65, show_points=False, always_visible=True,
    )

    class _CompositeHeight:
        head_diameter = head_d
        protrusion = max(b.protrusion for b in buttons)

        @staticmethod
        def height_and_slope(px, py):
            hs = [b.height_and_slope(px, py) for b in buttons]
            return np.max([h[0] for h in hs], axis=0), np.sum([h[1] for h in hs], axis=0)

    osp_offset_m = snapshot["outer_strike_point"]["radius_offset_m"]
    osp_sign = -1.0 if osp_offset_m <= 0 else 1.0
    head_r_mm = head_d * 500.0
    add_head_directions(
        p, _CompositeHeight(), data["incoming"],
        magnetic_direction=data["magnetic_field"],
        strike_radius_offset=osp_offset_m,
        magnetic_center_mm=(osp_sign * (head_r_mm + 9.0), 0.0, 2.5),
        radial_center_mm=(0.0, -(head_r_mm + 7.5), 2.5),
    )

    tilted_ids = ", ".join(sample_labels[i] for i, b in enumerate(buttons) if b.tilt_deg)
    summary = data["summary"]
    p.add_text(
        f"DiMES {len(buttons)}-button head  /  DIII-D {summary['shot']}  /  {summary['target_time_ms']:g} ms",
        position="upper_left", font_size=21, color="white",
    )
    p.add_text(
        f"15° angled samples: {tilted_ids}  /  grazing angle {summary['alpha_B_deg']:.2f}°  /  dimensions in mm\n"
        f"{summary['profile']['description']}",
        position=(30, 170), font_size=13, color="#c3d2e9",
    )

    flow_sign = int(getattr(buttons[0], "ramp_sign", 1))
    configure_camera(
        p,
        (0.0, 0.0, -head_depth * 1e3 * 0.22),
        head_d * 1e3,
        flow_sign=flow_sign,
        scale_factor=0.72,
    )
    png_path = out / ("flux_log.png" if log_scale else "flux.png")
    p.screenshot(str(png_path))
    html_path = None
    if html:
        html_path = out / ("flux_log.html" if log_scale else "flux.html")
        export_plotter_html(p, html_path)
    if interactive:
        p.show()
    else:
        p.close()
    return png_path, html_path
