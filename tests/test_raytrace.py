"""Validation tests for Level 1 (3D CAD BVH) and Level 2 (curved 3D tokamak field-line) ray tracing."""
from __future__ import annotations

import numpy as np
import pytest

from pfc_thermal.cad import (
    AnalyticTokamakField,
    MeshOptions,
    SurfaceOccluder,
    TokamakFrame,
    build_dimes_head_cad,
    mesh_assembly,
    trace_efit_field_lines,
)
from pfc_thermal.cad.thermal import CADAssemblySolver
from pfc_thermal.dimes_head import DiMESHeadGeometry


def _box_mesh(x0, x1, y0, y1, z0, z1):
    """Return (vertices, triangles) for an axis-aligned 3D box."""
    verts = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    tris = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # bottom
            [4, 5, 6], [4, 6, 7],  # top
            [0, 1, 5], [0, 5, 4],  # -y
            [2, 3, 7], [2, 7, 6],  # +y
            [1, 2, 6], [1, 6, 5],  # +x
            [3, 0, 4], [3, 4, 7],  # -x
        ],
        dtype=np.int64,
    )
    return verts, tris


@pytest.mark.parametrize("backend", ["rtree", "vtk"])
def test_level1_exact_shadow_length_behind_obstacle(backend):
    """A 10 mm wall at y=0 casts a shadow of length h/tan(alpha) along -y for flow along -y."""
    h = 0.010  # 10 mm tall obstacle at y in [0, 0.005]
    alpha_deg = 10.0
    expected_shadow_m = h / np.tan(np.radians(alpha_deg))  # ~0.05671 m

    verts, tris = _box_mesh(-0.05, 0.05, 0.0, 0.005, 0.0, h)
    occ = SurfaceOccluder(verts, tris, backend=backend)
    assert occ.backend == backend

    # Probe points along the floor y in [-0.10, -0.002] at x=0, z=0
    ys = np.linspace(-0.10, -0.002, 50)
    centers = np.column_stack((np.zeros_like(ys), ys, np.zeros_like(ys)))
    normals = np.tile([0.0, 0.0, 1.0], (len(ys), 1))
    d = np.array([0.0, -np.cos(np.radians(alpha_deg)), -np.sin(np.radians(alpha_deg))])

    res = occ.trace_straight(centers, normals, d, offset_m=1e-5)
    # Points strictly inside shadow (|y| < expected_shadow_m - 2 mm) must be shadowed
    inside = np.abs(ys) < (expected_shadow_m - 0.002)
    outside = np.abs(ys) > (expected_shadow_m + 0.002)
    assert np.all(~res.visible[inside])
    assert np.all(res.visible[outside])
    assert np.all(np.isfinite(res.hit_distance_m[inside]))
    assert np.all(np.isinf(res.hit_distance_m[outside]))
    assert np.allclose(res.projection, np.sin(np.radians(alpha_deg)), rtol=1e-6)


def test_level1_matches_analytic_single_button_shadow(tmp_path):
    """3D BVH straight-ray tracing on a single tilted button agrees closely with analytic visible_along()."""
    btn = DiMESHeadGeometry(tilt_deg=15.0, protrusion_mm=1.19, ramp_sign=-1)
    assembly = build_dimes_head_cad([btn], tmp_path / "btn.step")
    mesh = mesh_assembly(assembly, MeshOptions(sample_size_mm=1.2, head_size_mm=4.0))
    solver = CADAssemblySolver(mesh, h_contact=750.0, T_vessel=300.0, T_fixed=300.0)

    d = np.array([0.0, -np.cos(np.radians(3.0)), -np.sin(np.radians(3.0))])
    occ = SurfaceOccluder.from_cad_mesh(mesh)
    all_c = np.vstack([c for _, c, _, _, _, _ in solver.heated_geometry])
    all_n = np.vstack([n for _, _, n, _, _, _ in solver.heated_geometry])
    rt = occ.trace_straight(all_c, all_n, d, offset_m=2e-5)

    # Compare against analytic visible_along on horizontal graphite head faces
    g_mask = np.abs(all_n[:, 2] - 1.0) < 0.05
    analytic_vis = btn.visible_along(*(all_c[g_mask] + all_n[g_mask] * 1e-6).T, d)
    agreement = float(np.mean(rt.visible[g_mask] == analytic_vis))
    assert agreement > 0.96, f"Expected >96% agreement with analytic shadow, got {agreement*100:.1f}%"
    # Confirm a real downstream shadow exists
    assert int(np.sum(~rt.visible[g_mask])) > 10


def test_level2_curved_toroidal_field_line_shadowing():
    """Curved 3D toroidal field lines follow constant R and catch obstacles missed by straight rays."""
    frame = TokamakFrame(R_anchor_m=1.50, Z_anchor_m=-1.25, phi_anchor_rad=0.0)
    # Purely toroidal + downward grazing field (BR = 0 -> field line stays on constant R = 1.50 m!)
    field = AnalyticTokamakField(R0_m=1.50, B0_T=-2.0, alpha_B_deg=2.0, br_ratio=0.0, R_sep_m=1.47)

    # Upstream along +phi (since Bphi < 0 and BZ < 0 -> power travels along -phi, upstream is +phi).
    # Place a small upstream tile at phi = +0.25 rad (~0.375 m upstream), centered at R = 1.50 m.
    phi_obs = 0.25
    arc_len = 1.50 * phi_obs
    z_obs = frame.Z_anchor_m + arc_len * np.tan(np.radians(2.0))
    # Box centered at (R*cos(phi), R*sin(phi), z_obs) in tokamak Cartesian coordinates
    cx, cy = 1.50 * np.cos(phi_obs), 1.50 * np.sin(phi_obs)
    verts, tris = _box_mesh(cx - 0.03, cx + 0.03, cy - 0.03, cy + 0.03, z_obs - 0.015, z_obs + 0.015)
    occ_tok = SurfaceOccluder(verts, tris)

    # Local target point at (0, 0, 0) -> tokamak (1.50, 0, -1.25)
    centers_local = np.array([[0.0, 0.0, 0.0], [0.08, 0.0, 0.0]])  # R=1.50 (hit) and R=1.58 (misses obstacle)
    normals_local = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])

    # 1. Curved 3D RK4 trace MUST hit the obstacle at R=1.50 and miss at R=1.58!
    rt_curved = trace_efit_field_lines(
        occ_tok,
        centers_local,
        normals_local,
        field,
        frame=frame,
        step_m=0.01,
        max_length_m=0.60,
        record_traces=2,
    )
    assert rt_curved.visible[0] is np.bool_(False)
    assert rt_curved.visible[1] is np.bool_(True)
    assert rt_curved.hit_distance_m[0] == pytest.approx(arc_len, rel=0.12)
    # Verify recorded trace at R=1.58 stayed on constant R = 1.58 m to < 1e-4 m!
    tr = rt_curved.sample_traces_m[1]
    tr = tr[np.all(np.isfinite(tr), axis=1)]
    radii = np.hypot(tr[:, 0], tr[:, 1])
    assert np.max(np.abs(radii - 1.58)) < 1e-4

    # 2. A straight ray launched from (1.50, 0, -1.25) along +Y (tangent at phi=0) MISSES the obstacle
    # because at y = 0.375 m, X = 1.50 whereas the torus curves inward to X = 1.50*cos(0.25) = 1.453 m!
    pts_tok = frame.local_to_tokamak_points(centers_local)
    d_straight = np.array([0.0, -np.cos(np.radians(2.0)), -np.sin(np.radians(2.0))])
    rt_straight = occ_tok.trace_straight(pts_tok, normals_local, d_straight, max_distance_m=0.60)
    assert rt_straight.visible[0] is np.bool_(True)


def test_cad_assembly_solver_make_raytraced_flux_callback_end_to_end(tmp_path):
    """End-to-end CADAssemblySolver solve with both Level 1 and Level 2 ray-traced callbacks."""
    btn = DiMESHeadGeometry(tilt_deg=15.0, protrusion_mm=1.19, ramp_sign=-1)
    assembly = build_dimes_head_cad([btn], tmp_path / "rt.step")
    mesh = mesh_assembly(assembly, MeshOptions(sample_size_mm=1.8, head_size_mm=6.0))
    solver = CADAssemblySolver(mesh, h_contact=750.0, T_vessel=300.0, T_fixed=300.0)

    # Level 1 straight-ray solve
    d = np.array([0.0, -np.cos(np.radians(2.0)), -np.sin(np.radians(2.0))])
    cb1, rt1 = solver.make_raytraced_flux_callback(20e6, incoming_direction=d)
    res1 = solver.solve(nodal_power=cb1, duration=0.04, dt=0.02, T_initial=300.0)
    assert rt1.visible.any() and (~rt1.visible).any()
    assert res1.peak_temperature > 300.0
    assert res1.max_energy_residual < 1e-4

    # Level 2 curved tokamak field-line solve with psi_N profile + B flux expansion
    field = AnalyticTokamakField(R0_m=1.6955, B0_T=-2.0, alpha_B_deg=2.0, br_ratio=0.015)
    cb2, rt2 = solver.make_raytraced_flux_callback(
        20e6,
        field_fn=field,
        frame=TokamakFrame(R_anchor_m=1.486, Z_anchor_m=-1.249),
        psi_scale_fn=lambda psi_n: np.exp(-np.maximum(psi_n - 1.0, 0.0) / 0.5),
        b_ref_T=2.0,
        step_m=0.01,
        max_length_m=0.15,
    )
    res2 = solver.solve(nodal_power=cb2, duration=0.04, dt=0.02, T_initial=300.0)
    assert rt2.psi_n is not None and np.all(np.isfinite(rt2.psi_n))
    assert res2.peak_temperature > 300.0
    assert res2.max_energy_residual < 1e-4
