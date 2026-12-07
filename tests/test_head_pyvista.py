"""Verify render data are perpendicular flux and material-specific temperatures."""
import numpy as np
import pytest
import os
if os.environ.get("DIMES_OPENGL_DLL"):
    from pfc_thermal.dimes_head.pyvista import load_windows_opengl
    load_windows_opengl(os.environ["DIMES_OPENGL_DLL"])
pv = pytest.importorskip("pyvista")
from pfc_thermal import (
    DiMESHeadGeometry, DiMESHeadSolver, head_heat_flux_meshes,
    head_temperature_grid, render_head_heat_flux, render_head_temperature,
)


def test_flux_scalars_and_rims():
    g = DiMESHeadGeometry()
    meshes = head_heat_flux_meshes(g, 40e6, 1.5, resolution=32)
    q = meshes["sample_top"]["q_perp_MW_m2"]
    assert q.max() == pytest.approx(40*np.sin(np.radians(16.5)))
    qg = meshes["graphite_top"]["q_perp_MW_m2"]
    assert qg.max() == pytest.approx(40*np.sin(np.radians(1.5)))
    assert qg.min() == 0
    assert meshes["sample_top"].bounds[5] == pytest.approx(1.19)
    # Sidewalls intentionally carry no heat-flux colors.
    assert "q_perp_MW_m2" not in meshes["sample_wall"].cell_data
    assert meshes["sample_wall"].bounds[0] == pytest.approx(-4.)
    assert meshes["sample_wall"].bounds[1] == pytest.approx(4.)
    assert meshes["sample_wall"].bounds[4] == pytest.approx(-6.)
    assert meshes["sample_shoulder"].bounds[4] == pytest.approx(-1.5)
    assert meshes["sample_shoulder"].bounds[5] == pytest.approx(-1.5)


def test_signed_field_arrow_and_projected_strike_radius(monkeypatch):
    from pfc_thermal.dimes_head.pyvista import add_head_directions

    class RecordingPlotter:
        def __init__(self):
            self.meshes, self.labels, self.text = [], [], []

        def add_mesh(self, mesh, **kwargs):
            self.meshes.append(mesh)

        def add_point_labels(self, points, labels, **kwargs):
            self.labels.extend(labels)

        def add_text(self, text, **kwargs):
            self.text.append(text)

    p = RecordingPlotter()
    g = DiMESHeadGeometry()
    add_head_directions(p, g, [0., 1., -.03], [0., -2., .06], -.016)
    assert "Radial" in p.labels
    assert "Magnetic field" in p.labels
    assert "OSP radius (projected)" in p.labels
    # Whole arrow glyphs, including their tips, stay outside the graphite disc.
    for arrow in p.meshes[:2]:
        assert np.linalg.norm(arrow.points[:, :2], axis=1).min() > g.head_diameter*500
    dashes = p.meshes[2:]
    assert len(dashes) > 3
    for line in dashes:
        np.testing.assert_allclose(line.points[:, 0], -16.)
        assert abs(line.points[:, 1]).max() <= np.sqrt(25**2-16**2)+1e-6
    outside = RecordingPlotter()
    add_head_directions(outside, g, [0., 1., -.03], strike_radius_offset=.04)
    assert len(outside.meshes) == 2  # arrows only, no clamped strike line
    assert "outside head" in outside.text[0]
    starts, directions = [], []
    original_arrow = pv.Arrow

    def record_arrow(**kwargs):
        starts.append(np.asarray(kwargs["start"]))
        directions.append(np.asarray(kwargs["direction"]))
        return original_arrow(**kwargs)

    monkeypatch.setattr(pv, "Arrow", record_arrow)
    common = RecordingPlotter()
    origin = [37., -5., 12.]
    add_head_directions(common, g, [1., 0., -.03], [-2., 0., .06],
                         radial_direction=[0., 1., 0.], common_origin=origin)
    np.testing.assert_allclose(starts, [origin, origin])
    np.testing.assert_allclose(directions[0], [0, 1, 0])
    assert directions[1][0] < 0  # toroidal field points left in photo axes


def result():
    s = DiMESHeadSolver(DiMESHeadGeometry(head_diameter_mm=14.0, head_depth_mm=8.0),
                        spacing_mm=2.0, dz_mm=1.0, sample_spacing_mm=0.5, surface_dz_mm=0.25)
    r = s.solve(t_total=.02, q_parallel=1e6)
    return r


def test_temperature_grid():
    r = result()
    s = r.solver
    grid = head_temperature_grid(r)
    np.testing.assert_array_equal(grid["temperature_K"], r.temperatures[-1])
    np.testing.assert_array_equal(grid["material_id"], s.is_sample.astype(np.uint8))
    assert grid.n_cells == len(s.volumes)
    volumes = grid.compute_cell_sizes(length=False, area=False, volume=True)["Volume"]
    np.testing.assert_allclose(volumes, s.volumes*1e9, rtol=1e-10)


@pytest.mark.skipif(os.environ.get("DIMES_TEST_RENDER") != "1",
                    reason="Opt-in OpenGL integration test: set DIMES_TEST_RENDER=1")
def test_offscreen_render(tmp_path):
    r = result()
    s = r.solver
    p = render_head_heat_flux(s.geometry, 1e6, resolution=32, off_screen=True,
                              screenshot=tmp_path/"flux.png")
    p.close()
    p = render_head_temperature(r, resolution=32, off_screen=True,
                                screenshot=tmp_path/"temperature.png")
    p.close()
    assert (tmp_path/"flux.png").stat().st_size > 1000
    assert (tmp_path/"temperature.png").stat().st_size > 1000
