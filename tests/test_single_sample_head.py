"""Optical analytic limits and conservative coupled-solid checks."""
import numpy as np
import pytest
from pfc_thermal import DiMESHeadGeometry, DiMESHeadSolver, RearSupport


def small_solver(**kwargs):
    geometry = DiMESHeadGeometry(head_diameter_mm=14.0, head_depth_mm=8.0)
    return DiMESHeadSolver(geometry, spacing_mm=1.0, dz_mm=1.0, **kwargs)


def test_analytic_incidence_and_shadow_length():
    g = DiMESHeadGeometry()
    a, q = 1.5, 40e6
    # Sample center is on the ramp, with no upstream obstruction.
    assert g.heat_flux(0., 0., q, a) == pytest.approx(q*np.sin(np.radians(a+15)))
    # At x=0 the cap extends to y=3 mm; the downstream shadow terminates
    # where an upstream ray first clears its height.
    end = .003+g.protrusion/np.tan(np.radians(a))
    assert g.heat_flux(0., end-1e-5, q, a) == 0
    assert g.heat_flux(0., end+1e-5, q, a) == pytest.approx(q*np.sin(np.radians(a)))
    assert g.heat_flux(.004, .01, q, a) > 0
    assert g.heat_flux(0., .01, q, a, background_flux=123.) == 123.


def test_flat_button_and_input_validation():
    g = DiMESHeadGeometry(protrusion_mm=0.0)
    assert g.heat_flux(0., .01, 1e6, 2.) == pytest.approx(1e6*np.sin(np.radians(2)))
    with pytest.raises(ValueError):
        g.heat_flux(0., 0., 1e6, 0.)
    with pytest.raises(ValueError):
        DiMESHeadGeometry(sample_depth_mm=20.0)
    with pytest.raises(ValueError):
        RearSupport("invalid", -1.)


def test_vector_optics_matches_original_and_moves_shadow_radially():
    g = DiMESHeadGeometry()
    x, y = np.meshgrid(np.linspace(-.025, .025, 93), np.linspace(-.025, .06, 131))
    a = np.radians(1.5)
    d = [0., np.cos(a), -np.sin(a)]
    np.testing.assert_allclose(g.heat_flux(x, y, 40e6),
                               g.heat_flux(x, y, 40e6, field_direction=d), atol=1e-8)
    # A 45-degree radial component moves the downstream shadow off the y axis.
    d = np.array([1., 1., -.04])
    assert g.heat_flux(.01, .01, 40e6, field_direction=d) == 0
    assert g.heat_flux(0., .014, 40e6, field_direction=d) > 0
    incoming = d/np.linalg.norm(d)
    normal = np.array([0., -np.sin(np.radians(15)), np.cos(np.radians(15))])
    assert g.heat_flux(0., 0., 40e6, field_direction=d) == pytest.approx(-40e6*np.dot(incoming, normal))
    # Vertical illumination has no downstream shadow.
    assert g.heat_flux(0., .01, 40e6, field_direction=[0, 0, -1]) == pytest.approx(40e6)
    for invalid in ([0, 1, 1], [0, 0, 0], [np.nan, 0, -1], [0, -1]):
        with pytest.raises(ValueError):
            g.heat_flux(0, 0, 1e6, field_direction=invalid)


def test_equilibrium_and_bottom_geometry():
    s = small_solver()
    r = s.solve(t_total=.02, q_parallel=0.)
    np.testing.assert_allclose(r.temperatures, 300., atol=1e-10)
    assert np.allclose(s.lo[s.bottom_sample], -.006)
    # The shoulder contacts the lip; the rear has no graphite connection.
    cross = s.is_sample[s.e1] != s.is_sample[s.e2]
    assert np.any(cross)
    vertical = cross & (s.coords[s.e1, 2] != s.coords[s.e2, 2])
    assert np.any(vertical)
    np.testing.assert_allclose(s.hi[s.e1[vertical]], -.0015)
    assert np.all(s.is_sample[s.bottom_sample])


def test_stepped_body_depth_materials_and_volume():
    g = DiMESHeadGeometry()
    assert g.sample_body_depth == pytest.approx(.0045)
    assert g.lip_contact_area == pytest.approx(np.pi*(.004**2-.003**2))
    assert not g.sample_solid_mask(.0035, 0, -.001)
    assert g.sample_solid_mask(.0035, 0, -.002)
    assert g.sample_solid_mask(.0035, 0, -.0059)
    assert not g.sample_solid_mask(.0035, 0, -.0061)
    assert g.sample_solid_mask(0, 0, -.001)
    s = small_solver()
    g = s.geometry
    expected = s.dx**2*(s.body_mask.sum()*g.sample_body_depth
                       +s.button_mask.sum()*g.lip_depth
                       +s.top_height[s.button_mask].sum())
    assert s.volumes[s.is_sample].sum() == pytest.approx(expected)
    lip = (s.is_sample[s.e1] != s.is_sample[s.e2]) & (s.coords[s.e1, 2] != s.coords[s.e2, 2])
    assert s.edges[lip, 2].sum() == pytest.approx(s.dx**2*(s.body_mask.sum()-s.button_mask.sum()))
    assert len(s.bottom_sample) == s.body_mask.sum()
    with pytest.raises(ValueError):
        DiMESHeadGeometry(lip_depth_mm=6.0)
    with pytest.raises(ValueError):
        DiMESHeadGeometry(sample_body_diameter_mm=5.0)


def test_lip_contact_is_independent_and_optics_unchanged():
    s = small_solver(h_side=0., h_lip=1000.)
    cross = s.is_sample[s.e1] != s.is_sample[s.e2]
    vertical = s.coords[s.e1, 2] != s.coords[s.e2, 2]
    assert np.all(s.edges[cross & vertical, 5] == .001)
    assert np.all(np.isinf(s.edges[cross & ~vertical, 5]))
    x, y = np.meshgrid(np.linspace(-.01, .01, 21), np.linspace(-.01, .01, 21))
    cylinder = DiMESHeadGeometry(sample_body_diameter_mm=6.0)
    stepped = DiMESHeadGeometry()
    np.testing.assert_array_equal(cylinder.heat_flux(x, y, 40e6), stepped.heat_flux(x, y, 40e6))


def test_coupled_energy_balance_and_support_cooling():
    insulated = small_solver()
    supported = small_solver(supports=[RearSupport("Ta", .2), RearSupport("ceramic", .1)])
    r = insulated.solve(t_total=.06, dt=.02, q_parallel=20e6)
    cooled = supported.solve(t_total=.06, dt=.02, q_parallel=20e6)
    assert r.sample_peak[-1] > 300.
    assert cooled.energy_lost[-1] > r.energy_lost[-1]
    assert cooled.energy_internal_change[-1] < r.energy_internal_change[-1]
    assert abs(r.energy_balance_error[-1]) < 1e-6*max(r.energy_in[-1], 1.)
    # Graphite is solved, rather than painted with a fixed reservoir value.
    assert r.temperatures[-1, ~insulated.is_sample].max() > 300.


def test_plots(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pfc_thermal import plot_head_heat_flux, plot_head_temperature
    s = small_solver(sample_spacing_mm=0.5, surface_dz_mm=0.25)
    r = s.solve(t_total=.02, q_parallel=1e6)
    plot_head_heat_flux(s.geometry, 1e6, resolution=41, save_path=tmp_path/"flux.png")
    plot_head_temperature(r, save_path=tmp_path/"temperature.png")
    assert (tmp_path/"flux.png").stat().st_size > 1000
    assert (tmp_path/"temperature.png").stat().st_size > 1000
    plt.close("all")


def test_local_refinement_preserves_volume_and_energy():
    g = DiMESHeadGeometry(head_diameter_mm=14.0, head_depth_mm=8.0,
                          sample_x_mm=1.0, sample_y_mm=-0.5)
    s = DiMESHeadSolver(g, spacing_mm=2.0, sample_spacing_mm=0.4,
                        dz_mm=1.0, surface_dz_mm=0.2,
                        supports=[RearSupport("test", .01)])
    assert s.x_widths.min() < s.x_widths.max()
    assert s.y_widths.min() < s.y_widths.max()
    assert s.x_widths.min() <= .0004*(1+1e-10)
    expected = (s.cell_area[s.body_mask].sum()*g.sample_body_depth
                +s.cell_area[s.button_mask].sum()*g.lip_depth
                +np.sum(s.cell_area*s.top_height))
    assert s.volumes[s.is_sample].sum() == pytest.approx(expected)
    assert s.rear_area_weights.sum() == pytest.approx(1.)
    horizontal = s.coords[s.e1, 2] == s.coords[s.e2, 2]
    i, j = s.coords[s.e1, :2].T
    ii, jj = s.coords[s.e2, :2].T
    x_edges = horizontal & (i != ii)
    y_edges = horizontal & (j != jj)
    np.testing.assert_allclose(s.edges[x_edges, 3], s.x_widths[i[x_edges]]/2)
    np.testing.assert_allclose(s.edges[x_edges, 4], s.x_widths[ii[x_edges]]/2)
    np.testing.assert_allclose(s.edges[y_edges, 3], s.y_widths[j[y_edges]]/2)
    np.testing.assert_allclose(s.edges[y_edges, 4], s.y_widths[jj[y_edges]]/2)
    r = s.solve(t_total=.02, dt=.01, q_parallel=1e6)
    assert abs(r.energy_balance_error[-1]) < 1e-7
    assert r.sample_peak[-1] > 300.


def test_analytic_sample_volume_limits():
    g = DiMESHeadGeometry(protrusion_mm=0.0)
    base = np.pi*(.003**2*.0015+.004**2*.0045)
    assert g.sample_volume == pytest.approx(base)
    # An uncapped plane over a symmetric disk has mean height r*tan(beta).
    g = DiMESHeadGeometry(protrusion_mm=3.0, tilt_deg=5.)
    assert g.sample_volume == pytest.approx(base+np.pi*.003**3*np.tan(np.radians(5)))


def test_sparse_snapshots_preserve_full_peak_history_and_final_state():
    s = small_solver()
    full = s.solve(t_total=.06, dt=.01, preconditioner="jacobi")
    sparse = s.solve(t_total=.06, dt=.01, snapshot_interval=.025, preconditioner="jacobi")
    np.testing.assert_allclose(sparse.snapshot_times, [0., .03, .05, .06])
    np.testing.assert_allclose(sparse.temperatures, full.temperatures[[0,3,5,6]])
    np.testing.assert_allclose(sparse.sample_peak, full.sample_peak)
    np.testing.assert_allclose(sparse.energy_balance_error, full.energy_balance_error)
    assert sparse.sample_peak.shape == sparse.time.shape


def test_multigrid_matches_jacobi():
    pytest.importorskip("pyamg")
    s = small_solver()
    a = s.solve(t_total=.04, dt=.01, preconditioner="jacobi")
    b = s.solve(t_total=.04, dt=.01, preconditioner="amg")
    np.testing.assert_allclose(a.temperatures, b.temperatures, atol=1e-6, rtol=0.)
    assert abs(b.energy_balance_error).max() < 1e-7


def test_cached_laplacian_is_symmetric_and_conservative():
    from pfc_thermal.dimes_head.linear import GraphLaplacian
    first, second = np.array([0, 1, 0]), np.array([1, 2, 2])
    graph = GraphLaplacian(3, first, second)
    expected = np.array([[5., -2., -3.], [-2., 6., -4.], [-3., -4., 7.]])
    np.testing.assert_allclose(graph.update(np.array([2.,4.,3.])).toarray(), expected)
    np.testing.assert_allclose(graph.matrix@np.ones(3), 0.)
    np.testing.assert_allclose(graph.update(np.array([2.,4.,3.]), np.ones(3)).toarray(), expected+np.eye(3))


def test_exposed_cylindrical_wall_does_not_shadow_itself():
    g = DiMESHeadGeometry()
    theta = -np.pi/4
    x,y = .003*np.cos(theta), .003*np.sin(theta)
    height = (y+.003)*np.tan(np.radians(g.tilt_deg))/2
    # A chord centroid displaced slightly inside the cylinder used to be
    # falsely shadowed by the same sample's upper face.
    chord = np.array([[x*.99,y*.99,height]])
    assert not g.visible(chord[:,0],chord[:,1],chord[:,2],1.5)[0]
    assert g.incident_visibility(chord,1.5,np.array([True]))[0]
