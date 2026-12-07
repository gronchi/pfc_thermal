"""WEST layout fit and exact surface partition checks, independent of rendering."""
from dataclasses import replace
import numpy as np
import pytest
from pfc_thermal.dimes_head.west import WestSampleGeometry, surface_meshes


def reference_snapshot():
    """Small synthetic fixture for the load projection math; no shot file needed."""
    return dict(shot=207739, target_time_ms=3500.,
        load=dict(extrapolated=False, q_parallel_W_m2=59.22328318361029e6,
                  source_probes="S-6+S-7"),
        field=dict(B_R_phi_Z_T=[.011457493842831274, .9997431756169882, .019552714443303414],
                   alpha_B_deg=1.1203594105408259),
        outer_strike_point=dict(radius_offset_m=-.016019521713256824))


def test_supplied_sizes_fit_and_have_correct_power_area():
    g = WestSampleGeometry()
    report = g.summary()
    assert report["sample_top_area_mm2"] == pytest.approx(139.24)
    assert report["sample_volume_mm3"] == pytest.approx(696.2)
    assert g.center_diameter_mm == pytest.approx(31.1)
    assert g.head_tilt_deg == -5.
    assert g.outer_edge_radius_mm == 0.
    assert report["round_button"]["material"] == "pure tungsten"
    assert report["round_button"]["depth_mm"] == 5.5
    assert g.feature_diameter_mm == pytest.approx(6.)
    assert g.button_body_diameter_mm == 8.
    assert g.button_neck_depth_mm == 1.5
    assert g.button_body_depth_mm == 4.
    assert (g.feature_x_mm, g.feature_y_mm) == (10.2, .3)
    assert (g.sample_width_mm, g.sample_length_mm, g.sample_depth_mm) == (11.8, 11.8, 5.)
    assert report["annulus_radial_width_mm"] == pytest.approx(8.325)
    assert g.corner_clearance_mm == pytest.approx(1.95)
    assert replace(g, center_diameter_mm=33.).corner_clearance_mm > g.corner_clearance_mm


@pytest.mark.parametrize("change", [dict(sample_x_mm=-12), dict(center_diameter_mm=50),
                                   dict(sample_depth_mm=12), dict(feature_x_mm=-4.8),
                                   dict(sample_width_mm=float("nan"))])
def test_invalid_layouts_are_rejected(change):
    with pytest.raises(ValueError):
        WestSampleGeometry(**change)


def test_render_surfaces_partition_supplied_plan_without_overlap():
    pytest.importorskip("pyvista", minversion="0.44")
    g = WestSampleGeometry()
    meshes = surface_meshes(g, world=False)
    assert meshes["sample_top"].area == pytest.approx(139.24)
    assert meshes["sample_wall"].bounds[4] == pytest.approx(-5.)
    assert meshes["outer_wall"].bounds[0] == pytest.approx(-47.75/2)
    assert meshes["outer_wall"].bounds[1] == pytest.approx(47.75/2)
    # Sum all coplanar regions: holes must be filled only by their own pieces.
    top_area = sum(meshes[name].area for name in ("outer_top", "center_top", "sample_top", "unidentified_round_feature"))
    assert top_area == pytest.approx(np.pi*(47.75/2-g.outer_edge_radius_mm)**2, rel=2e-4)
    assert "outer_upper_fillet" not in meshes
    assert "outer_lower_fillet" not in meshes
    xy = meshes["center_top"].cell_centers().points[:, :2]
    inside_square = ((abs(xy[:, 0]-g.sample_x_mm) < g.sample_width_mm/2-1e-8)
                     & (abs(xy[:, 1]-g.sample_y_mm) < g.sample_length_mm/2-1e-8))
    assert not np.any(inside_square)
    assert np.min(np.linalg.norm(xy-[g.feature_x_mm, g.feature_y_mm], axis=1)) > g.feature_diameter_mm/2-.01
    assert "unidentified_round_feature" not in surface_meshes(replace(g, feature_diameter_mm=0))


def test_whole_head_rotation_preserves_dimensions_and_coplanarity():
    pytest.importorskip("pyvista", minversion="0.44")
    g = WestSampleGeometry()
    meshes = surface_meshes(g)
    n = g.top_normal
    np.testing.assert_allclose(n, [np.sin(np.radians(5)), 0., np.cos(np.radians(5))])
    np.testing.assert_allclose(g.rotation_matrix.T@g.rotation_matrix, np.eye(3), atol=1e-15)
    for key in ("outer_top", "center_top", "sample_top", "unidentified_round_feature"):
        np.testing.assert_allclose((meshes[key].points-[0, 0, g.floor_lift_mm])@n, 0., atol=1e-12)
    np.testing.assert_allclose((meshes["sample_rear"].points-[0, 0, g.floor_lift_mm])@n, -5., atol=1e-12)
    assert meshes["sample_top"].area == pytest.approx(139.24)
    assert np.ptp(meshes["outer_top"].points[:, 2]) == pytest.approx((47.75-2*g.outer_edge_radius_mm)*np.sin(np.radians(5)))


def test_shot_207739_load_projects_once_onto_tilted_head():
    from pfc_thermal.dimes_head.west import west_shot_load as shot_load
    g = WestSampleGeometry()
    snapshot_input = reference_snapshot()
    load = shot_load(g, snapshot_input)
    snapshot = load["snapshot"]
    assert snapshot["shot"] == 207739 and snapshot["target_time_ms"] == 3500.
    assert snapshot["load"]["source_probes"] == "S-6+S-7"
    assert not snapshot["load"]["extrapolated"]
    assert load["q_parallel_W_m2"] == pytest.approx(59.22328318361029e6)
    # Default load is normalized downward along the field line (incoming_z < 0).
    assert load["incoming_direction"][2] < 0
    flat = shot_load(replace(g, head_tilt_deg=0), reference_snapshot())
    assert flat["q_perp_W_m2"] == pytest.approx(load["q_parallel_W_m2"]*np.sin(np.radians(load["source_grazing_angle_deg"])))
    # Independent projection using the measured toroidal and vertical components.
    expected = load["q_parallel_W_m2"]*(.9997431756169882*np.sin(np.radians(5))+.019552714443303414*np.cos(np.radians(5)))
    # With default head_tilt_deg = -5, downward flow along +x is shadowed (q_perp = 0);
    # flipping head tilt to +5 or toroidal_sign to -1 faces the downward flow directly.
    assert load["q_perp_W_m2"] == 0.
    forward = shot_load(replace(g, head_tilt_deg=5), reference_snapshot())
    assert forward["q_perp_W_m2"] == pytest.approx(expected)
    assert 6.1 < forward["effective_incidence_deg"] < 6.2
    reversed_tor = shot_load(g, reference_snapshot(), toroidal_sign=-1)
    assert reversed_tor["q_perp_W_m2"] == pytest.approx(expected)
    flipped = shot_load(g, reference_snapshot(), field_polarity=-1)
    np.testing.assert_allclose(load["magnetic_direction"], -np.array(flipped["magnetic_direction"]))
    np.testing.assert_allclose(load["incoming_direction"], -np.array(flipped["incoming_direction"]))
    assert load["snapshot"]["field"] == flipped["snapshot"]["field"]


def test_photo_axes_round_edges_and_upper_rim_floor_datum():
    pytest.importorskip("pyvista", minversion="0.44")
    g = WestSampleGeometry(outer_edge_radius_mm=1.5)
    np.testing.assert_allclose(g.physical_to_world([1, 0, 0]), [0, 1, 0])
    np.testing.assert_allclose(g.physical_to_world([0, 1, 0]), [-1, 0, 0])
    local = surface_meshes(g, world=False)
    for key, z_center in (("outer_upper_fillet", -1.5), ("outer_lower_fillet", -8.+1.5)):
        points = local[key].points
        radial = np.linalg.norm(points[:, :2], axis=1)
        np.testing.assert_allclose((radial-(47.75/2-1.5))**2+(points[:, 2]-z_center)**2, 1.5**2, atol=1e-12)
        expected = 2*np.pi*1.5*((47.75/2-1.5)*np.pi/2+1.5)
        assert local[key].area == pytest.approx(expected, rel=1e-3)
    for angle in (-5., 0., 5.):
        tilted = replace(g, head_tilt_deg=angle)
        meshes = surface_meshes(tilted)
        # The specified datum is the theoretical upper sharp edge, before rounding.
        corners = tilted.to_world([[-47.75/2, 0., 0.], [47.75/2, 0., 0.]])
        assert corners[:, 2].min() == pytest.approx(0., abs=1e-12)
        assert min(mesh.points[:, 2].min() for mesh in meshes.values()) < -7.
        assert tilted.floor_lift_mm == pytest.approx(47.75/2*abs(np.sin(np.radians(angle))))


def test_strike_line_is_straight_at_constant_radial_y():
    from pfc_thermal.dimes_head.west import strike_segments
    from pfc_thermal.dimes_head.west import west_shot_load as shot_load
    g = WestSampleGeometry()
    load = shot_load(g, reference_snapshot())
    assert load["magnetic_direction"][2] < 0
    assert load["incoming_direction"][2] < 0
    offset = load["strike_radial_offset_mm"]
    assert offset == pytest.approx(-16.019521713256824)
    segments = strike_segments(g, offset)
    assert len(segments) > 10
    for points in segments:
        np.testing.assert_allclose(points[:, 1], offset)
        local = (points-.08*g.top_normal-[0, 0, g.floor_lift_mm])@g.rotation_matrix
        np.testing.assert_allclose(local[:, 2], 0., atol=1e-12)
        assert np.all(np.isfinite(points))
    points = np.vstack(segments)
    direction = points[-1]-points[0]
    np.testing.assert_allclose(np.cross(points-points[0], direction), 0., atol=1e-11)
    assert not strike_segments(g, 40.)


def test_rounded_rim_flux_is_projected_with_local_normals():
    pytest.importorskip("pyvista", minversion="0.44")
    from pfc_thermal.dimes_head.west import west_shot_load as shot_load
    from pfc_thermal.dimes_head.west import attach_west_flux as attach_flux
    g = WestSampleGeometry(outer_edge_radius_mm=1.5)
    load = shot_load(g, reference_snapshot(), toroidal_sign=-1)
    meshes = surface_meshes(g)
    unmasked = meshes["outer_upper_fillet"].compute_normals(cell_normals=True, point_normals=False,
                                                            consistent_normals=False)
    unmasked_max = np.max(load["q_parallel_W_m2"]*np.maximum(
        -unmasked.cell_data["Normals"]@np.asarray(load["incoming_direction"]), 0.))/1e6
    maximum = attach_flux(g, meshes, load["q_perp_W_m2"], load)
    assert meshes["sample_top"]["q_perp_MW_m2"].max() == pytest.approx(load["q_perp_W_m2"] / 1e6)
    assert meshes["unidentified_round_feature"]["q_perp_MW_m2"].max() == pytest.approx(load["q_perp_W_m2"] / 1e6)
    assert meshes["unidentified_round_feature"].field_data["material_name"][0] == "pure tungsten"
    rim = meshes["outer_upper_fillet"]["q_perp_MW_m2"]
    assert rim.min() == 0.
    assert 0 < maximum < unmasked_max
    mesh = meshes["outer_upper_fillet"]
    centers = mesh.cell_centers().points
    assert np.any(centers[:, 2] <= 0)
    np.testing.assert_array_equal(rim[centers[:, 2] <= 0], 0.)
    illuminated = mesh.extract_cells(np.flatnonzero(rim > 0))
    assert illuminated.points[:, 2].min() >= -1e-10  # cells were split at the floor
    size = mesh.n_cells
    again = attach_flux(g, meshes, load["q_perp_W_m2"], load)
    assert meshes["outer_upper_fillet"].n_cells == size
    assert again == pytest.approx(maximum)
    assert "q_perp_MW_m2" not in meshes["outer_lower_fillet"].cell_data


def test_tile_shadow_boundary_and_thermal_profile_use_world_height():
    g = WestSampleGeometry()
    np.testing.assert_array_equal(g.above_surrounding_tiles([[0, 0, -.001], [0, 0, 0], [0, 0, .001]]),
                                  [False, False, True])
    assert g.sample_top_visibility(0., 0.) == 1.
    flat = replace(g, head_tilt_deg=0.)
    assert flat.sample_top_visibility(0., 0.) == 0.  # z=0 is shadowed, not exposed
    from pfc_thermal import PFCSimulation
    sim = PFCSimulation(material="tungsten", cross_section="square", toroidal_tilt_deg=0.,
                          width_mm=11.8, length_mm=11.8, thickness_mm=5.0,
                          q_parallel=1e6, alpha_B_deg=90.,
                          profile=lambda x, y: flat.sample_top_visibility(x, y),
                          nx=3, ny=3, nz=3)
    result = sim.run(t_total=.01, dt=.01)
    assert result.energy_in[-1] == 0.
    np.testing.assert_allclose(result.T_final, 300., atol=1e-10)


def test_flow_tracks_calculation_field_and_never_uses_cached_flow():
    from pfc_thermal.dimes_head.west import west_shot_load
    g = WestSampleGeometry()
    reversed_load = west_shot_load(g, reference_snapshot(), field_polarity=-1)
    original_load = west_shot_load(g, reference_snapshot(), field_polarity=1)
    for load in (reversed_load, original_load):
        field = np.array(load["assumed_load_magnetic_direction"])
        np.testing.assert_allclose(load["incoming_direction"], field/np.linalg.norm(field))
    assert original_load["incoming_direction"][2] < 0  # normalized downward along field line
    np.testing.assert_allclose(original_load["magnetic_direction"], -np.array(reversed_load["magnetic_direction"]))
    snapshot = reference_snapshot()
    snapshot["field"]["incoming_direction"] = [100., 0., 0.]  # legacy derived field must be ignored
    recalculated = west_shot_load(g, snapshot, field_polarity=-1)
    np.testing.assert_allclose(recalculated["incoming_direction"], reversed_load["incoming_direction"])
    assert recalculated["q_perp_W_m2"] == reversed_load["q_perp_W_m2"]


def test_log_flux_limits_exclude_zero_and_preserve_physical_values():
    from types import SimpleNamespace
    from pfc_thermal.dimes_head.west import west_flux_color_limits as flux_color_limits
    q = np.array([0., .0012, 4., 59.])
    meshes = {"top": SimpleNamespace(cell_data={"q_perp_MW_m2": q})}
    np.testing.assert_allclose(flux_color_limits(meshes, log_scale=True), [.001, 59.])
    np.testing.assert_allclose(flux_color_limits(meshes, log_scale=True, log_min_mw_m2=.01), [.01, 59.])
    np.testing.assert_array_equal(q, [0., .0012, 4., 59.])
    zero = {"top": SimpleNamespace(cell_data={"q_perp_MW_m2": np.zeros(3)})}
    low, high = flux_color_limits(zero, log_scale=True)
    assert 0 < low < high  # a valid legend range even with no positive heating
    for lower in (0., -1., np.nan, 100.):
        with pytest.raises(ValueError):
            flux_color_limits(meshes, log_scale=True, log_min_mw_m2=lower)
