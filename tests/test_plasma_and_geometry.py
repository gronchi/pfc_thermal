"""Unit tests for geometry, plasma sheath physics, and toroidal tilt effects."""

import numpy as np
import pytest

from pfc_thermal import PFCSimulation, Material, Solver3D, UniformProfile
from pfc_thermal.geometry import SampleGeometry
from pfc_thermal.plasma import LangmuirProbeData, PlasmaHeatSource


def test_sample_geometry_circular():
    geo = SampleGeometry(
        cross_section="circular",
        diameter_mm=25.4,
        thickness_mm=5.0,
        nx=31,
        ny=31,
        nz=15
    )
    # Check bounds are centered at 0
    assert np.isclose(geo.x_min, -0.0254 / 2.0)
    assert np.isclose(geo.x_max, 0.0254 / 2.0)
    assert np.isclose(geo.y_min, -0.0254 / 2.0)
    assert np.isclose(geo.y_max, 0.0254 / 2.0)
    assert np.isclose(geo.z_min, 0.0)
    assert np.isclose(geo.z_max, 0.005)

    # Center (0, 0) must be active
    i_mid = geo.nx // 2
    j_mid = geo.ny // 2
    assert geo.mask_2d[i_mid, j_mid]

    # Corner of bounding box must be inactive
    assert not geo.mask_2d[0, 0]
    assert not geo.mask_2d[0, -1]

    # Area must be close to pi * R^2
    expected_area = np.pi * (0.0254 / 2.0)**2
    assert np.isclose(geo.top_area, expected_area, rtol=0.05)


def test_sample_geometry_square():
    geo = SampleGeometry(
        cross_section="square",
        width_mm=20.0,
        length_mm=20.0,
        thickness_mm=5.0,
        nx=21,
        ny=21,
        nz=10
    )
    # All cells active
    assert np.all(geo.mask_2d)
    assert np.isclose(geo.top_area, 0.020 * 0.020)


def test_langmuir_probe_sheath_physics():
    probe = LangmuirProbeData(
        Te_eV=20.0,
        Jsat=1.0e5,  # 10 A/cm^2
        gamma=7.0,
        alpha_B_deg=2.0
    )
    # q_sheath = gamma * Te * Jsat = 7.0 * 20 * 1e5 = 1.4e7 W/m^2 = 14 MW/m^2
    q_sheath = probe.surface_sheath_heat_flux()
    assert np.isclose(q_sheath, 1.4e7)

    # q_par = q_sheath / sin(2 deg) ~ 1.4e7 / 0.034899 ~ 4.01e8 W/m^2 = 401 MW/m^2
    q_par = probe.parallel_heat_flux()
    expected_q_par = 1.4e7 / np.sin(np.radians(2.0))
    assert np.isclose(q_par, expected_q_par)


def test_toroidal_tilt_heat_flux_amplification():
    plasma = PlasmaHeatSource(
        q_parallel=2.0e7,  # 20 MW/m^2
        alpha_B_deg=2.0,
    )

    # Flat sample (0 deg tilt): q_flat ~ 0.70 MW/m^2
    sin_flat = plasma.compute_sin_theta_inc(toroidal_tilt_deg=0.0)
    q_flat = plasma.calculate_surface_heat_flux(0.0, toroidal_tilt_deg=0.0)

    # Tilted sample (10 deg tilt): q_tilt ~ 4.16 MW/m^2
    sin_tilt = plasma.compute_sin_theta_inc(toroidal_tilt_deg=10.0)
    q_tilt = plasma.calculate_surface_heat_flux(0.0, toroidal_tilt_deg=10.0)

    # sin(2 + 10 deg) = sin(12 deg) ~ 0.2079
    # sin(2 deg) ~ 0.0349 -> Amplification factor ~ 5.96x
    amplification = q_tilt / q_flat
    assert amplification > 5.5
    assert np.isclose(sin_tilt, np.sin(np.radians(12.0)))
    assert np.isclose(sin_flat, np.sin(np.radians(2.0)))


def test_applied_heat_flux_is_never_limited():
    plasma = PlasmaHeatSource(q_parallel=1.0e9, alpha_B_deg=2.0)
    q = plasma.calculate_surface_heat_flux(0.0, toroidal_tilt_deg=5.0)
    assert q == pytest.approx(1.0e9*np.sin(np.radians(7.0)))
    assert not hasattr(plasma, "max_q_perp")
    with pytest.raises(TypeError):
        PlasmaHeatSource(q_parallel=1e9, max_q_perp=1e7)


def test_jsat_conventions_differ_by_the_field_projection():
    common = dict(Te_eV=35., Jsat=1.9e5, gamma=7., alpha_B_deg=1.2)
    parallel = LangmuirProbeData(jsat_convention="parallel", **common)
    normal = LangmuirProbeData(jsat_convention="floor_normal", **common)
    assert parallel.parallel_heat_flux() == pytest.approx(7*35*1.9e5)
    assert normal.parallel_heat_flux() == pytest.approx(
        parallel.parallel_heat_flux()/np.sin(np.radians(1.2)))
    assert parallel.electron_density() == pytest.approx(
        1.9e5/(1.602176634e-19*parallel.sound_speed()))
    assert LangmuirProbeData(jsat_convention="field_aligned").jsat_convention == "parallel"
    with pytest.raises(ValueError, match="jsat_convention"):
        LangmuirProbeData(jsat_convention="perpendicular")


def test_simulation_warns_only_when_probe_convention_is_unspecified():
    with pytest.warns(UserWarning, match="jsat_convention"):
        PFCSimulation(nx=3, ny=3, nz=2)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        PFCSimulation(nx=3, ny=3, nz=2, jsat_convention="parallel")
        PFCSimulation(nx=3, ny=3, nz=2, q_parallel=1e7)


def test_time_dependent_grazing_angle_and_source_validation():
    p = PlasmaHeatSource(time_mode="series", time_array=[0., 1.], q_parallel_array=[1e7, 1e7],
                         alpha_B_array=[1., 3.])
    assert p.get_alpha_B(.5) == pytest.approx(2.)
    assert p.compute_sin_theta_inc(5., t=.5) == pytest.approx(np.sin(np.radians(7.)))
    assert p.compute_sin_theta_inc(5., t=None) == pytest.approx(np.sin(np.radians(6.)))
    with pytest.raises(ValueError, match="series"):
        PlasmaHeatSource(q_parallel=1e7, time_mode="series")
    with pytest.raises(ValueError, match="time_mode"):
        PlasmaHeatSource(q_parallel=1e7, time_mode="sine")
    with pytest.raises(ValueError, match="conflicts"):
        PlasmaHeatSource(probe_data=LangmuirProbeData(alpha_B_deg=1.5), alpha_B_deg=2.0)
    assert PlasmaHeatSource(probe_data=LangmuirProbeData(alpha_B_deg=1.5)).alpha_B_deg == 1.5


def test_rooftop_bevel_geometry():
    plasma = PlasmaHeatSource(q_parallel=1.0e8, alpha_B_deg=2.0)
    Y = np.linspace(-0.01, 0.01, 11)
    sin_theta = plasma.compute_sin_theta_inc(
        toroidal_tilt_deg=10.0,
        bevel_type="rooftop",
        Y_coord=Y
    )
    # Negative Y side faces the incoming field -> higher heat flux
    # Positive Y side is tilted away -> lower/shadowed
    assert np.all(sin_theta[Y < 0] > sin_theta[Y > 0])


@pytest.mark.parametrize("ny", [5, 6, 31])
def test_rooftop_load_is_split_by_area_for_any_ny(ny):
    # Each half of the roof receives exactly half of the area, including odd ny.
    g = SampleGeometry(cross_section="square", width_mm=20.0, length_mm=20.0, nx=3, ny=ny, nz=1,
                       toroidal_tilt_deg=5., bevel_type="rooftop")
    p = PlasmaHeatSource(q_parallel=1e8, alpha_B_deg=2.)
    s = Solver3D(g, Material("m", 1000., 100., 1000., emissivity=0.), p, UniformProfile())
    applied = np.sum(s.top_flux(0.)*s.top_areas)
    exact = 1e8*g.top_area*(np.sin(np.radians(7.))/2 + max(np.sin(np.radians(-3.)), 0.)/2)
    assert applied == pytest.approx(exact, rel=1e-12)
    if ny % 2:
        np.testing.assert_allclose(g.local_tilt_deg[:, ny//2], 0., atol=1e-12)


@pytest.mark.parametrize("nx,ny", [(1, 1), (2, 3), (15, 15), (31, 24)])
def test_circle_physical_area_volume_and_boundary(nx, ny):
    g = SampleGeometry(nx=nx, ny=ny, nz=2)
    mat = Material('analytic', 1000., 100., 1000., emissivity=0.)
    plasma = PlasmaHeatSource(q_parallel=0., alpha_B_deg=90.)
    s = Solver3D(g, mat, plasma, UniformProfile())
    assert g.top_area == pytest.approx(np.pi*(g.diameter/2)**2, rel=1e-10)
    assert g.total_volume == pytest.approx(g.top_area*g.thickness, rel=1e-12)
    assert s.volumes.sum() == pytest.approx(g.total_volume, rel=1e-12)
    assert s.side_areas.sum() == pytest.approx(np.pi*g.diameter*g.thickness, rel=1e-12)
    assert np.all(g.cell_area[g.mask_2d] > 0)
    assert np.all(s.system.distances > 0)


def test_reported_flux_matches_applied_load():
    sim = PFCSimulation(cross_section="square", nx=2, ny=2, nz=2,
                         q_parallel=1e9, toroidal_tilt_deg=5.)
    r = sim.run(.02, .02)
    q = 1e9*np.sin(np.radians(7.))
    np.testing.assert_allclose(r.q_plasma_history, q)
    assert r.energy_in[-1] == pytest.approx(q*.02*sim.geometry.top_area)
    assert f"{q/1e6:.2f} MW/m" in sim.summary()


def test_probe_density_uses_same_projection_as_parallel_heat_flux():
    probe = LangmuirProbeData()
    normal = probe.electron_density()
    parallel = probe.electron_density(current_is_parallel=True)
    assert normal*np.sin(np.radians(probe.alpha_B_deg)) == pytest.approx(parallel)
    field_aligned = LangmuirProbeData(jsat_convention="parallel")
    assert field_aligned.electron_density() == pytest.approx(parallel)


def test_floor_normal_probe_tracks_changing_grazing_angle():
    probe = LangmuirProbeData(Te_eV=10., Jsat=100., jsat_convention="floor_normal")
    source = PlasmaHeatSource(probe_data=probe, time_array=[0., 1.], alpha_B_array=[2., 4.])
    for t in [0., .5, 1.]:
        assert source.calculate_surface_heat_flux(t, 0.) == pytest.approx(7000.)
    with pytest.raises(ValueError, match="increasing"):
        PlasmaHeatSource(probe_data=probe, time_array=[1., 0.], alpha_B_array=[2., 4.])
