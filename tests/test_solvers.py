"""Unit tests for 3D FVM and 1D solvers, energy balance, and boundary conditions."""

import numpy as np
import pytest
from scipy.integrate import trapezoid

from pfc_thermal import (
    BoundaryConditions, PFCSimulation, Graphite, Material, PlasmaHeatSource,
    SampleGeometry, Solver1D, Solver3D, Tungsten, UniformProfile,
)


@pytest.mark.parametrize("method", ["implicit", "explicit"])
def test_prescribed_surface_flux_energy(method):
    sim = PFCSimulation(nx=7, ny=5, nz=3, q_parallel=0.)
    g = sim.geometry
    flux = np.where(g.centroid_x < 0, 1e6, 2e6)
    flux[~g.mask_2d] = np.nan
    result = sim.run(t_total=0.002, dt=0.001, method=method,
                     surface_flux=lambda t: flux)
    power = (flux[g.mask_2d] * g.cell_area[g.mask_2d]).sum()
    assert result.energy_in[-1] == pytest.approx(0.002 * power)
    column = sim.run_1d(t_total=0.002, dt=0.001, nz=3, method=method,
                        surface_flux=2e6)
    assert column.energy_in[-1] == pytest.approx(4000.)


def test_3d_simulation_circular_tungsten():
    sim = PFCSimulation(
        material="tungsten",
        cross_section="circular",
        diameter_mm=25.4,
        thickness_mm=5.0,
        toroidal_tilt_deg=5.0,
        Te_eV=20.0,
        Jsat=1.0e5,
        jsat_convention="floor_normal",
        alpha_B_deg=2.0,
        profile="uniform",
        h_contact=0.0,  # Pure radiation
        nx=15,
        ny=15,
        nz=10
    )
    result = sim.run(t_total=0.5, dt=0.05, T_initial=300.0)

    # Temperature must rise above initial
    assert result.peak_temperature > 300.0
    assert result.T_max_surface[-1] > result.T_bottom_center[-1]

    # Energy balance must close with low error (< 0.5%)
    assert np.max(np.abs(result.energy_balance_error_percent[1:])) < 0.5

    # Radiation energy must be positive
    assert result.energy_radiated_top[-1] > 0.0
    assert result.energy_lost_graphite[-1] > 0.0


def test_3d_simulation_square_geometry():
    sim = PFCSimulation(
        material="tungsten",
        cross_section="square",
        width_mm=20.0,
        length_mm=20.0,
        thickness_mm=4.0,
        toroidal_tilt_deg=0.0,
        q_parallel=5.0e7,
        alpha_B_deg=2.0,
        nx=15,
        ny=15,
        nz=10
    )
    result = sim.run(t_total=0.2, dt=0.02, T_initial=300.0)
    assert result.peak_temperature > 300.0
    assert np.all(np.isfinite(result.T_final))


def test_toroidal_tilt_increases_sample_temperature():
    # Run flat sample (tilt = 0)
    sim_flat = PFCSimulation(
        material="tungsten",
        cross_section="circular",
        diameter_mm=25.4,
        thickness_mm=5.0,
        toroidal_tilt_deg=0.0,
        q_parallel=1.0e8,
        alpha_B_deg=2.0,
        nx=15,
        ny=15,
        nz=10
    )
    res_flat = sim_flat.run(t_total=0.3, dt=0.05)

    # Run tilted sample (tilt = 10 deg)
    sim_tilt = PFCSimulation(
        material="tungsten",
        cross_section="circular",
        diameter_mm=25.4,
        thickness_mm=5.0,
        toroidal_tilt_deg=10.0,
        q_parallel=1.0e8,
        alpha_B_deg=2.0,
        nx=15,
        ny=15,
        nz=10
    )
    res_tilt = sim_tilt.run(t_total=0.3, dt=0.05)

    # Tilted sample must reach substantially higher temperature due to increased incident flux!
    assert res_tilt.peak_temperature > res_flat.peak_temperature + 50.0


def test_conduction_to_graphite_effect():
    # Pure radiation
    sim_rad = PFCSimulation(
        material="graphite",
        cross_section="square",
        diameter_mm=20.0,
        thickness_mm=5.0,
        q_parallel=5.0e7,
        h_contact=0.0,  # pure radiation
        nx=15,
        ny=15,
        nz=10
    )
    res_rad = sim_rad.run(t_total=1.0, dt=0.1)

    # Radiation + Conduction to graphite (h_contact = 1000 W/m^2*K)
    sim_cond = PFCSimulation(
        material="graphite",
        cross_section="square",
        diameter_mm=20.0,
        thickness_mm=5.0,
        q_parallel=5.0e7,
        h_contact=1000.0,  # contact conduction
        nx=15,
        ny=15,
        nz=10
    )
    res_cond = sim_cond.run(t_total=1.0, dt=0.1)

    # With conduction to graphite, energy lost to graphite is larger and temperature is lower
    assert res_cond.energy_lost_graphite[-1] > res_rad.energy_lost_graphite[-1]
    assert res_cond.peak_temperature < res_rad.peak_temperature


def test_1d_solver_consistency():
    sim = PFCSimulation(
        material="molybdenum",
        thickness_mm=5.0,
        toroidal_tilt_deg=5.0,
        q_parallel=1.0e8,
        alpha_B_deg=2.0
    )
    res_1d = sim.run_1d(t_total=0.5, dt=0.01, nz=30)
    assert res_1d.peak_temperature > 300.0
    assert len(res_1d.time) == len(res_1d.T_surface)


def constant():
    return Material("analytic", 1000., 100., 1000., emissivity=0., melting_point=10000.)


def source(q):
    return PlasmaHeatSource(q_parallel=q, alpha_B_deg=90.)


def box(material=None, q=1e6, nz=1, boundary=None):
    return Solver3D(SampleGeometry(cross_section="square", width_mm=20.0, length_mm=20.0,
                                  thickness_mm=5.0, nx=1, ny=1, nz=nz),
                    material or constant(), source(q), UniformProfile(), boundary)


def test_reference_material_values_and_physical_melting_threshold():
    # Rounded reference data from Tolias (2017), independent of implementation.
    np.testing.assert_allclose(Tungsten.k(np.array([1000., 2000., 3600.])),
                               [119.550, 100.3755, 87.8055], rtol=2e-6)
    assert Tungsten.cp(3600.) == pytest.approx(268.5052, rel=1e-6)
    assert Graphite.cp(3000.) == pytest.approx(2224.401, rel=1e-6)
    assert Tungsten.melting_point == 3695.
    assert box(Tungsten, q=0).solve(.01, .01, T_initial=3800.).melted
    assert np.all(np.diff(Graphite.cp(np.linspace(300., 3000., 20))) > 0)


@pytest.mark.parametrize("method", ["implicit", "explicit"])
def test_temperature_dependent_enthalpy_is_conserved(method):
    mat = Material("linear cp", 1000., 100., lambda T: 500.+.5*T,
                   emissivity=0., melting_point=10000.)
    s = box(mat, q=1e7)
    r = s.solve(1., .05, method=method)
    rise = r.T_final[0, 0, 0]-300.
    mass = 1000.*s.geo.total_volume
    analytical_energy = mass*(650.*rise + .25*rise**2)
    assert analytical_energy == pytest.approx(r.energy_in[-1], rel=2e-8)
    assert r.energy_internal_change[-1] == pytest.approx(analytical_energy, rel=2e-8)
    assert abs(r.energy_balance_error_percent[-1]) < 1e-5


@pytest.mark.parametrize("nz", [1, 2, 10])
@pytest.mark.parametrize("dimension", [1, 3])
def test_exact_steady_slab_face_temperatures(nz, dimension):
    bc = BoundaryConditions(h_contact_bottom=1e4)
    if dimension == 1:
        r = Solver1D(5.0, constant(), source(1e6), nz=nz, boundary=bc).solve(20., .2)
        top, bottom = r.T_surface[-1], r.T_bottom[-1]
    else:
        r = box(nz=nz, boundary=bc).solve(20., .2)
        top, bottom = r.T_max_surface[-1], r.T_bottom_center[-1]
    assert bottom == pytest.approx(400., abs=2e-6)
    assert top == pytest.approx(450., abs=2e-6)


@pytest.mark.parametrize("dt", [.1, .01, .001])
def test_small_heat_inputs_survive_timestep_refinement(dt):
    r = box(q=100.).solve(1., dt)
    assert r.T_final[0, 0, 0] == pytest.approx(300.02, abs=1e-9)
    assert r.energy_internal_change[-1] == pytest.approx(r.energy_in[-1], rel=1e-7)


def test_explicit_is_forward_euler_and_implicit_is_backward_euler():
    # One-cell convection with finite half-cell resistance has a closed-form update.
    bc = BoundaryConditions(h_contact_bottom=1000.)
    s = box(q=0, boundary=bc)
    dt = .01
    capacity = 1000.*1000.*.005
    h_effective = 1000./(1+1000.*.0025/100.)
    rate = h_effective/capacity
    explicit = s.solve(dt, dt, T_initial=400., method="explicit")
    implicit = s.solve(dt, dt, T_initial=400., method="implicit")
    assert explicit.T_final[0, 0, 0] == pytest.approx(300.+100.*(1-dt*rate), abs=1e-8)
    assert implicit.T_final[0, 0, 0] == pytest.approx(300.+100./(1+dt*rate), abs=1e-8)
    assert explicit.method == "explicit"
    assert abs(explicit.energy_balance_error_percent[-1]) < 1e-5


def test_explicit_subcycles_and_converges():
    s = box(q=1e6, nz=5)
    explicit = s.solve(.1, .05, method="explicit")
    reference = s.solve(.1, .0005, method="implicit")
    np.testing.assert_allclose(explicit.T_final, reference.T_final, atol=.2, rtol=0)
    assert abs(explicit.energy_balance_error_percent[-1]) < 1e-5


def test_local_1d_column_respects_zero_profile_and_rooftop():
    dark = PFCSimulation(q_parallel=5e7, profile=lambda x, y: np.zeros_like(x))
    r = dark.run_1d(.1, .01, nz=5)
    np.testing.assert_allclose(r.T_history, 300., atol=1e-10)
    sim = PFCSimulation(q_parallel=5e7, bevel_type="rooftop", toroidal_tilt_deg=10.)
    front = sim.run_1d(.1, .01, nz=5, y=-.005)
    back = sim.run_1d(.1, .01, nz=5, y=.005)
    assert front.peak_temperature > 300.
    assert back.peak_temperature == pytest.approx(300., abs=1e-9)


def test_invalid_method_is_rejected():
    with pytest.raises(ValueError, match="method"):
        box().solve(.1, .01, method="typo")


def test_cut_cell_columns_match_1d_for_uniform_flux_and_insulated_sides():
    mat = Material("variable cp", 1000., lambda T: 100., lambda T: 500.+.5*T,
                   emissivity=0.)
    bc = BoundaryConditions(h_contact_bottom=1000.)
    s = Solver3D(SampleGeometry(nx=7, ny=9, nz=4), mat, source(2e6), UniformProfile(), bc)
    three = s.solve(.2, .02)
    one = Solver1D(5.0, mat, source(2e6), nz=4, boundary=bc).solve(.2, .02)
    np.testing.assert_allclose(three.T_max_surface, one.T_surface, atol=1e-6, rtol=0)
    np.testing.assert_allclose(three.T_bottom_center, one.T_bottom, atol=1e-6, rtol=0)
    assert abs(three.energy_balance_error_percent[-1]) < 1e-5


@pytest.mark.parametrize("dimension", [1, 3])
def test_time_dependent_holder_temperature_drives_contact_loss(dimension):
    # No input; the bottom contact reservoir jumps from 300 K to 500 K at t = 1 s.
    bc = BoundaryConditions(h_contact_bottom=1e4, T_graphite=lambda t: 300. if t < 1. else 500.)
    if dimension == 1:
        r = Solver1D(5.0, constant(), source(0.), nz=4, boundary=bc).solve(40., .1)
        final, early = r.T_profile_final, r.T_bottom[5]
    else:
        r = box(q=0., nz=4, boundary=bc).solve(40., .1)
        final, early = r.T_final[0, 0, :], r.T_bottom_center[5]
    assert early == pytest.approx(300., abs=1e-9)
    np.testing.assert_allclose(final, 500., atol=1e-3)


def test_time_dependent_angle_and_profile_set_the_applied_energy():
    from pfc_thermal import SpatioTemporalProfile
    times = np.array([0., 1.])
    p = PlasmaHeatSource(time_mode="series", time_array=times, q_parallel_array=[1e6, 1e6],
                         alpha_B_array=[90., 30.])
    g = SampleGeometry(cross_section="square", width_mm=20.0, length_mm=20.0, nx=4, ny=2, nz=1)
    # Factor rises linearly in time from 1 to 3, uniform in x.
    prof = SpatioTemporalProfile([-.01, .01], times, [[1., 1.], [3., 3.]])
    s = Solver3D(g, constant(), p, prof)
    r = s.solve(1., .001)
    t = np.linspace(0., 1., 100001)
    flux = 1e6*(1+2*t)*np.sin(np.radians(90.-60.*t))
    assert r.energy_in[-1] == pytest.approx(trapezoid(flux, t)*g.top_area, rel=1e-6)
    assert r.q_plasma_history[-1] == pytest.approx(3e6*np.sin(np.radians(30.)))


def test_sample_emissivity_override_keeps_material_database_intact():
    sim = PFCSimulation(q_parallel=1e7, sample_emissivity=.1, nx=3, ny=3, nz=2)
    assert sim.material.eps(2000.) == pytest.approx(.1)
    assert Tungsten.eps(2000.) == pytest.approx(min(.2+.00008*1700., .45))


def test_top_radiation_uses_reconstructed_surface_temperature():
    mat = Material("radiating", 1000., 100., 1000., emissivity=.6)
    s = box(mat, q=2e6, nz=2)
    r = s.solve(.2, .02, T_initial=900., snapshot_interval=.02)
    # Constant source: endpoint faces are also the implicit step's faces.
    temperatures = np.array([surface[0, 0] for surface in r.snapshots_surface[1:]])
    direct_loss = .02*s.geo.top_area*np.sum(.6*5.670374419e-8*(temperatures**4-300.**4))
    assert r.energy_radiated_top[-1] == pytest.approx(direct_loss, rel=1e-8)
    assert abs(r.energy_balance_error_percent[-1]) < 1e-5
    assert r.snapshots_surface[-1][0, 0] > r.T_final[0, 0, 0]
