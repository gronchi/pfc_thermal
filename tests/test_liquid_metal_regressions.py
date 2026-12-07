"""Physical invariants and coupled-solver regressions for liquid-metal CPS."""
from dataclasses import replace
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from pfc_thermal import (
    Lithium, Tin, Tungsten, CPSComposite, CPSHydraulics, DivertletCavity,
    PFCSimulation, HertzKnudsenEvaporation, ArealDensityVaporShielding,
)
from pfc_thermal.boundary import BoundaryConditions
from pfc_thermal.thermal_system import ThermalSystem
from pfc_thermal.divertlet import AVOGADRO


def system(material=Lithium, cavity=None, temperatures=(1000.,), hydraulic=None,
           shielding=None):
    n = len(temperatures)
    empty = np.array([], dtype=int)
    z = np.array([])
    bc = BoundaryConditions(
        T_vessel=1000., T_graphite=1000.,
        evaporation_model=HertzKnudsenEvaporation(
            getattr(material, "liquid", material)),
        divertlet_cavity=cavity, cps_hydraulics=hydraulic,
        vapor_shielding_model=shielding,
    )
    s = ThermalSystem(material, bc, np.full(n, 1e-6),
                      (empty, empty, z, z, z),
                      (np.arange(n), np.full(n, 5e-4/n),
                       np.full(n, .001), np.zeros(n, dtype=int)))
    s.initialize(1000.)
    return s


def test_published_vapor_pressures():
    # Independent numerical checkpoints from the NIST correlations cited in the plan.
    assert Lithium.P_sat(1617.2) == pytest.approx(101325., rel=.05)
    assert Tin.P_sat(2000.) == pytest.approx(1687.506408, rel=1e-8)
    assert Lithium.vapor_pressure_range == (730., 1970.)
    assert Tin.vapor_pressure_range == (1765., 2543.)


@pytest.mark.parametrize("metal", [Lithium, Tin])
def test_full_latent_heat_and_enthalpy_derivative(metal):
    lo, hi = metal.T_melt-metal.melting_half_width, metal.T_melt+metal.melting_half_width
    sensible = quad(metal.specific_heat, lo, hi, points=[metal.T_melt])[0]
    assert metal.enthalpy_change(hi, lo)-sensible == pytest.approx(metal.latent_heat_fusion, rel=1e-10)
    for t in (lo-10, lo+2, metal.T_melt, hi-2, hi+10):
        dh = metal.enthalpy_change(t+.001, t-.001)/.002
        assert dh == pytest.approx(metal.cp(t), rel=1e-7)
    constant_cp = replace(metal, specific_heat=100.)
    assert constant_cp.enthalpy_change(hi, lo) == pytest.approx(
        100*(hi-lo)+metal.latent_heat_fusion)


def test_composite_mass_weighting_and_bruggeman():
    cps = CPSComposite(liquid=Tin, porosity=.65, conductivity_model="bruggeman")
    for t in (300., 505., 1000.):
        km, kl, k = Tungsten.k(t), Tin.k(t), cps.k(t)
        residual = .35*(km-k)/(km+2*k)+.65*(kl-k)/(kl+2*k)
        assert abs(residual) < 1e-14
        assert 1/(.35/km+.65/kl) <= k <= .35*km+.65*kl
        assert cps.enthalpy_change(t+.001, t-.001)/.002 == pytest.approx(cps.cp(t), rel=1e-7)
    w = cps.liquid_mass_fraction
    expected = (1-w)*Tungsten.enthalpy_change(550, 450)+w*Tin.enthalpy_change(550, 450)
    assert cps.enthalpy_change(550, 450) == pytest.approx(expected)


def test_evaporation_unequal_temperatures_and_derivative():
    e = HertzKnudsenEvaporation(Lithium)
    t, tv = 1000., 450.
    equilibrium_pressure = Lithium.P_sat(t)*np.sqrt(tv/t)
    assert e.mass_flux(t, equilibrium_pressure, T_vapor=tv) == pytest.approx(0., abs=1e-15)
    assert e.mass_flux(t, equilibrium_pressure/2, T_vapor=tv) == pytest.approx(e.mass_flux(t)/2)
    expected_slope = e.heat_flux(t)*(18302/t**2-(.2239+.5)/t)
    assert e.d_heat_flux_dT(t) == pytest.approx(expected_slope, rel=1e-7)


def test_evaporation_can_cool_below_environment():
    s = system()
    power, _, _, face, loss = s.state(np.array([1000.]), np.array([0.]))
    assert 0 < face[0] < 1000.
    resistance = .001/Lithium.k(1000.)
    assert face[0]-1000.+resistance*loss[0] == pytest.approx(0., abs=1e-9)
    assert power[0] < 0


@pytest.mark.parametrize("dt", [1e-8, 1e-6, 1e-3])
@pytest.mark.parametrize("sealed", [False, True])
def test_prescribed_source_cavity_conserves_mass(dt, sealed):
    c = DivertletCavity(target_area_m2=5e-4, quasi_steady=False,
                       aperture_area_m2=0 if sealed else 1e-4,
                       wall_area_m2=0 if sealed else .001)
    supplied = 0.
    for j in (.001, .002, 0., 0.):
        c.update(dt, 1000., j)
        supplied += j*c.target_area_m2*dt
        accounted = c.n_vapor*c.volume_m3*c.molar_mass/AVOGADRO+c.m_escaped+c.m_condensed
        assert accounted == pytest.approx(supplied, rel=1e-10, abs=1e-25)


def test_restricted_cavity_coupled_steady_balance():
    c = DivertletCavity(target_area_m2=5e-4, aperture_area_m2=1e-6, wall_area_m2=0.)
    s = system(cavity=c)
    T, q = np.array([1000.]), np.array([2e5])
    pressures = []
    for _ in range(3):
        face = s.state(T, q)[3]
        j = s.decompose_face_loss(face, q)[3][0]
        n = s._boundary_density
        source = j*c.target_area_m2*AVOGADRO/c.molar_mass
        assert source == pytest.approx(sum(c.conductances())*n, rel=1e-8)
        pressures.append(s._boundary_pressure)
        c.commit(n, .001)
    assert pressures == pytest.approx([pressures[0]]*3)


@pytest.mark.parametrize("method", ["implicit", "explicit"])
@pytest.mark.parametrize("sealed", [False, True])
def test_coupled_transient_mass_and_energy_conservation(method, sealed):
    c = DivertletCavity(target_area_m2=5e-4, quasi_steady=False,
                       aperture_area_m2=0. if sealed else 1e-6, wall_area_m2=0.)
    s = system(cavity=c, shielding=ArealDensityVaporShielding())
    T = np.array([1000.])
    supplied = ein = lost = 0.
    for i in range(3):
        dt = 2e-5
        s.set_time((i+1)*dt)
        if method == "implicit":
            T, _, loss = s.implicit_step(T, dt, np.array([2e5]))
            ein += dt*5e-4*2e5
            lost += dt*5e-4*loss[0]
        else:
            T, ei, et, eb = s.explicit_step(T, i*dt, dt, lambda t: np.array([2e5]))
            ein += ei
            lost += et+eb
        supplied += s.last_evap_mass
        accounted = c.n_vapor*c.volume_m3*c.molar_mass/AVOGADRO+c.m_escaped+c.m_condensed
        assert accounted == pytest.approx(supplied, rel=1e-7, abs=1e-22)
    assert ein-lost == pytest.approx(s.energy_change(T), rel=1e-6, abs=1e-9)


def test_density_shielding_uses_cavity_inventory():
    sh = ArealDensityVaporShielding()
    eta = sh.shielding_fraction(1000., 0., column_density=sh.N_crit)
    assert eta == pytest.approx(sh.eta_max*(1-np.exp(-1)))
    sim = PFCSimulation(material="tin", q_parallel=1e6, vapor_shielding="density")
    assert sim.boundary.vapor_shielding_model.M == Tin.molar_mass


def test_overlayer_inventory_local_dryout_and_reset():
    hyd = CPSHydraulics(contact_angle_deg=180., initial_liquid_overlayer_m=1e-7)
    assert hyd.max_replenishment_flux(Lithium, 300.) == 0.
    s = system(hydraulic=hyd, temperatures=(1000., 300.))
    e = s.bc.evaporation_model
    j = e.mass_flux(1000.)
    # Hot face depletes while the mean mass demand would leave overlayer.
    dt = 1.2*hyd.initial_liquid_overlayer_m*Lithium.rho(1000.)/j
    s._record_step(np.array([1000., 300.]), np.zeros(2), dt, dt)
    assert s.hydraulics_faces[0].dryout_occurred
    assert not s.hydraulics_faces[1].dryout_occurred
    assert hyd.dryout_time == pytest.approx(dt/1.2)
    s.initialize(1000.)
    assert not hyd.dryout_occurred
    assert hyd.film_thickness_m == 1e-7
    zero = CPSHydraulics(initial_liquid_overlayer_m=0.)
    assert not zero.update(.01, Lithium, 1000., 0.)["dryout"]


@pytest.mark.parametrize("method", ["implicit", "explicit"])
def test_3d_diagnostics_and_repeated_run(method):
    sim = PFCSimulation(material="cps_w_li", nx=3, ny=3, nz=2,
                          q_parallel=2e6, alpha_B_deg=90., profile="uniform",
                          vapor_shielding="density", divertlet=True)
    kwargs = dict(t_total=.0002, dt=.0001, T_initial=1000., method=method)
    first = sim.run(**kwargs)
    second = sim.run(**kwargs)
    assert second.T_max_surface == pytest.approx(first.T_max_surface)
    assert second.mass_loss_cumulative_history == pytest.approx(first.mass_loss_cumulative_history)
    assert second.divertlet_pressure_history == pytest.approx(first.divertlet_pressure_history)
    assert first.energy_evaporated_top == pytest.approx(
        first.mass_loss_cumulative_history*Lithium.latent_heat_vap)
    total = (first.energy_radiated_top+first.energy_evaporated_top+
             first.energy_vapor_shielded+first.energy_lost_graphite+first.energy_internal_change)
    assert total == pytest.approx(first.energy_in, rel=1e-6, abs=1e-8)


def test_temperature_locking_is_energy_balance():
    # A thin, insulated body approaches the independent radiative/evaporative
    # equilibrium; no fixed "locking temperature" is assumed.
    metal = replace(Lithium, emissivity=0.)
    q = 2e6
    equilibrium = brentq(lambda t: HertzKnudsenEvaporation(metal).heat_flux(t)-q, 800, 1800)
    sim = PFCSimulation(material=metal, thickness_mm=0.1, q_parallel=q,
                          alpha_B_deg=90., profile="uniform",
                          emissivity_graphite=0., toroidal_tilt_deg=0.)
    r = sim.run_1d(t_total=.15, dt=.001, nz=2, T_initial=equilibrium-30)
    assert r.T_surface[-1] == pytest.approx(equilibrium, abs=.1)
    assert abs(r.T_surface[-1]-r.T_surface[-2]) < .01


@pytest.mark.parametrize("material", [Lithium, Tin, CPSComposite()])
def test_explicit_enthalpy_inversion_crosses_melting(material):
    s = system(material=material)
    melt = material.melting_point
    initial = np.array([melt-24., melt+24.])
    desired = np.array([melt+4., melt-4.])
    increments = material.enthalpy_change(desired, initial)
    result = s.temperature_from_increment(initial, increments)
    assert result == pytest.approx(desired, abs=1e-8)


def test_sealed_quasi_steady_cavity_requires_transient_mode():
    c = DivertletCavity(target_area_m2=5e-4, aperture_area_m2=0., wall_area_m2=0.)
    s = system(cavity=c)
    with pytest.raises(ValueError, match="transient"):
        s.state(np.array([1000.]), np.zeros(1))


def test_transient_implicit_refines_toward_explicit_solution():
    def run(method, dt):
        c = DivertletCavity(target_area_m2=5e-4, quasi_steady=False,
                           aperture_area_m2=1e-6, wall_area_m2=0.)
        s = system(cavity=c)
        T = np.array([1000.])
        for i in range(round(2e-5/dt)):
            if method == "implicit":
                s.set_time((i+1)*dt)
                T = s.implicit_step(T, dt, np.array([2e5]))[0]
            else:
                T = s.explicit_step(T, i*dt, dt, lambda t: np.array([2e5]))[0]
        return np.array([T[0], c.P_vapor])
    reference = run("explicit", 2.5e-7)
    coarse = run("implicit", 1e-5)
    fine = run("implicit", 1.25e-6)
    # Both the energy solution and the neutral transient converge.
    assert np.all(np.abs(fine-reference) < np.abs(coarse-reference))


def test_cps_emissivity_override_and_export_channels(tmp_path):
    import pandas as pd
    from pfc_thermal.data_io import export_results_to_csv, export_results_to_npz
    cps = CPSComposite()
    sim = PFCSimulation(material=cps, sample_emissivity=.3, nx=3, ny=3, nz=2,
                          q_parallel=2e6, alpha_B_deg=90.,
                          vapor_shielding="density", divertlet=True)
    assert cps.emissivity == .2
    assert sim.material.eps(1000.) == .3
    result = sim.run(t_total=.0001, dt=.0001, T_initial=1000.)
    csv = tmp_path/"liquid.csv"
    npz = tmp_path/"liquid.npz"
    export_results_to_csv(result, str(csv))
    export_results_to_npz(result, str(npz))
    frame = pd.read_csv(csv)
    assert frame["energy_evaporated_top_J"].to_numpy() == pytest.approx(result.energy_evaporated_top)
    with np.load(npz) as archive:
        assert archive["energy_vapor_shielded"] == pytest.approx(result.energy_vapor_shielded)
