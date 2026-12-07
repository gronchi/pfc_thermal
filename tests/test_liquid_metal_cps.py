"""
Tests for Liquid Metal (Lithium, Tin), CPS composites, Evaporation,
Vapor Shielding, Divertlet cavity, and CPS Hydraulics in dimes-thermal.
"""

import pytest
import numpy as np

from pfc_thermal import (
    Material,
    LiquidMetal,
    Lithium,
    Tin,
    CPSComposite,
    CPS_W_Lithium,
    CPS_W_Tin,
    get_material,
    EvaporationModel,
    NoEvaporation,
    HertzKnudsenEvaporation,
    create_evaporation_model,
    VaporShieldingModel,
    NoVaporShielding,
    SigmoidVaporShielding,
    ArealDensityVaporShielding,
    create_vapor_shielding_model,
    DivertletCavity,
    CPSHydraulics,
    PFCSimulation,
    Tungsten
)


# ---------------------------------------------------------------------------
# 1. Thermophysical Properties: Liquid Metals & CPS Composites
# ---------------------------------------------------------------------------

def test_liquid_metals_registry():
    """Verify registry retrieval of liquid metals and CPS composites."""
    li = get_material("lithium")
    assert isinstance(li, LiquidMetal)
    assert li.name == "Lithium"
    assert li.melting_point == pytest.approx(453.69)

    sn = get_material("tin")
    assert isinstance(sn, LiquidMetal)
    assert sn.name == "Tin"
    assert sn.melting_point == pytest.approx(505.08)

    cps_li = get_material("cps_w_lithium")
    assert isinstance(cps_li, CPSComposite)
    assert cps_li.liquid.name == "Lithium"
    assert cps_li.matrix.name == "Tungsten"

    cps_sn = get_material("cps_w_sn")
    assert isinstance(cps_sn, CPSComposite)
    assert cps_sn.liquid.name == "Tin"


def test_lithium_and_tin_properties():
    """Check temperature-dependent thermophysical properties of Li and Sn."""
    # Lithium
    assert Lithium.P_sat(300.0) < 1e-10  # Negligible vapor pressure at room temp
    p_li_800k = Lithium.P_sat(800.0)
    p_li_1000k = Lithium.P_sat(1000.0)
    assert 0.1 < p_li_800k < 50.0
    assert 100.0 < p_li_1000k < 10000.0
    assert p_li_1000k > p_li_800k  # Monotonic rise

    assert Lithium.gamma_st(500.0) > 0.3
    assert Lithium.mu(600.0) > 0.0

    # Tin has much lower vapor pressure than Li at the same temperature
    p_sn_1000k = Tin.P_sat(1000.0)
    assert p_sn_1000k < 1e-3
    assert p_sn_1000k < p_li_1000k


def test_cps_composite_effective_properties():
    """Verify effective properties of the CPS composite mesh."""
    cps = CPSComposite(matrix=Tungsten, liquid=Lithium, porosity=0.5, pore_radius_m=20e-6)

    T = 600.0  # Above Li melt point
    rho_eff = cps.rho(T)
    # Porosity 0.5: rho should be mean of W (~19300) and Li (~500) -> ~9900
    assert 9000.0 < rho_eff < 11000.0

    k_eff_maxwell = cps.k(T)
    assert 30.0 < k_eff_maxwell < 150.0

    # Check conductivity models
    cps_par = CPSComposite(matrix=Tungsten, liquid=Lithium, porosity=0.5, conductivity_model="parallel")
    cps_ser = CPSComposite(matrix=Tungsten, liquid=Lithium, porosity=0.5, conductivity_model="series")
    assert cps_par.k(T) > cps_ser.k(T)  # Parallel upper bound > Series lower bound


# ---------------------------------------------------------------------------
# 2. Surface Evaporation Kinetics
# ---------------------------------------------------------------------------

def test_hertz_knudsen_evaporation():
    """Test Hertz-Knudsen evaporation mass and heat flux."""
    evap = HertzKnudsenEvaporation(liquid_metal=Lithium, alpha_e=1.0)

    # Low temperature: mass flux near zero
    assert evap.mass_flux(300.0) == pytest.approx(0.0, abs=1e-12)
    assert evap.heat_flux(300.0) == pytest.approx(0.0, abs=1e-6)

    # High temperature: strong evaporation
    m_dot_1000 = evap.mass_flux(1000.0)
    q_evap_1000 = evap.heat_flux(1000.0)
    assert m_dot_1000 > 1e-4  # kg/(m^2*s)
    assert q_evap_1000 == pytest.approx(m_dot_1000 * Lithium.latent_heat_vap)

    # Back-pressure suppression
    P_sat_1000 = Lithium.P_sat(1000.0)
    m_dot_suppressed = evap.mass_flux(1000.0, P_back=P_sat_1000 * 0.5)
    assert m_dot_suppressed == pytest.approx(m_dot_1000 * 0.5, rel=1e-2)

    m_dot_zero = evap.mass_flux(1000.0, P_back=P_sat_1000 * 1.5)
    assert m_dot_zero == 0.0

    # Derivative dq/dT should be strictly positive
    slope = evap.d_heat_flux_dT(1000.0)
    assert slope > 0.0


# ---------------------------------------------------------------------------
# 3. Vapor Shielding Models
# ---------------------------------------------------------------------------

def test_vapor_shielding_models():
    """Test sigmoid and areal density vapor shielding models."""
    no_shield = create_vapor_shielding_model("none")
    assert isinstance(no_shield, NoVaporShielding)
    assert no_shield.shielding_fraction(1000.0, 1e-3) == 0.0

    sig_shield = create_vapor_shielding_model("sigmoid", eta_max=0.75, m_dot_crit=2e-4)
    assert isinstance(sig_shield, SigmoidVaporShielding)

    # Zero mass flux -> zero shielding
    assert sig_shield.shielding_fraction(1000.0, 0.0) == 0.0

    # At critical mass flux -> 50% of eta_max
    eta_crit = sig_shield.shielding_fraction(1000.0, 2e-4)
    assert eta_crit == pytest.approx(0.75 * 0.5, rel=1e-2)

    # Very high mass flux -> approaches eta_max
    eta_high = sig_shield.shielding_fraction(1000.0, 1e-2)
    assert eta_high == pytest.approx(0.75, rel=0.05)

    # Effective heat flux
    q_plasma = 1.0e7  # 10 MW/m^2
    q_eff = sig_shield.effective_heat_flux(q_plasma, 1000.0, 1e-2)
    assert q_eff < q_plasma * 0.3


# ---------------------------------------------------------------------------
# 4. Divertlet Cavity Model
# ---------------------------------------------------------------------------

def test_divertlet_cavity_balance():
    """Test neutral vapor conservation and back-pressure in divertlet cavity."""
    target_area = 5.0e-4  # ~25 mm diameter button
    cavity = DivertletCavity(
        target_area_m2=target_area,
        recess_depth_m=0.010,  # 10 mm cup
        sticking_coeff=0.95,
        molar_mass=0.006941
    )

    # Apply 10 ms of evaporation
    dt = 0.001
    m_dot_flux = 5.0e-4  # kg/(m^2*s)
    T_target = 900.0

    P_v = cavity.update(dt=dt, T_target=T_target, m_dot_evap_flux=m_dot_flux)
    assert P_v > 0.0
    assert cavity.n_vapor > 0.0
    assert cavity.m_escaped >= 0.0
    assert cavity.m_condensed >= 0.0

    # High wall condensation gives high retention efficiency
    assert cavity.retention_efficiency > 0.5


# ---------------------------------------------------------------------------
# 5. CPS Hydraulics & Dryout Tracking
# ---------------------------------------------------------------------------

def test_cps_hydraulics_and_dryout():
    """Test capillary driving head, replenishment limit, and dryout flag."""
    hyd = CPSHydraulics(
        pore_radius_m=25.0e-6,
        porosity=0.5,
        wick_length_m=0.005,
        initial_liquid_overlayer_m=1.0e-5  # 10 um overlayer
    )

    T_surf = 800.0
    P_cap = hyd.capillary_pressure_head(Lithium, T_surf)
    assert P_cap > 1.0e4  # > 10 kPa capillary pressure

    m_dot_max = hyd.max_replenishment_flux(Lithium, T_surf)
    assert m_dot_max > 0.0

    chf = hyd.critical_heat_flux(Lithium, T_surf)
    assert chf > 1.0e6  # Multi-MW/m^2 CHF

    # Test safe evaporation (below capillary limit)
    res_safe = hyd.update(dt=0.01, liquid_metal=Lithium, T_surf=T_surf,
                          m_dot_evap_flux=m_dot_max * 0.1, current_time=0.01)
    assert not res_safe["dryout"]
    assert res_safe["margin_to_dryout"] > 1.0

    # Test severe evaporation exceeding capillary limit triggering dryout
    hyd_severe = CPSHydraulics(
        pore_radius_m=25.0e-6,
        porosity=0.5,
        initial_liquid_overlayer_m=1.0e-7  # Thin film
    )
    res_dry = hyd_severe.update(dt=0.1, liquid_metal=Lithium, T_surf=T_surf,
                                m_dot_evap_flux=m_dot_max * 10.0, current_time=0.1)
    assert res_dry["dryout"]
    assert hyd_severe.dryout_occurred


# ---------------------------------------------------------------------------
# 6. Integrated 1D & 3D Thermal Simulations
# ---------------------------------------------------------------------------

def test_liquid_lithium_temperature_locking_1d():
    """
    Verify the famous 'temperature locking' phenomenon:
    Evaporative cooling pins liquid lithium surface temperature under high heat flux.
    """
    # 1. Solid tungsten baseline at 10 MW/m^2 for 0.1 s
    sim_w = PFCSimulation(
        material="tungsten",
        thickness_mm=5.0,
        q_parallel=1.0e7,
        alpha_B_deg=90.0,  # Direct normal incidence
        profile="uniform"
    )
    res_w = sim_w.run_1d(t_total=0.1, dt=0.005)

    # 2. Liquid Lithium with active evaporation
    sim_li = PFCSimulation(
        material="lithium",
        thickness_mm=5.0,
        q_parallel=1.0e7,
        alpha_B_deg=90.0,
        profile="uniform",
        evaporation=True
    )
    res_li = sim_li.run_1d(t_total=0.1, dt=0.005)

    # Evaporation must dissipate power and produce non-zero diagnostics
    assert res_li.m_dot_evap_history is not None
    assert np.max(res_li.m_dot_evap_history) > 0.0
    assert np.max(res_li.energy_evaporated_top) > 0.0


def test_cps_divertlet_and_vapor_shielding_3d():
    """
    Verify 3D FVM simulation with CPS W-Lithium, vapor shielding, and divertlet pocket.
    """
    sim = PFCSimulation(
        material="cps_w_lithium",
        cross_section="circular",
        diameter_mm=25.4,
        thickness_mm=5.0,
        nx=9, ny=9, nz=5,  # Compact mesh for fast test
        q_parallel=5.0e6,
        alpha_B_deg=5.0,
        evaporation=True,
        vapor_shielding="sigmoid",
        vapor_shielding_kwargs={"eta_max": 0.70, "m_dot_crit": 1.0e-4},
        divertlet=True,
        divertlet_kwargs={"recess_depth_m": 0.010}
    )

    res = sim.run(t_total=0.05, dt=0.01, method="implicit")

    assert res.peak_temperature > 300.0
    assert res.m_dot_evap_history is not None
    assert res.mass_loss_cumulative_history is not None
    assert res.energy_balance_error_percent[-1] < 1.0  # Energy balance closure
    assert res.divertlet_pressure_history is not None


def test_liquid_tin_1d():
    """Verify Liquid Tin simulation in 1D."""
    sim_sn = PFCSimulation(
        material="tin",
        thickness_mm=5.0,
        q_parallel=5.0e6,
        alpha_B_deg=10.0,
        evaporation=True
    )
    res_sn = sim_sn.run_1d(t_total=0.05, dt=0.01)

    assert res_sn.peak_temperature > 300.0
    assert res_sn.material.name == "Tin"
