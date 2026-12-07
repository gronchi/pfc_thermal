"""Unit tests for dynamic gap closure, kinetic sheath modeling, and calibration."""

import numpy as np
import pytest

from pfc_thermal import (
    PFCSimulation,
    get_material,
    LangmuirProbeData,
    GapClosureModel,
    fit_contact_conductance,
    PlasmaHeatSource,
)


def test_material_thermal_expansion():
    """Verify thermal expansion coefficients for PFC materials."""
    w = get_material("tungsten")
    graphite = get_material("graphite")
    mo = get_material("molybdenum")

    assert np.isclose(w.alpha_L(300.0), 4.5e-6)
    assert np.isclose(graphite.alpha_L(300.0), 3.0e-6)
    assert np.isclose(mo.alpha_L(300.0), 5.1e-6)

    # Test array evaluation
    temps = np.array([300.0, 1000.0, 2000.0])
    alphas = w.alpha_L(temps)
    assert len(alphas) == 3
    assert np.all(alphas > 0)


def test_kinetic_sheath_and_recombination():
    """Verify Stangeby kinetic sheath calculations, recombination, and SEE."""
    # 1. Standard DIII-D divertor parameters
    probe = LangmuirProbeData(Te_eV=15.0, Ti_Te_ratio=1.0, alpha_B_deg=2.0)
    gamma_fixed = probe.effective_gamma()
    assert np.isclose(gamma_fixed, 7.0)

    # 2. Derive kinetic gamma
    gamma_kinetic_with_rec = probe.compute_sheath_gamma(Te_eV=15.0)
    assert 7.0 < gamma_kinetic_with_rec < 9.0  # Analytical value ~8.25 for deuterium at 15 eV

    # 3. Without recombination potential
    probe_no_rec = LangmuirProbeData(Te_eV=15.0, include_recombination=False)
    gamma_no_rec = probe_no_rec.compute_sheath_gamma(Te_eV=15.0)
    # Recombination is E_rec / Te = 13.6 / 15.0 = 0.907
    assert np.isclose(gamma_kinetic_with_rec - gamma_no_rec, 13.6 / 15.0, atol=1e-3)

    # 4. Secondary electron emission increases gamma
    probe_see = LangmuirProbeData(Te_eV=15.0, secondary_electron_emission=0.3)
    gamma_see = probe_see.compute_sheath_gamma(Te_eV=15.0)
    assert gamma_see > gamma_kinetic_with_rec


def test_gap_closure_model():
    """Verify dynamic gap clearance calculation and Fermi-Dirac conductance transition."""
    gap_mod = GapClosureModel(
        initial_gap_radial=1.0e-4,  # 100 microns
        h_contact_closed=2000.0,
        roughness_scale=1.0e-5,     # 10 microns
        T_ref=300.0
    )
    R0 = 0.0127  # 12.7 mm radius
    alpha_L = 4.5e-6

    # At reference temp (300 K), gap is unchanged
    gap_cold = gap_mod.calculate_gap(T_mean=300.0, R_sample=R0, alpha_L=alpha_L)
    assert np.isclose(gap_cold, 1.0e-4)
    h_cold = gap_mod.effective_h_contact(gap_cold)
    assert h_cold < 1.0  # Practically zero (gap open)

    # At elevated temp (2100 K, delta T = 1800 K)
    # Expansion = 0.0127 * 4.5e-6 * 1800 ~ 1.0287e-4 m (gap closes into transition)
    gap_hot = gap_mod.calculate_gap(T_mean=2100.0, R_sample=R0, alpha_L=alpha_L)
    assert gap_hot < 0.0  # Gap has closed
    h_hot = gap_mod.effective_h_contact(gap_hot)
    assert h_hot > 1000.0  # Conductance strongly activated

    # At 2500 K, gap is deeply closed (-25.7 um)
    gap_very_hot = gap_mod.calculate_gap(T_mean=2500.0, R_sample=R0, alpha_L=alpha_L)
    h_very_hot = gap_mod.effective_h_contact(gap_very_hot)
    assert h_very_hot > 1800.0  # Nears full h_closed (2000 W/m^2K)


def test_simulation_with_dynamic_gap_closure():
    """Verify 3D simulation with gap closure activated."""
    sim = PFCSimulation(
        material="tungsten",
        cross_section="circular",
        diameter_mm=25.4,
        thickness_mm=5.0,
        toroidal_tilt_deg=5.0,
        Te_eV=15.0,
        Jsat=2.0e4,
        jsat_convention="floor_normal",
        gap_closure=True,
        initial_gap_radial=5.0e-5,  # 50 microns (closes quickly)
        h_contact_closed=2000.0,
        nx=15, ny=15, nz=10
    )
    res = sim.run(t_total=2.0, dt=0.04)

    assert res.gap_radial_history is not None
    assert res.h_side_effective_history is not None
    assert len(res.gap_radial_history) == len(res.time)

    # Gap must shrink over time
    assert res.gap_radial_history[-1] < res.gap_radial_history[0]
    # Check if contact occurred
    if res.gap_closed:
        assert res.gap_closure_time is not None
        assert res.gap_closure_time > 0.0


def test_calibration_fit_contact_conductance():
    """Verify calibration fitting of h_contact from synthetic data."""
    # Generate synthetic temperature history with known h_contact = 500 W/m^2K
    known_h = 500.0
    sim_true = PFCSimulation(
        material="tungsten",
        diameter_mm=25.4,
        thickness_mm=5.0,
        toroidal_tilt_deg=5.0,
        Te_eV=15.0,
        Jsat=2.0e4,
        jsat_convention="floor_normal",
        h_contact=known_h,
        nx=15, ny=15, nz=10
    )
    res_true = sim_true.run(t_total=1.0, dt=0.05)
    time_pts = res_true.time[::4]  # subsample
    T_measured = res_true.T_max_surface[::4]

    # Run calibration fit
    fit_res = fit_contact_conductance(
        time_exp=time_pts,
        T_measured=T_measured,
        material="tungsten",
        diameter_mm=25.4,
        thickness_mm=5.0,
        toroidal_tilt_deg=5.0,
        Te_eV=15.0,
        Jsat=2.0e4,
        jsat_convention="floor_normal",
        h_bounds=(100.0, 1500.0),
        sim_kwargs={"nx": 15, "ny": 15, "nz": 10}
    )

    assert np.isclose(fit_res.best_value, known_h, rtol=0.10)
    assert fit_res.rms_error_kelvin < 15.0


def test_supplied_source_is_preserved_and_fit_parameter_cannot_be_overridden():
    p = PlasmaHeatSource(q_parallel=1e9, alpha_B_deg=90.)
    sim = PFCSimulation(plasma_source=p, nx=1, ny=1, nz=1)
    assert sim.plasma is p
    assert not hasattr(sim.plasma, "max_q_perp")
    with pytest.raises(ValueError, match="override"):
        fit_contact_conductance(np.array([0., 1.]), np.array([300., 400.]),
                                sim_kwargs={"h_contact": 1.})
