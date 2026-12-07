"""Regression tests for repository bug fixes and 7-button Eich flux reconstruction."""
import json
from pathlib import Path

import numpy as np
import pytest

from pfc_thermal import (
    CPSComposite,
    ExponentialSOLProfile,
    GapClosureModel,
    GaussianProfile,
    Lithium,
    Material,
    PFCSimulation,
    Tungsten,
)
from pfc_thermal.diiid.processing import bevel_check
from pfc_thermal.evaporation import NoEvaporation
from pfc_thermal.vapor_shielding import ArealDensityVaporShielding, create_vapor_shielding_model


def test_solid_material_does_not_activate_evaporation_diagnostics():
    sim = PFCSimulation(material="tungsten", q_parallel=10e6, nx=4, ny=4, nz=4)
    assert sim.boundary.evaporation_model is None
    res_3d = sim.run(t_total=0.05, dt=0.025)
    assert res_3d.energy_evaporated_top is None
    assert res_3d.m_dot_evap_history is None
    assert res_3d.mass_loss_cumulative_history is None

    res_1d = sim.run_1d(t_total=0.05, dt=0.025, nz=4)
    assert res_1d.energy_evaporated_top is None
    assert res_1d.m_dot_evap_history is None


def test_explicit_no_evaporation_model_stays_inactive():
    sim = PFCSimulation(material="tungsten", evaporation=NoEvaporation(), nx=4, ny=4, nz=4)
    assert sim.boundary.evaporation_model is None


def test_divertlet_kwargs_override_molar_mass_and_area():
    sim = PFCSimulation(
        material="cps_w_li",
        q_parallel=10e6,
        nx=4,
        ny=4,
        nz=4,
        divertlet=True,
        divertlet_kwargs={"molar_mass": 0.007, "target_area_m2": 2.0e-4},
    )
    assert sim.boundary.divertlet_cavity is not None
    assert sim.boundary.divertlet_cavity.molar_mass == pytest.approx(0.007)
    assert sim.boundary.divertlet_cavity.target_area_m2 == pytest.approx(2.0e-4)


def test_cps_composite_supports_callable_thermal_expansion():
    mat = Material(
        name="W_callable_alpha",
        density=19300.0,
        thermal_conductivity=140.0,
        specific_heat=135.0,
        emissivity=0.3,
        thermal_expansion=lambda T: 4.5e-6 + 1e-10 * (T - 300.0),
        melting_point=3695.0,
    )
    cps = CPSComposite(matrix=mat, liquid=Lithium, porosity=0.4)
    val = cps.alpha_L(500.0)
    expected = 0.6 * mat.alpha_L(500.0) + 0.4 * Lithium.alpha_L(500.0)
    assert val == pytest.approx(expected)


def test_thermal_system_clears_cavity_dt_on_error():
    from pfc_thermal.solver_3d import Solver3D

    sim = PFCSimulation(
        material="cps_w_li",
        q_parallel=10e6,
        nx=3,
        ny=3,
        nz=3,
        divertlet=True,
        divertlet_kwargs={"quasi_steady": False},
    )
    solver = Solver3D(sim.geometry, sim.material, sim.plasma, sim.profile, sim.boundary)
    system = solver.system
    system.initialize(400.0)
    with pytest.raises(Exception):
        # Force an invalid NaN temperature to trigger an exception inside implicit_step.
        system.implicit_step(np.full(system.size, np.nan), 0.01, np.zeros(len(system.areas)))
    assert system._cavity_dt is None


def test_areal_density_factory_preserves_default_eta_max():
    model = create_vapor_shielding_model("areal_density")
    assert isinstance(model, ArealDensityVaporShielding)
    assert model.eta_max == pytest.approx(0.80)
    custom = create_vapor_shielding_model("areal_density", eta_max=0.65)
    assert custom.eta_max == pytest.approx(0.65)


def test_bevel_check_handles_zero_helicity():
    with pytest.warns(UserWarning, match="undefined"):
        res = bevel_check(0, +1, 15.0)
    assert res["status"] == "unknown"
    assert res["effective_tilt_deg"] == pytest.approx(15.0)


def test_gap_closure_and_profile_validation():
    with pytest.raises(ValueError):
        GapClosureModel(roughness_scale=0.0)
    with pytest.raises(ValueError):
        GapClosureModel(roughness_scale=-1e-5)
    with pytest.raises(ValueError):
        ExponentialSOLProfile(lambda_q=0.0)
    with pytest.raises(ValueError):
        ExponentialSOLProfile(lambda_q=0.01, lambda_pfr=-0.005)
    with pytest.raises(ValueError):
        GaussianProfile(sigma=0.0)


def test_dimes_7_buttons_eich_profile_reaches_reference_flux():
    from pfc_thermal.dimes_head import compute_multi_button_flux, hexagonal_button_layout

    # Physically signed EFIT field for Ip > 0, Bt < 0 at the lower outer divertor leg (BZ < 0).
    snapshot = {
        "shot": 187181,
        "target_time_ms": 3400.0,
        "dimes": {"R_m": 1.486, "Z_m": -1.249},
        "load": {"q_parallel_W_m2": 25.152768e6, "source_probes": "S-1"},
        "probe_window": [
            {"probe": "S-1", "R_m": 1.475, "Z_m": -1.249, "q_parallel_W_m2": 65.0e6},
            {"probe": "S-3", "R_m": 1.486, "Z_m": -1.249, "q_parallel_W_m2": 40.0e6},
            {"probe": "S-5", "R_m": 1.505, "Z_m": -1.249, "q_parallel_W_m2": 18.0e6},
        ],
        "field": {
            "alpha_B_deg": 1.7848,
            "B_R_phi_Z_T": [0.042665, -2.405485, -0.074967],
            "helicity": -1,
        },
        "outer_strike_point": {"R_m": 1.469385, "Z_m": -1.244778, "radius_offset_m": -0.016615},
    }
    buttons = hexagonal_button_layout(pitch_mm=10.92, tilted=(1, 2, 3, 4), flow_sign=-1)
    data = compute_multi_button_flux(snapshot, buttons, resolution=80, profile_mode="eich")
    summary = data["summary"]
    assert 10.0 < summary["angled_top_max_q_perp_MW_m2"] < 30.0
    assert summary["sidewall_max_q_perp_MW_m2"] > 0.0
    # Innermost angled button (W4 / S6) receives higher flux than outer button 1.
    btn4 = summary["buttons"][4]
    btn1 = summary["buttons"][1]
    assert btn4["top_q_perp_max_MW_m2"] > btn1["top_q_perp_max_MW_m2"]
