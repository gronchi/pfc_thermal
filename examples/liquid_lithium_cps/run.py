"""Liquid Lithium CPS divertor: evaporation, vapor shielding, and divertlet cavity physics.

Edit the configuration constants below and run directly:
    python -m examples.liquid_lithium_cps.run
"""
from pathlib import Path
import numpy as np

from pfc_thermal import PFCSimulation
from pfc_thermal.visualization import plot_evaporation_history, plot_sample_history

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
OUTDIR = Path(__file__).resolve().parent / "output"
DIAMETER_MM = 25.4
THICKNESS_MM = 5.0

# Case 1 (1D normal-incidence comparison: Solid W vs. Liquid Li)
T_INITIAL_K = 500.0    # Above Li melting point (453.65 K) so Li starts liquid
Q_1D_W_M2 = 1.0e7      # 10 MW/m^2
DURATION_1D_S = 0.2
DT_1D = 0.005

# Case 2 (3D CPS W-Li target in recessed divertlet cavity with vapor shielding)
NX, NY, NZ = 15, 15, 8
Q_CPS_PARALLEL_W_M2 = 1.2e7  # 12 MW/m^2
ALPHA_B_CPS_DEG = 5.0
DURATION_CPS_S = 0.2
DT_CPS = 0.01


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 2. Case 1: 1D Solid Tungsten vs. Pure Liquid Lithium (10 MW/m^2 normal)
    # -----------------------------------------------------------------------
    sim_w = PFCSimulation(
        material="tungsten",
        cross_section="circular",
        diameter_mm=DIAMETER_MM,
        thickness_mm=THICKNESS_MM,
        q_parallel=Q_1D_W_M2,
        alpha_B_deg=90.0,
        toroidal_tilt_deg=0.0,
        profile="uniform",
    )
    res_w = sim_w.run_1d(t_total=DURATION_1D_S, dt=DT_1D, T_initial=T_INITIAL_K)
    print(f"Solid Tungsten peak surface T:  {res_w.peak_temperature:.1f} K ({res_w.peak_temperature - 273.15:.1f} °C)")

    sim_li = PFCSimulation(
        material="lithium",
        cross_section="circular",
        diameter_mm=DIAMETER_MM,
        thickness_mm=THICKNESS_MM,
        q_parallel=Q_1D_W_M2,
        alpha_B_deg=90.0,
        toroidal_tilt_deg=0.0,
        profile="uniform",
        evaporation=True,
    )
    res_li = sim_li.run_1d(t_total=DURATION_1D_S, dt=DT_1D, T_initial=T_INITIAL_K)
    print(f"Liquid Lithium peak surface T:  {res_li.peak_temperature:.1f} K ({res_li.peak_temperature - 273.15:.1f} °C)")
    print(f"Evaporated Li mass per area:    {res_li.mass_loss_cumulative_history[-1] * 1e3:.3g} g/m²")
    print(f"Peak evaporation mass flux:     {np.max(res_li.m_dot_evap_history):.3g} kg/(m² s)")

    # -----------------------------------------------------------------------
    # 3. Case 2: 3D CPS Tungsten-Lithium Target + Divertlet & Vapor Shielding
    # -----------------------------------------------------------------------
    sim_cps = PFCSimulation(
        material="cps_w_lithium",
        cross_section="circular",
        diameter_mm=DIAMETER_MM,
        thickness_mm=THICKNESS_MM,
        nx=NX,
        ny=NY,
        nz=NZ,
        q_parallel=Q_CPS_PARALLEL_W_M2,
        alpha_B_deg=ALPHA_B_CPS_DEG,
        evaporation=True,
        vapor_shielding="sigmoid",
        vapor_shielding_kwargs={"eta_max": 0.75, "m_dot_crit": 2.0e-4},
        divertlet=True,
        divertlet_kwargs={"recess_depth_m": 0.010, "T_wall": 450.0},
    )
    res_cps = sim_cps.run(t_total=DURATION_CPS_S, dt=DT_CPS, T_initial=T_INITIAL_K, method="implicit")
    print(f"CPS W-Li peak surface T:        {res_cps.peak_temperature:.1f} K")
    print(f"Energy balance error:           {res_cps.energy_balance_error_percent[-1]:.4f} %")
    if res_cps.divertlet_pressure_history is not None:
        print(f"Peak divertlet cavity pressure: {np.max(res_cps.divertlet_pressure_history):.2f} Pa")
    if res_cps.vapor_shielding_history is not None:
        print(f"Peak vapor shielding:           {np.max(res_cps.vapor_shielding_history) * 100:.1f} %")
    print(f"Capillary dryout occurred:      {res_cps.dryout_occurred}")

    # -----------------------------------------------------------------------
    # 4. Visualize (1D Comparison + Evaporation Evolution Plots)
    # -----------------------------------------------------------------------
    plot_sample_history(
        res_w.time,
        {"Solid Tungsten": res_w.T_surface, "Liquid Lithium (evap)": res_li.T_surface},
        quantity="temperature",
        title="1D normal-incidence comparison (10 MW/m²): Solid W vs. Liquid Li",
        save_path=OUTDIR / "w_vs_li_temperature.png",
    )
    plot_evaporation_history(
        res_li,
        title="1D Liquid Lithium evaporation evolution (10 MW/m² normal)",
        save_path=OUTDIR / "lithium_evaporation_evolution.png",
    )
    plot_evaporation_history(
        res_cps,
        title="3D CPS W-Li evaporation, vapor shielding & divertlet cavity evolution",
        save_path=OUTDIR / "cps_evaporation_evolution.png",
    )
    print(f"Plots saved to: {OUTDIR.resolve()}")


if __name__ == "__main__":
    main()
