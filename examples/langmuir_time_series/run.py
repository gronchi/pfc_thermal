"""
Example 5: Time-Dependent Langmuir Probe Discharge Data and I/O.

Demonstrates:
1. Generating/Reading realistic Langmuir probe time series (Te(t), Jsat(t))
2. Automatic computation of time-varying parallel heat flux q_parallel(t)
3. Running 3D thermal simulation with dynamic plasma loads
4. Exporting simulation results to CSV and NumPy NPZ archives
5. Plotting coupled plasma signals and material thermal response
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pfc_thermal import (
    PFCSimulation,
    load_langmuir_time_series,
    export_results_to_csv,
    export_results_to_npz,
    setup_plot_style
)

def create_sample_langmuir_csv(filepath: str):
    """
    Generate a realistic 10-second tokamak discharge dataset with:
    1. Ramp up: 0.0 -> 0.5 s
    2. Flattop plasma exposure: 0.5 -> 3.5 s (with small fluctuations and ELMs)
    3. Ramp down / extinction: 3.5 -> 4.0 s
    4. Post-discharge cool-down: 4.0 -> 10.0 s (Te = 0, Jsat = 0, q = 0)
    """
    t = np.linspace(0.0, 10.0, 501)  # 20 ms sampling
    Te = np.zeros_like(t)
    Jsat = np.zeros_like(t)

    for i, ti in enumerate(t):
        if ti < 0.5:
            frac = ti / 0.5
            Te[i] = 5.0 + 10.0 * frac
            Jsat[i] = 5e3 + 1.5e4 * frac
        elif ti <= 3.5:
            # Flattop with small turbulent variations
            fluct = 1.0 + 0.04 * np.sin(2.0 * np.pi * 5.0 * ti)
            Te[i] = 15.0 * fluct
            Jsat[i] = 2.0e4 * fluct
        elif ti <= 4.0:
            frac = (4.0 - ti) / 0.5
            Te[i] = 15.0 * max(0.0, frac)
            Jsat[i] = 2.0e4 * max(0.0, frac)
        else:
            # Post-discharge cool-down phase
            Te[i] = 0.0
            Jsat[i] = 0.0

    # Add 3 ELM burst spikes between 2.0 and 2.5 s
    elm_times = [2.1, 2.25, 2.4]
    for te_elm in elm_times:
        mask = np.abs(t - te_elm) < 0.02
        Te[mask] *= 1.15
        Jsat[mask] *= 1.15

    df = pd.DataFrame({
        "time_s": t,
        "Te_eV": Te,
        "Jsat_A_m2": Jsat
    })
    df.to_csv(filepath, index=False)
    print(f"Created sample Langmuir probe CSV: {filepath}")


def main():
    print("=" * 70)
    print(" Running Langmuir Probe Heating & Cool-Down Simulation")
    print("=" * 70)

    out_dir = os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(out_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, "dimes_discharge_langmuir_data.csv")
    create_sample_langmuir_csv(csv_path)

    # Load plasma source directly from CSV
    plasma_source = load_langmuir_time_series(
        csv_path=csv_path,
        gamma=7.0,
        alpha_B_deg=2.0,
        jsat_convention="floor_normal",  # synthetic Jsat per unit floor area
    )

    # 1. Setup simulation: Pure Vacuum Cooling (h = 0)
    print("\n1. Simulating Pure Vacuum Radiation (Heating 0-4s -> Cooling 4-10s)...")
    sim_vac = PFCSimulation(
        material="tungsten",
        cross_section="circular",
        diameter_mm=25.4,
        thickness_mm=5.0,
        toroidal_tilt_deg=5.0,
        plasma_source=plasma_source,
        profile="uniform",
        h_contact=0.0,
        nx=21,
        ny=21,
        nz=15
    )
    result_vac = sim_vac.run(t_total=10.0, dt=0.02)
    print(f"   -> Peak Heating Temperature: {result_vac.peak_temperature:.1f} K (at t ~ 3.5 s)")
    print(f"   -> Cooled Temperature at t=10s: {result_vac.T_max_surface[-1]:.1f} K")

    # 2. Setup simulation: Graphite Contact Conduction (h = 1000 W/m²K)
    print("\n2. Simulating Graphite Contact Conduction (h = 1000 W/m²K)...")
    plasma_source_cond = load_langmuir_time_series(
        csv_path=csv_path,
        gamma=7.0,
        alpha_B_deg=2.0,
        jsat_convention="floor_normal",  # synthetic Jsat per unit floor area
    )
    sim_cond = PFCSimulation(
        material="tungsten",
        cross_section="circular",
        diameter_mm=25.4,
        thickness_mm=5.0,
        toroidal_tilt_deg=5.0,
        plasma_source=plasma_source_cond,
        profile="uniform",
        h_contact=1000.0,
        nx=21,
        ny=21,
        nz=15
    )
    result_cond = sim_cond.run(t_total=10.0, dt=0.02)
    print(f"   -> Peak Heating Temperature: {result_cond.peak_temperature:.1f} K")
    print(f"   -> Cooled Temperature at t=10s: {result_cond.T_max_surface[-1]:.1f} K")

    # Export results
    csv_out = os.path.join(out_dir, "simulation_results.csv")
    npz_out = os.path.join(out_dir, "simulation_snapshots.npz")
    export_results_to_csv(result_vac, csv_out)
    export_results_to_npz(result_vac, npz_out)

    # Plot coupled Langmuir Probe signals + Thermal Response (Heating & Cool-down)
    setup_plot_style()
    df_probe = pd.read_csv(csv_path)
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 9), sharex=True)

    # Shaded phases across all subplots
    for ax in (ax1, ax2, ax3):
        ax.axvspan(0.0, 4.0, color="#ffebee", alpha=0.45, label="Plasma Heating Phase" if ax == ax1 else "")
        ax.axvspan(4.0, 10.0, color="#e3f2fd", alpha=0.45, label="Cool-Down Phase (Post-Plasma)" if ax == ax1 else "")
        ax.axvline(4.0, color="#d32f2f", linestyle="--", linewidth=1.4)

    # Panel A: Langmuir Te and Jsat
    ax1.plot(df_probe["time_s"], df_probe["Te_eV"], color="#7b1fa2", linewidth=2.0, label="Te [eV]")
    ax1.set_ylabel("Te [eV]", color="#7b1fa2")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1_twin = ax1.twinx()
    ax1_twin.plot(df_probe["time_s"], df_probe["Jsat_A_m2"] / 1e4, color="#00897b", linewidth=2.0, linestyle="--", label="Jsat [A/cm²]")
    ax1_twin.set_ylabel("Jsat [A/cm²]", color="#00897b")
    ax1.set_title("A. Langmuir Probe Measurements (Active Pulse: 0-4 s, Post-Discharge: 4-10 s)", fontweight="bold")
    ax1.legend(loc="upper left", framealpha=0.9, fontsize=8.5)

    # Panel B: Parallel & Incident Heat Flux
    q_perp_MW = result_vac.q_plasma_history / 1e6
    ax2.plot(result_vac.time, q_perp_MW, color="#f57c00", linewidth=2.0, label="Incident q_perp on Tilted Sample (5° tilt)")
    ax2.set_ylabel("Heat Flux [MW/m²]")
    ax2.set_title("B. Projected Surface Heat Flux (Heating to ~7.3 MW/m², Terminating at t = 4 s)", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right", framealpha=0.9)

    # Panel C: Material Temperature Response (Heating & Cool-down)
    ax3.plot(result_vac.time, result_vac.T_max_surface, color="#d32f2f", linewidth=2.2, label="Peak Surface T (Pure Vacuum Cooling)")
    ax3.plot(result_vac.time, result_vac.T_bottom_center, color="#d32f2f", linestyle=":", linewidth=1.8, label="Bottom Center T (Pure Vacuum)")
    ax3.plot(result_cond.time, result_cond.T_max_surface, color="#1976d2", linewidth=2.2, label="Peak Surface T (Graphite Contact, h=1000 W/m²K)")
    ax3.plot(result_cond.time, result_cond.T_bottom_center, color="#1976d2", linestyle=":", linewidth=1.8, label="Bottom Center T (Graphite Contact)")
    ax3.axhline(sim_vac.material.melting_point, color="#b71c1c", linestyle="-.", linewidth=1.5,
                label=f"Tungsten Melt Limit ({sim_vac.material.melting_point:.0f} K)")
    ax3.set_xlabel("Time [s]", fontweight="bold")
    ax3.set_ylabel("Temperature [K]", fontweight="bold")
    ax3.set_title("C. Sample Heating Evolution and Post-Discharge Cool-Down", fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.5)
    ax3.legend(loc="upper right", framealpha=0.9, fontsize=8.5)

    fig.tight_layout()
    fig_path = os.path.join(out_dir, "langmuir_coupled_thermal_evolution.png")
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    print(f"\nSaved coupled discharge figure: {fig_path}")

    print("=" * 70)


if __name__ == "__main__":
    main()
