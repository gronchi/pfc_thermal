"""
Demonstration of Dynamic Gap Closure and Contact Calibration for DiMES Samples.

Compares:
1. Pure Vacuum Radiation (No contact, h = 0)
2. Constant Contact Conduction (h = 1000 W/m²K)
3. Dynamic Thermal Expansion Gap Closure (cold gap = 75 um, closes mid-discharge)
4. Calibration: Fitting effective h_contact from temperature trace
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from pfc_thermal import (
    PFCSimulation,
    fit_contact_conductance,
    setup_plot_style
)


def main():
    print("=" * 75)
    print(" DiMES Thermal: Dynamic Gap Closure & Contact Conductance Calibration")
    print("=" * 75)

    out_dir = os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Baseline: Pure vacuum radiation
    print("\n1. Simulating Pure Vacuum Radiation (open gap, h=0)...")
    sim_vac = PFCSimulation(
        material="tungsten",
        cross_section="circular",
        diameter_mm=25.4,
        thickness_mm=5.0,
        toroidal_tilt_deg=5.0,
        Te_eV=15.0,
        Jsat=2.0e4,
        jsat_convention="floor_normal",
        alpha_B_deg=2.0,
        h_contact=0.0,
        nx=21, ny=21, nz=15
    )
    res_vac = sim_vac.run(t_total=4.0, dt=0.02)
    print(f"   -> Peak T: {res_vac.peak_temperature:.1f} K")

    # 2. Static Contact Conduction (h = 1000 W/m²K)
    print("\n2. Simulating Static Contact Conduction (h=1000 W/m²K)...")
    sim_static = PFCSimulation(
        material="tungsten",
        cross_section="circular",
        diameter_mm=25.4,
        thickness_mm=5.0,
        toroidal_tilt_deg=5.0,
        Te_eV=15.0,
        Jsat=2.0e4,
        jsat_convention="floor_normal",
        alpha_B_deg=2.0,
        h_contact=1000.0,
        nx=21, ny=21, nz=15
    )
    res_static = sim_static.run(t_total=4.0, dt=0.02)
    print(f"   -> Peak T: {res_static.peak_temperature:.1f} K")

    # 3. Dynamic Thermal Expansion Gap Closure
    # Initial cold clearance gap = 75 microns (0.075 mm)
    # When sample expands ~75 um, it contacts the graphite cup wall!
    print("\n3. Simulating Dynamic Gap Closure (initial gap = 75 um, h_closed = 2000 W/m²K)...")
    sim_gap = PFCSimulation(
        material="tungsten",
        cross_section="circular",
        diameter_mm=25.4,
        thickness_mm=5.0,
        toroidal_tilt_deg=5.0,
        Te_eV=15.0,
        Jsat=2.0e4,
        jsat_convention="floor_normal",
        alpha_B_deg=2.0,
        gap_closure=True,
        initial_gap_radial=7.5e-5,  # 75 microns
        h_contact_closed=2000.0,
        nx=21, ny=21, nz=15
    )
    res_gap = sim_gap.run(t_total=4.0, dt=0.02)
    print(f"   -> Peak T: {res_gap.peak_temperature:.1f} K")
    if res_gap.gap_closed:
        print(f"   -> Gap closed at t = {res_gap.gap_closure_time:.2f} s")

    # 4. Calibration Demonstration
    print("\n4. Running Contact Conductance Calibration Fit on Synthetic Pyrometer Trace...")
    # Sample experimental points from the dynamic gap run
    time_synth = res_gap.time[::5]
    T_synth = res_gap.T_max_surface[::5] + np.random.normal(0, 10.0, len(time_synth))  # add 10 K noise

    fit_res = fit_contact_conductance(
        time_exp=time_synth,
        T_measured=T_synth,
        material="tungsten",
        diameter_mm=25.4,
        thickness_mm=5.0,
        toroidal_tilt_deg=5.0,
        Te_eV=15.0,
        Jsat=2.0e4,
        jsat_convention="floor_normal",
        h_bounds=(0.0, 3000.0),
        sim_kwargs={"nx": 21, "ny": 21, "nz": 15}
    )
    print(f"   -> Calibrated effective h_contact: {fit_res.best_value:.1f} W/(m²*K)")
    print(f"   -> RMS fitting error: {fit_res.rms_error_kelvin:.2f} K")

    # 5. Publication-Quality Multi-Panel Plot
    setup_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel A: Peak surface temperature comparison
    ax_a = axes[0, 0]
    ax_a.plot(res_vac.time, res_vac.T_max_surface, color="#d32f2f", linewidth=2.2, label="Pure Vacuum (h=0)")
    ax_a.plot(res_static.time, res_static.T_max_surface, color="#1976d2", linewidth=2.2, label="Static Conduction (h=1000 W/m²K)")
    ax_a.plot(res_gap.time, res_gap.T_max_surface, color="#388e3c", linewidth=2.5, label="Dynamic Gap Closure (δ₀=75 µm)")
    if res_gap.gap_closed:
        ax_a.axvline(res_gap.gap_closure_time, color="#ff9800", linestyle="--", linewidth=1.8,
                     label=f"Gap Closure (t={res_gap.gap_closure_time:.2f}s)")
    ax_a.axhline(sim_vac.material.melting_point, color="darkred", linestyle=":", linewidth=1.5,
                 label=f"W Melting Point ({sim_vac.material.melting_point:.0f} K)")
    ax_a.set_xlabel("Time [s]")
    ax_a.set_ylabel("Peak Surface Temperature [K]")
    ax_a.set_title("(a) Surface Temperature Evolution", fontweight="bold")
    ax_a.legend(loc="upper left", framealpha=0.9, fontsize=9)
    ax_a.grid(True, linestyle="--", alpha=0.5)

    # Panel B: Dynamic Radial Gap Clearance vs Time
    ax_b = axes[0, 1]
    gap_um = res_gap.gap_radial_history * 1e6
    ax_b.plot(res_gap.time, gap_um, color="#388e3c", linewidth=2.2, label="Radial Gap Clearance δ(t)")
    ax_b.axhline(0.0, color="#d32f2f", linestyle="--", linewidth=1.5, label="Contact Boundary (δ = 0)")
    if res_gap.gap_closed:
        ax_b.axvline(res_gap.gap_closure_time, color="#ff9800", linestyle="--", linewidth=1.8)
        ax_b.scatter([res_gap.gap_closure_time], [0.0], color="#d32f2f", s=80, zorder=5)
    ax_b.set_xlabel("Time [s]")
    ax_b.set_ylabel("Radial Clearance Gap [µm]")
    ax_b.set_title("(b) Dynamic Gap Closure from Thermal Expansion", fontweight="bold")
    ax_b.legend(loc="upper right", framealpha=0.9)
    ax_b.grid(True, linestyle="--", alpha=0.5)

    # Panel C: Effective Side Contact Conductance h_side(t)
    ax_c = axes[1, 0]
    ax_c.plot(res_gap.time, res_gap.h_side_effective_history, color="#7b1fa2", linewidth=2.2,
              label="Effective Side Conductance $h_{side}(t)$")
    ax_c.axhline(1000.0, color="#1976d2", linestyle=":", linewidth=1.5, label="Static Benchmark (h=1000)")
    ax_c.set_xlabel("Time [s]")
    ax_c.set_ylabel("Contact Conductance [W/(m²·K)]")
    ax_c.set_title("(c) Dynamic Contact Transition Activation", fontweight="bold")
    ax_c.legend(loc="upper left", framealpha=0.9)
    ax_c.grid(True, linestyle="--", alpha=0.5)

    # Panel D: Calibration Fit against Synthetic Measurements
    ax_d = axes[1, 1]
    ax_d.scatter(fit_res.time, fit_res.T_measured, color="black", s=25, label="Measured Data (Pyrometer/TC)", zorder=4)
    ax_d.plot(fit_res.time, fit_res.T_fitted, color="#e65100", linewidth=2.2,
              label=f"Calibrated Model (h={fit_res.best_value:.0f} W/m²K, RMS={fit_res.rms_error_kelvin:.1f} K)")
    ax_d.set_xlabel("Time [s]")
    ax_d.set_ylabel("Temperature [K]")
    ax_d.set_title("(d) Experimental Contact Conductance Calibration Fit", fontweight="bold")
    ax_d.legend(loc="upper left", framealpha=0.9)
    ax_d.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    save_path = os.path.join(out_dir, "gap_closure_and_calibration.png")
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"\nSaved visualization to: {save_path}")

    print("=" * 75)
    print(" Dynamic Gap Closure & Calibration Completed Successfully!")
    print("=" * 75)


if __name__ == "__main__":
    main()
