"""
Example 4: Heat Loss Mechanism Sensitivity: Pure Radiation vs Graphite Conduction.

Models the transition from:
- Pure radiative heat loss in vacuum to surrounding graphite (h_contact = 0)
- Moderate contact conduction (h_contact = 250 W/m^2*K)
- Tight mechanical contact (h_contact = 1000 W/m^2*K)
- Clamped / bonded graphite contact (h_contact = 3000 W/m^2*K)
"""

import os
import matplotlib.pyplot as plt
from pfc_thermal import PFCSimulation, setup_plot_style

def main():
    print("=" * 70)
    print(" Running Graphite Conduction Sensitivity Study")
    print("=" * 70)

    out_dir = os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(out_dir, exist_ok=True)

    h_values = [0.0, 250.0, 1000.0, 3000.0]
    results = {}

    for h in h_values:
        label = "Pure Radiation (h=0)" if h == 0.0 else f"Radiation + Conduction (h={h:.0f} W/m²K)"
        print(f"Simulating: {label}...")
        sim = PFCSimulation(
            material="tungsten",
            cross_section="circular",
            diameter_mm=25.4,
            thickness_mm=5.0,
            toroidal_tilt_deg=5.0,
            Te_eV=15.0,
            Jsat=2.0e4,
            jsat_convention="floor_normal",
            alpha_B_deg=2.0,
            h_contact=h,
            nx=21,
            ny=21,
            nz=15
        )
        res = sim.run(t_total=4.0, dt=0.02)
        results[label] = res
        print(f"  -> Peak Surface T: {res.peak_temperature:.1f} K | Energy to Graphite: {res.energy_lost_graphite[-1]/1e3:.2f} kJ")

    # Plot Comparison
    setup_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    colors = ["#d32f2f", "#f57c00", "#388e3c", "#1976d2"]

    for (label, res), color in zip(results.items(), colors):
        ax1.plot(res.time, res.T_max_surface, color=color, linewidth=2.0, label=label)
        ax2.plot(res.time, res.energy_lost_graphite / 1e3, color=color, linewidth=2.0, label=label)

    # Panel 1: Temperature history
    ax1.set_xlabel("Time [s]")
    ax1.set_ylabel("Peak Surface Temperature [K]")
    ax1.set_title("Peak Surface Temperature vs Contact Conductance")
    ax1.grid(True)
    ax1.legend(loc="upper left", framealpha=0.9)

    # Panel 2: Heat dissipation to graphite
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Energy Dissipated to Graphite Holder [kJ]")
    ax2.set_title("Cumulative Heat Loss to Surrounding Graphite")
    ax2.grid(True)
    ax2.legend(loc="upper left", framealpha=0.9)

    fig.suptitle("Effect of Thermal Contact Conduction to Graphite Holder on DiMES Sample Cooling",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()

    out_path = os.path.join(out_dir, "graphite_conduction_sensitivity.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"\nSaved conduction sensitivity figure: {out_path}")
    print("=" * 70)

if __name__ == "__main__":
    main()
