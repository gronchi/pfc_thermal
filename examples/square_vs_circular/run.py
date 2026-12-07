"""
Example 2: Comparison between Square and Circular Sample Cross-Sections.

Compares the thermal response of:
1. Circular sample (25.4 mm diameter, 5 mm thickness)
2. Square sample (25.4 mm x 25.4 mm, 5 mm thickness)
under identical strike point plasma loads and 10° toroidal tilt.
"""

import os
import matplotlib.pyplot as plt
from pfc_thermal import PFCSimulation, setup_plot_style

def main():
    print("=" * 70)
    print(" Comparing Circular vs Square Sample Geometries")
    print("=" * 70)

    out_dir = os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Circular sample
    sim_circ = PFCSimulation(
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
        nx=25,
        ny=25,
        nz=15
    )
    res_circ = sim_circ.run(t_total=3.0, dt=0.02)

    # 2. Square sample
    sim_sq = PFCSimulation(
        material="tungsten",
        cross_section="square",
        width_mm=25.4,
        length_mm=25.4,
        thickness_mm=5.0,
        toroidal_tilt_deg=5.0,
        Te_eV=15.0,
        Jsat=2.0e4,
        jsat_convention="floor_normal",
        alpha_B_deg=2.0,
        h_contact=0.0,
        nx=25,
        ny=25,
        nz=15
    )
    res_sq = sim_sq.run(t_total=3.0, dt=0.02)

    print(f"Circular Sample: Top Area = {sim_circ.geometry.top_area*1e4:.2f} cm², Peak T = {res_circ.peak_temperature:.1f} K")
    print(f"Square Sample:   Top Area = {sim_sq.geometry.top_area*1e4:.2f} cm², Peak T = {res_sq.peak_temperature:.1f} K")

    # Comparative Plot
    setup_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Panel 1: Peak & Mean surface temperatures
    ax1.plot(res_circ.time, res_circ.T_max_surface, color="#d32f2f", linewidth=2.2, label="Circular Peak T")
    ax1.plot(res_circ.time, res_circ.T_mean_surface, color="#d32f2f", linestyle="--", label="Circular Mean T")
    ax1.plot(res_sq.time, res_sq.T_max_surface, color="#1976d2", linewidth=2.2, label="Square Peak T")
    ax1.plot(res_sq.time, res_sq.T_mean_surface, color="#1976d2", linestyle="--", label="Square Mean T")
    ax1.set_xlabel("Time [s]")
    ax1.set_ylabel("Temperature [K]")
    ax1.set_title("Surface Temperature Evolution")
    ax1.grid(True)
    ax1.legend(framealpha=0.9)

    # Panel 2: Total Energy Input & Radiated
    ax2.plot(res_circ.time, res_circ.energy_in / 1e3, color="#d32f2f", label="Circular Energy In [kJ]")
    ax2.plot(res_sq.time, res_sq.energy_in / 1e3, color="#1976d2", label="Square Energy In [kJ]")
    ax2.plot(res_circ.time, res_circ.energy_radiated_top / 1e3, color="#d32f2f", linestyle=":", label="Circular Radiated [kJ]")
    ax2.plot(res_sq.time, res_sq.energy_radiated_top / 1e3, color="#1976d2", linestyle=":", label="Square Radiated [kJ]")
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Energy [kJ]")
    ax2.set_title("Cumulative Energy Comparison")
    ax2.grid(True)
    ax2.legend(framealpha=0.9)

    fig.suptitle("DiMES Cross-Section Geometry Comparison: Circular vs Square", fontsize=13, fontweight="bold")
    fig.tight_layout()

    out_path = os.path.join(out_dir, "square_vs_circular_comparison.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"Saved comparison figure: {out_path}")
    print("=" * 70)

if __name__ == "__main__":
    main()
