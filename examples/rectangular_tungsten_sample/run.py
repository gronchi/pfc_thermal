"""
Example: 3D Thermal Modeling of a 1.18 cm x 1.18 cm Rectangular Tungsten Sample on DiMES.

Parameters:
- Geometry: Rectangular/Square cross-section (1.18 cm x 1.18 cm, 5 mm thickness)
- Centered at: (x, y) = (0, 0)
- Material: Tungsten (W) with 3695 K melting point
- Divertor field grazing angle: alpha_B = 2.0°
- Toroidal tilt angle: alpha_tilt = 5.0° (into toroidal field)
- Heat flux: Langmuir probe Te = 15 eV, Jsat = 2.0 A/cm² -> q_perp ≈ 7.33 MW/m² (floor-normal Jsat; the load is not capped)
- Boundary conditions: Vacuum radiation + graphite enclosure exchange and contact conduction
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from pfc_thermal import (
    PFCSimulation,
    setup_plot_style
)


def main():
    print("=" * 75)
    print(" DiMES Simulation: 1.18 cm x 1.18 cm Rectangular Tungsten Sample")
    print("=" * 75)

    out_dir = os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(out_dir, exist_ok=True)

    # Dimensions in meters
    width_m = 0.0118   # 1.18 cm (radial X)
    length_m = 0.0118  # 1.18 cm (toroidal Y)
    thickness_m = 0.005 # 5.0 mm depth
    top_area_cm2 = (width_m * 100.0) * (length_m * 100.0)

    print(f"Sample Dimensions: {width_m*1e3:.2f} mm x {length_m*1e3:.2f} mm x {thickness_m*1e3:.2f} mm")
    print(f"Surface Area:      {top_area_cm2:.4f} cm² ({width_m*length_m:.6e} m²)")
    print("Toroidal Tilt:     5.0° into magnetic field")
    print("Field Pitch Angle: 2.0° (effective incidence: 7.0°)")

    # -------------------------------------------------------------------------
    # Scenario A: Pure Vacuum Radiation (h_contact = 0)
    # -------------------------------------------------------------------------
    print("\n--- Running Scenario A: Pure Vacuum Radiation (h=0) ---")
    sim_vac = PFCSimulation(
        material="tungsten",
        cross_section="rectangular",
        width_mm=width_m * 1e3,
        length_mm=length_m * 1e3,
        thickness_mm=thickness_m * 1e3,
        toroidal_tilt_deg=5.0,
        Te_eV=15.0,
        Jsat=2.0e4,          # 2.0 A/cm²
        jsat_convention="floor_normal",
        alpha_B_deg=2.0,
        h_contact=0.0,
        nx=25, ny=25, nz=20
    )
    print(sim_vac.summary())
    res_vac = sim_vac.run(t_total=4.0, dt=0.02)
    print(f"-> Peak Surface Temperature: {res_vac.peak_temperature:.1f} K")
    print(f"-> Margin to Melting ({sim_vac.material.melting_point:.0f} K): "
          f"{sim_vac.material.melting_point - res_vac.peak_temperature:.1f} K")

    # -------------------------------------------------------------------------
    # Scenario B: Moderate Graphite Contact Conduction (h = 1000 W/m²K)
    # -------------------------------------------------------------------------
    print("\n--- Running Scenario B: With Graphite Contact (h=1000 W/m²K) ---")
    sim_cond = PFCSimulation(
        material="tungsten",
        cross_section="rectangular",
        width_mm=width_m * 1e3,
        length_mm=length_m * 1e3,
        thickness_mm=thickness_m * 1e3,
        toroidal_tilt_deg=5.0,
        Te_eV=15.0,
        Jsat=2.0e4,
        jsat_convention="floor_normal",
        alpha_B_deg=2.0,
        h_contact=1000.0,
        nx=25, ny=25, nz=20
    )
    res_cond = sim_cond.run(t_total=4.0, dt=0.02)
    print(f"-> Peak Surface Temperature: {res_cond.peak_temperature:.1f} K")
    print(f"-> Conductive Cooling Delta T: {res_cond.peak_temperature - res_vac.peak_temperature:.1f} K")

    # -------------------------------------------------------------------------
    # Scenario C: Dynamic Thermal Gap Closure (initial gap = 50 µm)
    # -------------------------------------------------------------------------
    print("\n--- Running Scenario C: Dynamic Gap Closure (delta_0 = 50 µm) ---")
    sim_gap = PFCSimulation(
        material="tungsten",
        cross_section="rectangular",
        width_mm=width_m * 1e3,
        length_mm=length_m * 1e3,
        thickness_mm=thickness_m * 1e3,
        toroidal_tilt_deg=5.0,
        Te_eV=15.0,
        Jsat=2.0e4,
        jsat_convention="floor_normal",
        alpha_B_deg=2.0,
        gap_closure=True,
        initial_gap_radial=5.0e-5,  # 50 µm cold clearance
        h_contact_closed=2000.0,
        nx=25, ny=25, nz=20
    )
    res_gap = sim_gap.run(t_total=4.0, dt=0.02)
    print(f"-> Peak Surface Temperature: {res_gap.peak_temperature:.1f} K")
    if res_gap.gap_closed:
        print(f"-> Gap closed into graphite sidewall at t = {res_gap.gap_closure_time:.2f} s")

    # -------------------------------------------------------------------------
    # Generate 4-Panel Publication-Quality Dashboard
    # -------------------------------------------------------------------------
    setup_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel 1: Temperature Histories Comparison
    ax1 = axes[0, 0]
    ax1.plot(res_vac.time, res_vac.T_max_surface, color="#d32f2f", linewidth=2.2, label="Pure Vacuum Radiation (h=0)")
    ax1.plot(res_gap.time, res_gap.T_max_surface, color="#388e3c", linewidth=2.2, label="Dynamic Gap Closure (δ₀=50 µm)")
    ax1.plot(res_cond.time, res_cond.T_max_surface, color="#1976d2", linewidth=2.2, label="Graphite Contact (h=1000 W/m²K)")
    ax1.plot(res_vac.time, res_vac.T_bottom_center, color="#d32f2f", linestyle="--", linewidth=1.5, label="Bottom Center (Vacuum)")
    ax1.plot(res_cond.time, res_cond.T_bottom_center, color="#1976d2", linestyle="--", linewidth=1.5, label="Bottom Center (h=1000)")
    ax1.axhline(sim_vac.material.melting_point, color="darkred", linestyle=":", linewidth=1.8,
                label=f"Tungsten Melting Point ({sim_vac.material.melting_point:.0f} K)")
    if res_gap.gap_closed:
        ax1.axvline(res_gap.gap_closure_time, color="#ff9800", linestyle="-.", linewidth=1.5,
                    label=f"Gap Closure (t={res_gap.gap_closure_time:.2f}s)")
    ax1.set_xlabel("Time [s]")
    ax1.set_ylabel("Temperature [K]")
    ax1.set_title("(a) Thermal Evolution: 1.18 cm x 1.18 cm Tungsten Sample", fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Panel 2: 2D Surface Temperature Heatmap at t = 4.0 s (Pure Vacuum)
    ax2 = axes[0, 1]
    X_mm = sim_vac.geometry.X * 1e3
    Y_mm = sim_vac.geometry.Y * 1e3
    T_surf_final = res_vac.snapshots_surface[-1]

    im = ax2.pcolormesh(X_mm, Y_mm, T_surf_final, cmap="inferno", shading="auto")
    cbar = plt.colorbar(im, ax=ax2)
    cbar.set_label("Surface Temperature [K]")
    ax2.set_xlabel("Radial Coordinate X [mm]")
    ax2.set_ylabel("Toroidal Coordinate Y [mm]")
    ax2.set_title(f"(b) Surface Temperature Map at t = 4.0 s (Peak = {res_vac.peak_temperature:.1f} K)", fontweight="bold")
    ax2.set_aspect("equal")

    # Draw rectangular boundary outline
    half_w = width_m * 1e3 / 2.0
    half_l = length_m * 1e3 / 2.0
    ax2.plot([-half_w, half_w, half_w, -half_w, -half_w],
             [-half_l, -half_l, half_l, half_l, -half_l],
             color="white", linestyle="-", linewidth=1.8, label="Sample Boundary (1.18 cm x 1.18 cm)")
    ax2.legend(loc="upper right", fontsize=8)

    # Panel 3: 1D Depth Temperature Profiles at Multiple Times
    ax3 = axes[1, 0]
    z_mm = sim_vac.geometry.z * 1e3
    sample_times = [0.5, 1.0, 2.0, 3.0, 4.0]
    colors_depth = plt.cm.viridis(np.linspace(0.1, 0.9, len(sample_times)))

    mid_i = sim_vac.geometry.nx // 2
    mid_j = sim_vac.geometry.ny // 2

    for t_target, col in zip(sample_times, colors_depth):
        # Find closest snapshot
        time_diffs = [abs(st - t_target) for st in res_vac.snapshot_times]
        snap_idx = int(np.argmin(time_diffs))
        snap_t = res_vac.snapshot_times[snap_idx]
        T_3d = res_vac.snapshots_3d[snap_idx]
        T_profile_z = T_3d[mid_i, mid_j, :]
        ax3.plot(z_mm, T_profile_z, color=col, linewidth=2.0, label=f"t = {snap_t:.1f} s")

    ax3.set_xlabel("Depth z into Sample [mm] (0 = Plasma surface)")
    ax3.set_ylabel("Temperature [K]")
    ax3.set_title("(c) Temperature Gradient Through Sample Depth (z = 0 to 5 mm)", fontweight="bold")
    ax3.legend(loc="lower left", fontsize=8.5)
    ax3.grid(True, linestyle="--", alpha=0.5)

    # Panel 4: Energy Partition Balance (Joules)
    ax4 = axes[1, 1]
    time = res_vac.time
    E_in_kJ = res_vac.energy_in / 1e3
    E_rad_kJ = res_vac.energy_radiated_top / 1e3
    E_graph_kJ = res_vac.energy_lost_graphite / 1e3
    E_int_kJ = res_vac.energy_internal_change / 1e3

    ax4.plot(time, E_in_kJ, color="black", linewidth=2.2, label="Plasma Energy In")
    ax4.plot(time, E_int_kJ, color="#f57c00", linewidth=2.0, label="Internal Energy Stored (ΔU)")
    ax4.plot(time, E_rad_kJ, color="#d32f2f", linewidth=2.0, label="Radiated to Vessel Wall")
    ax4.plot(time, E_graph_kJ, color="#7b1fa2", linewidth=2.0, label="Radiated to Graphite Pocket")
    ax4.set_xlabel("Time [s]")
    ax4.set_ylabel("Cumulative Energy [kJ]")
    ax4.set_title(f"(d) Energy Partition (Closure Error < {np.max(np.abs(res_vac.energy_balance_error_percent)):.3f}%)", fontweight="bold")
    ax4.legend(loc="upper left", fontsize=8.5)
    ax4.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plot_path = os.path.join(out_dir, "rectangular_tungsten_118x118mm.png")
    fig.savefig(plot_path, dpi=300)
    plt.close(fig)
    print(f"\nSaved dashboard plot to: {plot_path}")

    print("=" * 75)
    print(" Rectangular Tungsten Sample Simulation Completed Successfully!")
    print("=" * 75)


if __name__ == "__main__":
    main()
