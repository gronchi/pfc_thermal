"""
Example 3: Spatial Heat Flux Profiles across DiMES Sample (Radial X direction).

Compares:
1. Uniform / Homogeneous heat flux
2. Gaussian strike point profile (sigma = 6 mm)
3. Exponential Scrape-Off Layer (SOL) decay (lambda_q = 6 mm)
4. Eich profile (lambda_q = 6 mm, S = 2 mm)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from pfc_thermal import PFCSimulation, setup_plot_style

def main():
    print("=" * 70)
    print(" Running Heat Flux Profile Comparison (Homogeneous vs Non-Uniform)")
    print("=" * 70)

    out_dir = os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(out_dir, exist_ok=True)

    profiles = {
        "Uniform (Homogeneous)": ("uniform", {}),
        "Gaussian (Strike Point)": ("gaussian", {"sigma": 0.006, "x_peak": 0.0}),
        "Exponential SOL": ("sol_exponential", {"lambda_q": 0.006, "x_sep": 0.0}),
        "Eich Divertor Profile": ("eich", {"lambda_q": 0.006, "S": 0.002, "x_sep": 0.0}),
    }

    results = {}

    for name, (p_type, p_kwargs) in profiles.items():
        print(f"\nSimulating: {name}...")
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
            profile=p_type,
            profile_kwargs=p_kwargs,
            nx=31,
            ny=31,
            nz=15
        )
        res = sim.run(t_total=3.0, dt=0.02)
        results[name] = (sim, res)
        print(f"  -> Peak Surface T: {res.peak_temperature:.1f} K")

    # Generate 4-panel comparison figure
    setup_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    axes = axes.flatten()

    for idx, (name, (sim, res)) in enumerate(results.items()):
        ax = axes[idx]
        geo = sim.geometry
        X_mm = geo.X * 1e3
        Y_mm = geo.Y * 1e3
        T_surf = res.snapshots_surface[-1]
        T_masked = np.ma.masked_where(~geo.mask_2d, T_surf)

        cf = ax.contourf(X_mm, Y_mm, T_masked, levels=30, cmap=plt.cm.inferno)
        cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("T_surf [K]")

        # Boundary circle
        radius_mm = (geo.diameter / 2.0) * 1e3
        circ = plt.Circle((0, 0), radius_mm, fill=False, edgecolor="white", linewidth=1.8, linestyle="--")
        ax.add_patch(circ)
        ax.plot(0, 0, "+", color="cyan", markersize=10, markeredgewidth=2)

        ax.set_title(f"{name}\nPeak T = {res.peak_temperature:.1f} K", fontsize=11, fontweight="bold")
        ax.set_xlabel("Radial X [mm]")
        ax.set_ylabel("Toroidal Y [mm]")
        ax.set_aspect("equal")
        ax.set_xlim(-radius_mm * 1.15, radius_mm * 1.15)
        ax.set_ylim(-radius_mm * 1.15, radius_mm * 1.15)

    fig.suptitle("DiMES Surface Temperature Maps for Different Radial Heat Flux Profiles\n(t = 3.0 s, 8° Toroidal Tilt, Circular Tungsten)",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout()

    out_path = os.path.join(out_dir, "radial_profiles_comparison.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"\nSaved profile comparison figure: {out_path}")
    print("=" * 70)

if __name__ == "__main__":
    main()
