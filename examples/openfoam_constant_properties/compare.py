"""
Example: Direct Finite Volume Benchmark with Constant Properties and Zero Radiation.

Compares:
1. pfc-thermal (Python 3D conservative FVM solver)
2. OpenFOAM (laplacianFoam 3D FVM solver)

Physical Setup:
- Material: Tungsten (W) with CONSTANT properties:
    k = 135.0 W/(m*K)
    rho = 19300.0 kg/m^3
    cp = 140.0 J/(kg*K)
    DT = k / (rho * cp) = 4.996299e-5 m^2/s
- Radiation: DISABLED everywhere (emissivity = 0.0, eps_graphite = 0.0)
- Dimensions: 1.18 cm x 1.18 cm x 5.0 mm rectangular coupon
- Mesh: 21 x 21 x 15 cells (6615 hexahedral cells in both solvers)
- Plasma load: 5° toroidal tilt, alpha_B = 2°, q_parallel = 60 MW/m²
  => Incident top heat flux q_perp ≈ 7.312 MW/m²
- Boundary losses:
    Sides: h = 1000 W/(m²*K) contact conduction to 300 K graphite
    Bottom: h = 1000 W/(m²*K) contact conduction to 300 K graphite base
- Duration: 10.0 seconds, dt = 0.02 s (500 time steps)
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pfc_thermal import Material, PFCSimulation, setup_plot_style


def run_dimes_constant_simulation():
    """Run pfc-thermal with constant properties and disabled radiation."""
    print("=" * 70)
    print(" 1. Running pfc-thermal (Constant Properties, Zero Radiation)...")
    print("=" * 70)

    # Constant property material (radiation disabled)
    w_constant = Material(
        name="tungsten_constant",
        density=19300.0,
        thermal_conductivity=135.0,
        specific_heat=140.0,
        emissivity=0.0,            # Disables top surface Stefan-Boltzmann radiation
        thermal_expansion=0.0,
        melting_point=3695.0,
        description="Tungsten with constant properties for code-to-code benchmarking"
    )

    sim = PFCSimulation(
        material=w_constant,
        cross_section="rectangular",
        width_mm=11.8,
        length_mm=11.8,
        thickness_mm=5.0,
        toroidal_tilt_deg=5.0,
        q_parallel=6.0e7,
        alpha_B_deg=2.0,
        profile="uniform",
        h_contact=1000.0,
        emissivity_graphite=0.0,   # Disables radiation exchange with graphite
        nx=21,
        ny=21,
        nz=15
    )

    result = sim.run(t_total=10.0, dt=0.02)
    print(f" -> pfc-thermal Peak Face Temperature:   {result.peak_temperature:.2f} K")
    print(f" -> pfc-thermal Final Surface Face T:    {result.T_max_surface[-1]:.2f} K")
    print(f" -> pfc-thermal Final Bottom Center T:   {result.T_bottom_center[-1]:.2f} K")

    # Extract cell center temperatures matching OpenFOAM probe coordinates
    # Top cell center is at z = dz/2; Bottom cell center is at z = H - dz/2
    dz = 0.005 / 15.0
    q_perp = result.q_plasma_history
    k_const = 135.0
    # Boundary face T_face = T_cell + q * (dz/2) / k  =>  T_cell = T_face - q * (dz/2) / k
    T_top_cell_center = result.T_max_surface - (q_perp * (dz / 2.0) / k_const)
    # Bottom cell center: T_face = T_cell - q_loss * (dz/2) / k
    # With contact h: q_loss = h * (T_face - 300) => T_cell = T_face + h*(T_face - 300)*(dz/2)/k
    h_c = 1000.0
    T_bot_cell_center = result.T_bottom_center + h_c * (result.T_bottom_center - 300.0) * (dz / 2.0) / k_const

    df_dimes = pd.DataFrame({
        "time_s": result.time,
        "T_top_face_K": result.T_max_surface,
        "T_bot_face_K": result.T_bottom_center,
        "T_top_cell_K": T_top_cell_center,
        "T_bot_cell_K": T_bot_cell_center
    })
    return df_dimes


def parse_openfoam_probes(of_dir):
    """Parse OpenFOAM probe output (0/T) from sampleProbes."""
    probe_pattern = os.path.join(of_dir, "postProcessing", "sampleProbes", "*", "T")
    files = glob.glob(probe_pattern)
    if not files:
        raise FileNotFoundError(f"OpenFOAM probe file not found in {of_dir}/postProcessing/sampleProbes/")

    probe_file = sorted(files)[-1]
    times, top_probe, bot_probe = [], [], []

    with open(probe_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 3:
                try:
                    times.append(float(parts[0]))
                    top_probe.append(float(parts[1]))
                    bot_probe.append(float(parts[2]))
                except ValueError:
                    continue

    return pd.DataFrame({
        "time_s": times,
        "T_top_cell_OF": top_probe,
        "T_bot_cell_OF": bot_probe
    })


def main():
    case_dir = os.path.join(os.path.dirname(__file__), "output")
    setup_plot_style()

    # 1. Run pfc-thermal simulation
    df_dimes = run_dimes_constant_simulation()

    # 2. Parse OpenFOAM probe data
    print("\n" + "=" * 70)
    print(" 2. Parsing OpenFOAM (laplacianFoam) Benchmark Results...")
    print("=" * 70)
    df_of = parse_openfoam_probes(case_dir)
    print(f" -> Loaded {len(df_of)} OpenFOAM time steps (t = {df_of['time_s'].iloc[0]} to {df_of['time_s'].iloc[-1]} s)")
    print(f" -> OpenFOAM Top Cell Center T(10s):    {df_of['T_top_cell_OF'].iloc[-1]:.2f} K")
    print(f" -> OpenFOAM Bottom Cell Center T(10s): {df_of['T_bot_cell_OF'].iloc[-1]:.2f} K")

    # 3. Interpolate for exact time-aligned comparisons
    T_top_of_interp = np.interp(df_dimes["time_s"], df_of["time_s"], df_of["T_top_cell_OF"])
    T_bot_of_interp = np.interp(df_dimes["time_s"], df_of["time_s"], df_of["T_bot_cell_OF"])

    diff_top = df_dimes["T_top_cell_K"] - T_top_of_interp
    diff_bot = df_dimes["T_bot_cell_K"] - T_bot_of_interp
    rel_err_top_pct = 100.0 * np.abs(diff_top) / T_top_of_interp
    rel_err_bot_pct = 100.0 * np.abs(diff_bot) / T_bot_of_interp

    max_diff_top = np.max(np.abs(diff_top[1:]))  # exclude t=0
    max_diff_bot = np.max(np.abs(diff_bot[1:]))
    max_rel_err = max(np.max(rel_err_top_pct[1:]), np.max(rel_err_bot_pct[1:]))

    # 4. Print quantitative comparison table
    print("\n" + "=" * 70)
    print(" Quantitative Cross-Code Comparison Table")
    print("=" * 70)
    header = f"{'Time [s]':<10} | {'dimes Top [K]':<14} | {'OF Top [K]':<14} | {'Delta-T Top':<12} | {'dimes Bot [K]':<14} | {'OF Bot [K]':<14} | {'Delta-T Bot':<12}"
    print(header)
    print("-" * len(header))
    sample_times = [0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    for st in sample_times:
        idx = int(np.argmin(np.abs(df_dimes["time_s"] - st)))
        t_val = df_dimes["time_s"].iloc[idx]
        dt_val = df_dimes["T_top_cell_K"].iloc[idx]
        ot_val = T_top_of_interp[idx]
        d_top = diff_top.iloc[idx]
        db_val = df_dimes["T_bot_cell_K"].iloc[idx]
        ob_val = T_bot_of_interp[idx]
        d_bot = diff_bot.iloc[idx]
        print(f"{t_val:<10.2f} | {dt_val:<14.2f} | {ot_val:<14.2f} | {d_top:<+12.2f} | {db_val:<14.2f} | {ob_val:<14.2f} | {d_bot:<+12.2f}")

    print("-" * len(header))
    print(f" Maximum Top Temperature Difference:    {max_diff_top:.3f} K")
    print(f" Maximum Bottom Temperature Difference: {max_diff_bot:.3f} K")
    print(f" Maximum Relative Error across run:     {max_rel_err:.4f}%")
    print("=" * 70)

    # 5. Publication Plot
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 10), sharex=True, gridspec_kw={'height_ratios': [2.8, 1.2, 1.2]})

    # Panel A: Absolute Temperature Overlay
    ax1.plot(df_dimes["time_s"], df_dimes["T_top_cell_K"], color="#d32f2f", linewidth=2.4, label="pfc-thermal: Top Center Cell")
    ax1.plot(df_of["time_s"], df_of["T_top_cell_OF"], color="#1565c0", linestyle="--", linewidth=2.0, label="OpenFOAM: Top Center Cell Probe")
    ax1.plot(df_dimes["time_s"], df_dimes["T_bot_cell_K"], color="#d32f2f", linestyle=":", linewidth=2.2, label="pfc-thermal: Bottom Center Cell")
    ax1.plot(df_of["time_s"], df_of["T_bot_cell_OF"], color="#1565c0", linestyle="-.", linewidth=1.8, label="OpenFOAM: Bottom Center Cell Probe")

    ax1.set_ylabel("Temperature [K]", fontweight="bold")
    ax1.set_title("A. Cross-Code Benchmark: pfc-thermal vs OpenFOAM (laplacianFoam)\n[Constant Properties: k=135 W/mK, rho=19300 kg/m³, cp=140 J/kgK, Zero Radiation]", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="lower right", framealpha=0.95, fontsize=9.5)

    # Panel B: Absolute Difference ΔT [K]
    ax2.plot(df_dimes["time_s"], diff_top, color="#e65100", linewidth=1.8, label=r"Top Cell $\Delta T$ (dimes - OpenFOAM)")
    ax2.plot(df_dimes["time_s"], diff_bot, color="#4a148c", linewidth=1.8, linestyle="--", label=r"Bottom Cell $\Delta T$ (dimes - OpenFOAM)")
    ax2.axhline(0.0, color="gray", linestyle=":", linewidth=1.2)
    ax2.set_ylabel(r"$\Delta T$ [K]", fontweight="bold")
    ax2.set_title("B. Absolute Temperature Residual [K]", fontweight="bold", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper left", framealpha=0.9, fontsize=9.0)

    # Panel C: Relative Error [%]
    ax3.plot(df_dimes["time_s"], rel_err_top_pct, color="#00838f", linewidth=1.8, label="Top Cell Relative Error [%]")
    ax3.plot(df_dimes["time_s"], rel_err_bot_pct, color="#2e7d32", linewidth=1.8, linestyle="--", label="Bottom Cell Relative Error [%]")
    ax3.axhline(0.0, color="gray", linestyle=":", linewidth=1.2)
    ax3.set_xlabel("Time [s]", fontweight="bold")
    ax3.set_ylabel("Relative Error [%]", fontweight="bold")
    ax3.set_title(f"C. Relative Difference [%] (Max Error: {max_rel_err:.3f}%)", fontweight="bold", fontsize=11)
    ax3.grid(True, linestyle="--", alpha=0.5)
    ax3.legend(loc="upper left", framealpha=0.9, fontsize=9.0)

    fig.tight_layout()

    out_png = os.path.join(case_dir, "openfoam_vs_dimes_constant_properties.png")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"\nSaved comparison plot: {out_png}")



if __name__ == "__main__":
    main()
