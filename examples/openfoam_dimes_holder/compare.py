"""
Benchmark: pfc_thermal against the coupled OpenFOAM DiMES holder case.

OpenFOAM case (openfoam_dimes_holder/, solidFoam):
- 11.8 mm x 11.8 mm x 5 mm tungsten coupon in a 42 mm x 50 mm graphite holder.
- Sample sides and bottom coupled to the holder pocket through mapped patches with
  a contact conductance h = 1000 W/(m^2*K); no radiation across the interface.
- q_perp = 7.312 MW/m^2 on the W top (alpha_B = 2 deg, 5 deg tilt) for t <= 4.2 s;
  the holder top receives the flat-floor flux. Top faces radiate to 300 K.
- Constant properties: W k = 135 W/(m*K), cp = 140 J/(kg*K), eps = 0.25.

pfc_thermal uses the same coupon, mesh (21 x 21 x 15), properties, load, top
radiation and contact conductance, with gap radiation disabled. Its holder is a
prescribed reservoir, so three holder treatments are compared:
1. T_graphite(t) from the OpenFOAM pocket faces (area-weighted side/bottom mean):
   the matched case, which checks the two solvers against each other.
2. T_graphite = 300 K, the package default: its difference from case 1 is the bias
   of a fixed holder temperature.
3. h = 0: insulated sides and bottom, top radiation only.

Both codes are compared at cell centers (OpenFOAM probes). This is a code-to-code
and model-sensitivity calculation; no experimental data are compared.
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pfc_thermal import PFCSimulation, Material, PlasmaHeatSource, setup_plot_style

CASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
PROBE_COLUMNS = ["time_s", "T_top_W", "T_bot_W", "T_graph_10mm", "T_graph_25mm",
                 "T_graph_48mm", "T_graph_collar"]
Q_PERP = 7312160.604308848  # [W/m^2], OpenFOAM topFace_tungsten load
T_PULSE = 4.2  # [s]
H_CONTACT = 1000.0  # [W/(m^2*K)]
NX, NY, NZ = 21, 21, 15
T_TOTAL, DT = 10.0, 0.02
REPORT_TIMES = [0.5, 1.0, 2.0, 3.0, 4.2, 5.0, 6.0, 8.0, 10.0]

W_CONSTANT = Material(
    name="tungsten_constant",
    density=19300.0,
    thermal_conductivity=135.0,
    specific_heat=140.0,
    emissivity=0.25,
    thermal_expansion=0.0,
    melting_point=3695.0,
    description="Tungsten with the OpenFOAM holder-case constant properties",
)


def read_function_object(name, columns):
    """Read one OpenFOAM postProcessing/<name>/0/* table, with the 300 K initial state at t = 0."""
    folder = os.path.join(CASE_DIR, "postProcessing", name, "0")
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"{folder} not found; run the OpenFOAM case first (Allrun.bat)")
    path = os.path.join(folder, sorted(os.listdir(folder))[0])
    df = pd.read_csv(path, sep=r"\s+", comment="#", names=columns)
    initial = pd.DataFrame([[0.0] + [300.0]*(len(columns) - 1)], columns=columns)
    return pd.concat([initial, df], ignore_index=True)


def patch_area(name):
    """Area [m^2] from a surfaceFieldValue header."""
    folder = os.path.join(CASE_DIR, "postProcessing", name, "0")
    with open(os.path.join(folder, sorted(os.listdir(folder))[0])) as f:
        for line in f:
            if line.startswith("# Area"):
                return float(line.split(":")[1])
    raise ValueError(f"No area in {name} header")


def openfoam_holder_temperature():
    """Area-weighted pocket-face temperature history (t, T) seen by the sample.

    Contact losses are linear in the reservoir temperature, so the area-weighted
    mean conserves the total side-plus-bottom contact power.
    """
    sides = read_function_object("pocketSidesStats", ["time_s", "T"])
    bottom = read_function_object("pocketBottomStats", ["time_s", "T"])
    a_side, a_bottom = patch_area("pocketSidesStats"), patch_area("pocketBottomStats")
    T_mean = (a_side*sides["T"].values + a_bottom*bottom["T"].values)/(a_side + a_bottom)
    return sides["time_s"].values, T_mean, sides, bottom


def run_dimes(T_graphite, h_contact):
    """pfc_thermal run matched to the OpenFOAM case; returns cell-center histories."""
    source = PlasmaHeatSource(q_parallel=Q_PERP/np.sin(np.radians(7.0)), alpha_B_deg=2.0,
                              time_mode="pulse", t_start=0.0, t_end=T_PULSE)
    sim = PFCSimulation(
        material=W_CONSTANT,
        cross_section="rectangular",
        width_mm=11.8,
        length_mm=11.8,
        thickness_mm=5.0,
        toroidal_tilt_deg=5.0,
        plasma_source=source,
        h_contact=h_contact,
        emissivity_graphite=0.0,  # the OpenFOAM interface has contact only
        T_graphite=T_graphite,
        nx=NX, ny=NY, nz=NZ,
    )
    result = sim.run(t_total=T_TOTAL, dt=DT, snapshot_interval=DT)
    center = (NX//2, NY//2)
    return pd.DataFrame({
        "time_s": result.snapshot_times,
        "T_top_cell": [s[center][0] for s in result.snapshots_3d],
        "T_bot_cell": [s[center][-1] for s in result.snapshots_3d],
    }), result


def main():
    setup_plot_style()
    print("=" * 88)
    print(" DiMES HOLDER BENCHMARK: pfc_thermal vs coupled OpenFOAM (h = 1000 W/(m^2 K))")
    print("=" * 88)

    df_of = read_function_object("sampleProbes", PROBE_COLUMNS)
    t_holder, T_holder, sides, bottom = openfoam_holder_temperature()
    print(f" -> OpenFOAM: {len(df_of) - 1} steps to t = {df_of['time_s'].iloc[-1]:.1f} s; "
          f"pocket wall {sides['T'].max():.0f} K, pocket floor {bottom['T'].max():.0f} K at peak")

    cases = {
        "holder from OpenFOAM": (lambda t: float(np.interp(t, t_holder, T_holder)), H_CONTACT),
        "fixed 300 K holder": (300.0, H_CONTACT),
        "insulated (h = 0)": (300.0, 0.0),
    }
    runs = {}
    for name, (T_graphite, h) in cases.items():
        print(f" -> pfc_thermal: {name} ...")
        runs[name] = run_dimes(T_graphite, h)

    # Time-aligned comparison at the OpenFOAM probe cell centers
    print("\n" + "=" * 88)
    print(f"{'Time (s)':>8} | {'OpenFOAM top':>12} | {'matched':>9} | {'300 K':>9} | {'h = 0':>9} | "
          f"{'OpenFOAM bot':>12} | {'matched':>9} | {'300 K':>9}")
    print("-" * 88)
    traces = {name: (df, np.interp(df["time_s"], df_of["time_s"], df_of["T_top_W"]),
                     np.interp(df["time_s"], df_of["time_s"], df_of["T_bot_W"]))
              for name, (df, _) in runs.items()}
    matched, fixed, insulated = (runs[n][0] for n in cases)
    for ct in REPORT_TIMES:
        i = int(np.argmin(np.abs(matched["time_s"] - ct)))
        _, of_top, of_bot = traces["holder from OpenFOAM"]
        print(f"{matched['time_s'].iloc[i]:8.2f} | {of_top[i]:12.1f} | {matched['T_top_cell'].iloc[i]:9.1f} | "
              f"{fixed['T_top_cell'].iloc[i]:9.1f} | {insulated['T_top_cell'].iloc[i]:9.1f} | "
              f"{of_bot[i]:12.1f} | {matched['T_bot_cell'].iloc[i]:9.1f} | {fixed['T_bot_cell'].iloc[i]:9.1f}")
    print("-" * 88)
    for name, (df, of_top, of_bot) in traces.items():
        d_top = (df["T_top_cell"] - of_top).values[1:]
        d_bot = (df["T_bot_cell"] - of_bot).values[1:]
        result = runs[name][1]
        print(f" {name:<22}: max |dT| top {np.max(np.abs(d_top)):7.2f} K, bottom {np.max(np.abs(d_bot)):7.2f} K; "
              f"energy to holder {result.energy_lost_graphite[-1]/1e3:6.3f} kJ")
    print("=" * 88)

    # ------------------------------------------------------------------
    # Figure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(16, 11.5))
    colors = {"holder from OpenFOAM": "#1565c0", "fixed 300 K holder": "#d32f2f",
              "insulated (h = 0)": "#ef6c00"}

    ax = axes[0, 0]
    ax.plot(df_of["time_s"], df_of["T_top_W"], color="#d32f2f", lw=2.4, label="W top center (z = 0.17 mm)")
    ax.plot(df_of["time_s"], df_of["T_bot_W"], color="#f57c00", lw=2.0, label="W bottom center (z = 4.83 mm)")
    ax.plot(sides["time_s"], sides["T"], color="#6a1b9a", lw=2.0, label="Pocket wall (area mean)")
    ax.plot(bottom["time_s"], bottom["T"], color="#6a1b9a", ls="--", lw=2.0, label="Pocket floor (area mean)")
    ax.plot(df_of["time_s"], df_of["T_graph_collar"], color="#00897b", lw=1.6, label="Graphite collar top (r = 14 mm)")
    ax.plot(df_of["time_s"], df_of["T_graph_25mm"], color="#0288d1", lw=1.6, label="Graphite mid-depth (z = 25 mm)")
    ax.axvline(T_PULSE, color="black", ls=":", lw=1.5)
    ax.set_xlabel("Time (s)", fontweight="bold")
    ax.set_ylabel("Temperature (K)", fontweight="bold")
    ax.set_title("(a) Coupled OpenFOAM case: sample and holder temperatures", fontweight="bold")
    ax.grid(True, ls="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=9)

    ax = axes[0, 1]
    ax.plot(df_of["time_s"], df_of["T_top_W"], color="black", lw=3.0, alpha=0.35, label="OpenFOAM (coupled holder)")
    for name, (df, _) in runs.items():
        ax.plot(df["time_s"], df["T_top_cell"], color=colors[name], lw=1.8,
                ls="--" if name == "holder from OpenFOAM" else "-", label=f"pfc_thermal: {name}")
    ax.axvline(T_PULSE, color="black", ls=":", lw=1.5)
    ax.set_xlabel("Time (s)", fontweight="bold")
    ax.set_ylabel("W top-center cell temperature (K)", fontweight="bold")
    ax.set_title("(b) Top-center cell: holder treatment in pfc_thermal", fontweight="bold")
    ax.grid(True, ls="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=9)

    ax = axes[1, 0]
    for name in ("holder from OpenFOAM", "fixed 300 K holder"):
        df, of_top, of_bot = traces[name]
        ax.plot(df["time_s"], df["T_top_cell"] - of_top, color=colors[name], lw=1.8, label=f"{name}: top")
        ax.plot(df["time_s"], df["T_bot_cell"] - of_bot, color=colors[name], lw=1.4, ls=":", label=f"{name}: bottom")
    ax.axhline(0.0, color="gray", lw=1.0)
    ax.axvline(T_PULSE, color="black", ls=":", lw=1.5)
    ax.set_xlabel("Time (s)", fontweight="bold")
    ax.set_ylabel(r"$T_{\mathrm{dimes}} - T_{\mathrm{OpenFOAM}}$ (K)", fontweight="bold")
    ax.set_title("(c) Difference from OpenFOAM: matched holder vs fixed 300 K", fontweight="bold")
    ax.grid(True, ls="--", alpha=0.5)
    ax.legend(loc="lower left", fontsize=9)

    ax = axes[1, 1]
    for name in ("holder from OpenFOAM", "fixed 300 K holder"):
        result = runs[name][1]
        ax.plot(result.time, result.energy_lost_graphite/1e3, color=colors[name], lw=2.0,
                label=f"{name}: to holder")
    result = runs["holder from OpenFOAM"][1]
    ax.plot(result.time, result.energy_in/1e3, color="black", lw=1.6, label="Plasma input")
    ax.plot(result.time, result.energy_radiated_top/1e3, color="#6a1b9a", lw=1.6, ls="--",
            label="Top radiation (matched)")
    ax.axvline(T_PULSE, color="black", ls=":", lw=1.5)
    ax.set_xlabel("Time (s)", fontweight="bold")
    ax.set_ylabel("Cumulative energy (kJ)", fontweight="bold")
    ax.set_title("(d) Sample energy partition in pfc_thermal", fontweight="bold")
    ax.grid(True, ls="--", alpha=0.5)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.06), fontsize=9)

    fig.suptitle("DiMES holder: 11.8 mm W coupon, h = 1000 W/(m²·K), q⊥ = 7.31 MW/m² for 4.2 s "
                 "(model comparison, not experimental validation)", fontweight="bold")
    fig.tight_layout()
    out_png = os.path.join(CASE_DIR, "openfoam_dimes_holder_benchmark.png")
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f" -> Figure saved to: {out_png}")


if __name__ == "__main__":
    main()
