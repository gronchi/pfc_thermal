"""DiMES tilted tungsten head: 25.4 mm (1-inch) circular sample with 5-deg toroidal tilt.

Edit the configuration constants below and run directly:
    python -m examples.dimes_tilted_head.run
"""
from pathlib import Path
from pfc_thermal import PFCSimulation
from pfc_thermal.materials import Tungsten
from pfc_thermal.visualization import plot_sample_schematic

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
OUTDIR = Path(__file__).resolve().parent / "output"

# Geometry, material & mesh
SAMPLE_MATERIAL = Tungsten
DIAMETER_MM = 25.4        # 1-inch circular sample
THICKNESS_MM = 5.0
TOROIDAL_TILT_DEG = 5.0   # Machined bevel facing incoming toroidal B field
NX, NY, NZ = 31, 31, 20

# Physics & plasma load (illustrative floor-normal inputs)
TE_EV = 15.0
JSAT_A_M2 = 2.0e4         # 2 A/cm^2
GAMMA_SHEATH = 7.0
ALPHA_B_DEG = 2.0         # Magnetic field grazing angle
H_CONTACT = 0.0           # Pure radiation to graphite & vacuum
T_VESSEL = 300.0          # K
T_GRAPHITE = 300.0        # K
T_INITIAL = 300.0         # K
DURATION_S = 4.0
DT = 0.02
SNAPSHOT_INTERVAL_S = 0.5


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 2. Geometry, Material & Mesh + Physics Setup
    # -----------------------------------------------------------------------
    sim = PFCSimulation(
        material=SAMPLE_MATERIAL,
        cross_section="circular",
        diameter_mm=DIAMETER_MM,
        thickness_mm=THICKNESS_MM,
        toroidal_tilt_deg=TOROIDAL_TILT_DEG,
        Te_eV=TE_EV,
        Jsat=JSAT_A_M2,
        jsat_convention="floor_normal",
        gamma=GAMMA_SHEATH,
        alpha_B_deg=ALPHA_B_DEG,
        profile="uniform",
        h_contact=H_CONTACT,
        T_vessel=T_VESSEL,
        T_graphite=T_GRAPHITE,
        nx=NX,
        ny=NY,
        nz=NZ,
    )
    print(sim.summary())

    # -----------------------------------------------------------------------
    # 3. Compute
    # -----------------------------------------------------------------------
    result = sim.run(
        t_total=DURATION_S,
        dt=DT,
        T_initial=T_INITIAL,
        snapshot_interval=SNAPSHOT_INTERVAL_S,
    )
    print(f"Peak surface temperature: {result.peak_temperature:.1f} K ({result.peak_temperature - 273.15:.1f} °C)")
    print(f"Melting limit:            {sim.material.melting_point:.1f} K (melted={result.melted})")

    # -----------------------------------------------------------------------
    # 4. Visualize (Geometry Schematic + Thermal Dashboard, Surface, History)
    # -----------------------------------------------------------------------
    plot_sample_schematic(
        sim.geometry,
        alpha_B_deg=ALPHA_B_DEG,
        material_name=sim.material.name,
        title=f"DiMES tilted {sim.material.name.lower()} head — geometry & dimensions",
        save_path=OUTDIR / "head_schematic.png",
    )
    sim.plot_overview(save_path=OUTDIR / "tilted_head_dashboard.png")
    sim.plot_surface(save_path=OUTDIR / "tilted_head_surface_map.png")
    sim.plot_history(save_path=OUTDIR / "tilted_head_history.png")
    print(f"Outputs saved to: {OUTDIR.resolve()}")


if __name__ == "__main__":
    main()
