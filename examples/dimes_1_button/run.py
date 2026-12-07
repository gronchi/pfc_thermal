"""Single-button DiMES head: stepped 15-deg tungsten button in a 50 mm graphite holder.

Combines the dimensioned 2D button cross-section drawing with a coupled 3D
finite-volume thermal solve under a synthetic divertor pulse.

Edit the configuration constants below and run directly:
    python -m examples.dimes_1_button.run
"""
from dataclasses import asdict
import json
from pathlib import Path
import matplotlib
import numpy as np

from pfc_thermal import (
    DiMESHeadGeometry,
    DiMESHeadSolver,
    RearSupport,
    plot_head_heat_flux,
    plot_head_temperature,
)
from pfc_thermal.dimes_head.section import (
    button_section_vertices,
    interactive_button_section,
    plot_button_section,
)
from pfc_thermal.materials import Graphite, Tungsten

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
OUTDIR = Path(__file__).resolve().parent / "output"

# Geometry & materials
SAMPLE_MATERIAL = Tungsten
HOLDER_MATERIAL = Graphite
TILT_DEG = 15.0
NECK_DIAMETER_MM = 6.0
BODY_DIAMETER_MM = 8.0
SAMPLE_DEPTH_MM = 6.0
LIP_DEPTH_MM = 1.5
PROTRUSION_MM = 1.19

# Mesh & solver parameters
SPACING_MM = 1.0
DZ_MM = 0.5
SAMPLE_SPACING_MM = None
SURFACE_DZ_MM = None
DURATION_S = 0.2
DT = 0.02
PRECONDITIONER = "jacobi"

# Physics & load parameters
Q_PARALLEL_MW_M2 = 40.0
ALPHA_DEG = 1.5
H_SIDE = 750.0  # W/(m^2 K)

# Visualization options
RENDERER = "pyvista"          # "pyvista" or "matplotlib"
EXPORT_HTML = True
INTERACTIVE_3D = False
INTERACTIVE_SECTION = False   # Set True to open interactive geometry sliders

if not INTERACTIVE_SECTION:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 2. Geometry, Materials & Mesh
    # -----------------------------------------------------------------------
    geometry = DiMESHeadGeometry(
        tilt_deg=TILT_DEG,
        sample_diameter_mm=NECK_DIAMETER_MM,
        sample_body_diameter_mm=BODY_DIAMETER_MM,
        sample_depth_mm=SAMPLE_DEPTH_MM,
        lip_depth_mm=LIP_DEPTH_MM,
        protrusion_mm=PROTRUSION_MM,
    )
    supports = [
        RearSupport("Ta foil", 0.0),
        RearSupport("ceramic holders", 0.0),
        RearSupport("thermocouple wires", 0.0),
    ]
    solver = DiMESHeadSolver(
        geometry,
        sample_material=SAMPLE_MATERIAL,
        holder_material=HOLDER_MATERIAL,
        spacing_mm=SPACING_MM,
        dz_mm=DZ_MM,
        sample_spacing_mm=SAMPLE_SPACING_MM,
        surface_dz_mm=SURFACE_DZ_MM,
        h_side=H_SIDE,
        supports=supports,
    )

    # -----------------------------------------------------------------------
    # 3. Compute
    # -----------------------------------------------------------------------
    q = Q_PARALLEL_MW_M2 * 1e6
    result = solver.solve(
        t_total=DURATION_S,
        dt=DT,
        q_parallel=q,
        alpha_deg=ALPHA_DEG,
        preconditioner=PRECONDITIONER,
    )
    result.save_snapshot(OUTDIR / "head_result.npz")

    print(f"Unshadowed flat q_perp: {q * np.sin(np.radians(ALPHA_DEG)) / 1e6:.3f} MW/m²")
    print(f"Cells: {len(solver.volumes)}; peak sample cell temperature: {result.sample_peak.max():.2f} K")
    print(f"Maximum energy residual: {abs(result.energy_balance_error).max():.3g} J")

    # -----------------------------------------------------------------------
    # 4. Visualize (2D Button Section + 3D Heat Flux & Temperature)
    # -----------------------------------------------------------------------
    def save_section(g):
        fig = plot_button_section(g)
        fig.savefig(OUTDIR / "button_section.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        (OUTDIR / "button_geometry.json").write_text(json.dumps(asdict(g), indent=2) + "\n", encoding="utf-8")
        np.savetxt(
            OUTDIR / "button_outline_mm.csv",
            button_section_vertices(g) * 1e3,
            delimiter=",",
            header="local_y_mm,height_mm",
            comments="",
        )

    save_section(geometry)
    if INTERACTIVE_SECTION:
        interactive_button_section(geometry, save_callback=save_section)
        plt.show()

    if RENDERER == "pyvista":
        from pfc_thermal import head_temperature_grid, render_head_heat_flux, render_head_temperature
        from pfc_thermal.dimes_head.pyvista import export_plotter_html
        for name, fn, inputs in (
            ("heat_flux_pyvista", render_head_heat_flux, (geometry, q, ALPHA_DEG)),
            ("temperature_pyvista", render_head_temperature, (result,)),
        ):
            view = fn(
                *inputs,
                off_screen=not INTERACTIVE_3D,
                screenshot=None if INTERACTIVE_3D else OUTDIR / f"{name}.png",
            )
            if EXPORT_HTML:
                export_plotter_html(view, OUTDIR / f"{name}.html")
            if INTERACTIVE_3D:
                view.show()
            else:
                view.close()
        head_temperature_grid(result).save(str(OUTDIR / "temperature_cells.vtu"))
    else:
        plot_head_heat_flux(geometry, q, ALPHA_DEG, save_path=OUTDIR / "heat_flux_3d.png")
        plot_head_temperature(result, save_path=OUTDIR / "temperature_3d.png")

    plt.close("all")
    print(f"Outputs saved to: {OUTDIR.resolve()}")


if __name__ == "__main__":
    main()
