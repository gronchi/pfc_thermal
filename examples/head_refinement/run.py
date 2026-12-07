"""Mesh and timestep sensitivity for a synthetic single-button DiMES pulse.

Edit the configuration constants below and run directly:
    python examples/head_refinement/run.py
"""
import csv
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from pfc_thermal import DiMESHeadGeometry, DiMESHeadSolver
from pfc_thermal.materials import Graphite, Tungsten

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
OUTDIR = Path(__file__).resolve().parent / "output"
DURATION_S = 0.1
Q_PARALLEL_MW_M2 = 40.0
ALPHA_DEG = 1.5
H_SIDE = 750.0  # W/(m^2 K)
SAMPLE_MATERIAL = Tungsten
HOLDER_MATERIAL = Graphite

# Fixed dt for spatial comparisons; fixed finest mesh for time comparisons.
CASES = (
    ("mesh", 1.0, 0.5, 0.005),
    ("mesh", 0.5, 0.25, 0.005),
    ("mesh", 0.25, 0.125, 0.005),
    ("time", 0.25, 0.125, 0.02),
    ("time", 0.25, 0.125, 0.01),
)


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 2. Geometry & Materials
    # -----------------------------------------------------------------------
    g = DiMESHeadGeometry()

    # -----------------------------------------------------------------------
    # 3. Compute Refinement Matrix
    # -----------------------------------------------------------------------
    rows = []
    for kind, spacing, dz, dt in CASES:
        start = perf_counter()
        solver = DiMESHeadSolver(
            g,
            sample_material=SAMPLE_MATERIAL,
            holder_material=HOLDER_MATERIAL,
            spacing_mm=2.0,
            sample_spacing_mm=spacing,
            dz_mm=0.5,
            surface_dz_mm=dz,
            h_side=H_SIDE,
        )
        r = solver.solve(
            t_total=DURATION_S,
            dt=dt,
            q_parallel=Q_PARALLEL_MW_M2 * 1e6,
            alpha_deg=ALPHA_DEG,
        )
        sample = solver.is_sample
        cross = solver.is_sample[solver.e1] != solver.is_sample[solver.e2]
        lip = cross & (solver.coords[solver.e1, 2] != solver.coords[solver.e2, 2])
        volume = solver.volumes[sample].sum()
        area = solver.edges[lip, 2].sum()
        row = dict(
            study=kind,
            sample_spacing_mm=spacing,
            surface_dz_mm=dz,
            dt_s=dt,
            cells=len(solver.volumes),
            sample_peak_K=float(r.sample_peak.max()),
            final_sample_mean_K=float(np.average(r.temperatures[-1, sample], weights=solver.volumes[sample])),
            sample_volume_error_pct=float(100 * (volume / g.sample_volume - 1)),
            lip_area_error_pct=float(100 * (area / g.lip_contact_area - 1)) if g.lip_contact_area else 0.0,
            energy_in_J=float(r.energy_in[-1]),
            energy_residual_J=float(abs(r.energy_balance_error).max()),
            elapsed_s=perf_counter() - start,
        )
        rows.append(row)
        (OUTDIR / "refinement.json").write_text(
            json.dumps({
                "duration_s": DURATION_S,
                "q_parallel_MW_m2": Q_PARALLEL_MW_M2,
                "alpha_deg": ALPHA_DEG,
                "initial_temperature_K": 300.0,
                "h_side_W_m2_K": H_SIDE,
                "cases": rows,
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        with (OUTDIR / "refinement.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
        print(
            f"{kind}: dx={spacing:g} mm dz={dz:g} mm dt={dt:g} s; "
            f"{row['cells']} cells; peak={row['sample_peak_K']:.3f} K; "
            f"energy residual={row['energy_residual_J']:.2g} J",
            flush=True,
        )
    print(f"Results: {OUTDIR.resolve()}")


if __name__ == "__main__":
    main()
