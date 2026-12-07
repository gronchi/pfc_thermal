"""Benchmark runtime of the refined single-button DiMES head solver.

Edit the configuration constants below and run directly:
    python examples/solver_speed/run.py
"""
import json
from pathlib import Path
from time import perf_counter

from pfc_thermal import DiMESHeadGeometry, DiMESHeadSolver
from pfc_thermal.materials import Graphite, Tungsten

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
OUTDIR = Path(__file__).resolve().parent / "output"
SAMPLE_MATERIAL = Tungsten
HOLDER_MATERIAL = Graphite
DURATION_S = 0.1
DT = 0.005
PRECONDITIONER = "jacobi"  # "auto", "jacobi", or "amg"
Q_PARALLEL_MW_M2 = 40.0
ALPHA_DEG = 1.5


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 2. Geometry, Materials & Mesh
    # -----------------------------------------------------------------------
    started = perf_counter()
    geometry = DiMESHeadGeometry()
    solver = DiMESHeadSolver(
        geometry,
        sample_material=SAMPLE_MATERIAL,
        holder_material=HOLDER_MATERIAL,
        spacing_mm=2.0,
        sample_spacing_mm=0.25,
        dz_mm=0.5,
        surface_dz_mm=0.125,
    )
    meshed = perf_counter()

    # -----------------------------------------------------------------------
    # 3. Compute & Report Timings
    # -----------------------------------------------------------------------
    result = solver.solve(
        t_total=DURATION_S,
        dt=DT,
        q_parallel=Q_PARALLEL_MW_M2 * 1e6,
        alpha_deg=ALPHA_DEG,
        preconditioner=PRECONDITIONER,
    )
    finished = perf_counter()

    summary = dict(
        duration_s=DURATION_S,
        dt_s=DT,
        cells=len(solver.volumes),
        preconditioner=PRECONDITIONER,
        mesh_s=meshed - started,
        solve_s=finished - meshed,
        total_s=finished - started,
        peak_sample_K=float(result.sample_peak.max()),
        energy_residual_J=float(abs(result.energy_balance_error).max()),
        stored_fields=len(result.temperatures),
        field_storage_MB=result.temperatures.nbytes / 1e6,
        projected_6s_s=(finished - meshed) * 6.0 / DURATION_S + (meshed - started),
    )
    (OUTDIR / f"benchmark_{PRECONDITIONER}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
