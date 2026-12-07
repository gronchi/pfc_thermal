"""
run_shot_thermal.py
===================
Drive a pfc_thermal simulation with the files written by analyze_shot.py.

- The DiMES-center q_parallel(t) and alpha_B(t) come from the thermal-input CSV.
  q_parallel is field-aligned, so no Jsat convention is involved.
- The flux is re-binned onto the solver steps before the run: the implicit solver
  samples forcing at step midpoints, so step means conserve the deposited energy.
- An optional q_parallel(x, t) matrix supplies the measured radial profile.
- --band runs the low and high ends of the center interpolation band from the
  summary JSON as well as the nominal case.
- With a summary JSON, the bevel tilt defaults to the analysis's effective tilt,
  which is negative when the bevel check found the bevel facing away from the flow.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from pfc_thermal import (
    PFCSimulation,
    PlasmaHeatSource,
    load_langmuir_time_series,
    load_spatiotemporal_profile,
)

from .processing import bin_average


def stepped_source(source: PlasmaHeatSource, t_total: float, dt: float,
                   scale: float = 1.0) -> PlasmaHeatSource:
    """Series source holding the mean q_parallel (and alpha_B) of each solver step at its midpoint."""
    n = max(1, int(np.ceil(t_total/dt)))
    edges = np.linspace(0., t_total, n+1)
    mids = 0.5*(edges[:-1] + edges[1:])
    # Average the linearly interpolated input on a fine grid inside each step.
    fine = np.linspace(0., t_total, 20*n+1)
    fine_mid = 0.5*(fine[:-1] + fine[1:])
    q = np.interp(fine_mid, source.time_array, source.q_parallel_array, left=0., right=0.)
    q_step = np.nan_to_num(bin_average(fine_mid, q, edges))
    if source.alpha_B_array is not None:
        a = np.interp(fine_mid, source.time_array, source.alpha_B_array)
        alpha_step = np.nan_to_num(bin_average(fine_mid, a, edges), nan=source.alpha_B_deg)
    else:
        alpha_step = None
    return PlasmaHeatSource(time_mode="series", time_array=mids, q_parallel_array=scale*q_step,
                            alpha_B_deg=None if alpha_step is not None else source.alpha_B_deg,
                            alpha_B_array=alpha_step)


def run_shot_thermal(input_csv: str, profile_csv: Optional[str] = None,
                     summary_json: Optional[str] = None, band: bool = False,
                     t_total: Optional[float] = None, dt: float = 0.01,
                     outdir: Optional[str] = None, sim_kwargs: Optional[Dict] = None) -> pd.DataFrame:
    """Run nominal (and optionally band-edge) cases; returns one row per case."""
    raw = load_langmuir_time_series(input_csv)
    t_total = float(t_total or raw.time_array[-1] + 1.0)
    profile = load_spatiotemporal_profile(profile_csv) if profile_csv else "uniform"

    summary = json.loads(Path(summary_json).read_text()) if summary_json else {}
    scales: Dict[str, float] = {"nominal": 1.0}
    if band:
        if not summary_json:
            raise ValueError("band=True requires the summary JSON written by analyze_shot")
        if "center_q_perp_tilted_band_MW_m2" in summary:
            b = summary["center_q_perp_tilted_band_MW_m2"]
        else:
            # Accept the field name used by earlier shot summaries.
            b = summary["centre_q_perp_tilted_band_MW_m2"]
        interp_val = float(b["interpolated"])
        if not np.isfinite(interp_val) or interp_val <= 0.0:
            if float(b["low"]) == 0.0 and float(b["high"]) == 0.0:
                scales.update(low=1.0, high=1.0)
            else:
                raise ValueError(f"Cannot compute band flux scales when interpolated flux is {interp_val}")
        else:
            scales.update(low=b["low"]/interp_val, high=b["high"]/interp_val)

    user_kwargs = dict(sim_kwargs or {})
    tilt = float(summary.get("effective_tilt_deg", 5.0))
    if ("effective_tilt_deg" in summary and "toroidal_tilt_deg" in user_kwargs
            and not np.isclose(user_kwargs["toroidal_tilt_deg"], tilt)):
        warnings.warn(f"toroidal_tilt_deg={user_kwargs['toroidal_tilt_deg']} differs from the "
                      f"analysis effective tilt {tilt} (bevel {summary.get('bevel_status')}); "
                      f"the analysis heat fluxes used {tilt}.")
    kwargs = dict(material="tungsten", cross_section="rectangular", width_mm=11.8, length_mm=11.8,
                  thickness_mm=5.0, toroidal_tilt_deg=tilt, nx=15, ny=15, nz=10)
    kwargs.update(user_kwargs)
    out = Path(outdir or Path(input_csv).parent)
    rows, histories = [], {}
    for name, scale in scales.items():
        sim = PFCSimulation(plasma_source=stepped_source(raw, t_total, dt, scale),
                              profile=profile, **kwargs)
        result = sim.run(t_total=t_total, dt=dt)
        histories[name] = result
        rows.append({"case": name, "flux_scale": scale,
                     "peak_surface_K": result.peak_temperature,
                     "final_bottom_center_K": float(result.T_bottom_center[-1]),
                     "energy_in_J": float(result.energy_in[-1]),
                     "max_energy_error_pct": float(np.max(np.abs(result.energy_balance_error_percent))),
                     "melting_threshold_reached": result.melted})
        pd.DataFrame({"time_s": result.time, "T_max_surface_K": result.T_max_surface,
                      "T_mean_surface_K": result.T_mean_surface,
                      "T_bottom_center_K": result.T_bottom_center,
                      "q_peak_W_m2": result.q_plasma_history}).to_csv(
            out / f"{Path(input_csv).stem}_thermal_{name}.csv", index=False)

    table = pd.DataFrame(rows)
    table.to_csv(out / f"{Path(input_csv).stem}_thermal_cases.csv", index=False)
    _plot(histories, out / f"{Path(input_csv).stem}_thermal.png")
    return table


def _plot(histories, path):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(9, 7))
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    for name, r in histories.items():
        style = "-" if name == "nominal" else "--"
        ax1.plot(r.time, r.T_max_surface, style, label=f"{name}: peak surface")
        ax1.plot(r.time, r.T_bottom_center, style, alpha=0.6, label=f"{name}: bottom center")
        ax2.plot(r.time, r.q_plasma_history/1e6, style, lw=0.8, label=name)
    ax1.set_ylabel("Temperature [K]")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)
    ax2.set_ylabel(r"Peak applied $q_\perp$ [MW/m²]")
    ax2.set_xlabel("Time [s]")
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(description="Run pfc_thermal from analyze_shot outputs.")
    parser.add_argument("input_csv", help="shot_<N>_dimes_thermal_input.csv")
    parser.add_argument("--profile-csv", help="shot_<N>_q_parallel_profile_matrix.csv (optional)")
    parser.add_argument("--summary-json", help="shot_<N>_dimes_summary.json (for --band)")
    parser.add_argument("--band", action="store_true", help="Also run the band low/high cases")
    parser.add_argument("--t-total", type=float, default=None, help="Simulated time [s] (default: data + 1 s)")
    parser.add_argument("--dt", type=float, default=0.01, help="Solver step [s] (default 0.01)")
    parser.add_argument("--tilt", type=float, default=None,
                        help="Bevel tilt [deg] (default: the summary's effective tilt, else 5)")
    parser.add_argument("--width", type=float, default=0.0118, help="Radial width [m] (default 0.0118)")
    parser.add_argument("--length", type=float, default=0.0118, help="Toroidal length [m] (default 0.0118)")
    parser.add_argument("--thickness", type=float, default=0.005, help="Thickness [m] (default 0.005)")
    parser.add_argument("--h-contact", type=float, default=0.0, help="Contact conductance [W/m²K] (default 0)")
    parser.add_argument("--outdir", default=None, help="Output directory (default: input directory)")
    args = parser.parse_args(argv)
    sim_kwargs = dict(width=args.width, length=args.length, thickness=args.thickness,
                      h_contact=args.h_contact)
    if args.tilt is not None:
        sim_kwargs["toroidal_tilt_deg"] = args.tilt
    table = run_shot_thermal(args.input_csv, args.profile_csv, args.summary_json, args.band,
                             args.t_total, args.dt, args.outdir, sim_kwargs)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
