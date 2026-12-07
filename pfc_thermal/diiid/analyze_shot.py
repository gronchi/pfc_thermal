"""
analyze_shot.py
===============
Spatiotemporal analysis of Langmuir-probe heat flux and EFIT grazing angle around
DiMES for one DIII-D discharge (default: shot 207742, shelf probes S-1 to S20).

x = R - R_DiMES is the radial coordinate (x = 0 at the DiMES center, R = 1.486 m).
Probe signals (1 ms) are bin-averaged onto the analysis grid, so averages conserve
deposited energy. DiMES values interpolate between the bracketing shelf probes.

Outputs (in output_dir):
- shot_<N>_radial_profile_exposure.csv: exposure-window profile with quartiles.
- shot_<N>_timetrace_dimes_center.csv: DiMES-center trace on the analysis grid.
- shot_<N>_dimes_thermal_input.csv: q_parallel [W/m^2] and alpha_B(t) at export_dt_ms,
  ready for pfc_thermal.load_langmuir_time_series.
- shot_<N>_q_parallel_profile_matrix.csv: q_parallel(x, t) for
  pfc_thermal.load_spatiotemporal_profile.
- shot_<N>_dimes_summary.json: center values, uncertainty band, coverage, bevel check.
- shot_<N>_dimes_heat_flux_time_evolution.png: six-panel overview figure.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.figure import Figure

from .export import write_profile_matrix, write_thermal_input
from .fetch_dimes_profile import alpha_time_interpolator
from .diagnostics.efit import DIMES_R_NOMINAL, DIMES_Z_NOMINAL, EFITFetcher
from .diagnostics.langmuir import DEFAULT_SHELF_PROBES, JSAT_CONVENTION, Q_SOURCES, LangmuirFetcher
from .processing import (
    MAX_PROBE_DISTANCE_M,
    ProbeCoverageError,
    bevel_check,
    bin_average,
    center_band,
    eich_value,
    fill_gaps,
    incidence_factor,
    interpolate_at_position,
    probe_coverage,
)

logger = logging.getLogger(__name__)

DEFAULT_SHOT = 207742
# Exposed W sample half-width and graphite holder radius [m], used for figure annotations
# and the sample-averaged band; confirm against the hardware drawing for each campaign.
SAMPLE_HALF_WIDTH_M = 0.0059
HOLDER_RADIUS_M = 0.021


def _binned_matrix(lang: LangmuirFetcher, labels: List[str], key: str,
                   edges: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Bin means of one signal for each probe (gaps inside the record interpolated, zero outside)."""
    matrix = np.zeros((len(labels), len(centers)))
    for i, label in enumerate(labels):
        d = lang.data[label]
        binned = bin_average(d["time_ms"], d[key], edges)
        matrix[i] = fill_gaps(binned, centers, d["time_ms"][0], d["time_ms"][-1])
    return matrix


def run_shot_analysis(shot: int = DEFAULT_SHOT,
                      t_exposure_ms=(1500.0, 4200.0),
                      t_range_ms=(500.0, 4600.0),
                      dt_ms: float = 10.0,
                      export_dt_ms: float = 1.0,
                      output_dir: Optional[str] = None,
                      probes: Optional[List[str]] = None,
                      theta_tilt_deg: float = 5.0,
                      gamma_sheath: float = 7.0,
                      q_source: str = "computed",
                      r_dimes: float = DIMES_R_NOMINAL,
                      z_dimes: float = DIMES_Z_NOMINAL,
                      sample_half_width_m: float = SAMPLE_HALF_WIDTH_M,
                      holder_radius_m: float = HOLDER_RADIUS_M,
                      efit_tree: Optional[str] = None,
                      server: Optional[str] = None,
                      max_probe_distance_m: float = MAX_PROBE_DISTANCE_M,
                      allow_distant_probes: bool = False,
                      bevel_design_helicity: Optional[int] = None,
                      make_plot: bool = True) -> Dict:
    """Run the full analysis and write the outputs listed in the module docstring."""
    from .configuration import resolve_settings
    settings = resolve_settings(server=server, efit_tree=efit_tree)
    server, efit_tree = settings.server, settings.efit_tree
    out_p = Path(output_dir or f"./output_{shot}")
    out_p.mkdir(parents=True, exist_ok=True)
    t_exp0, t_exp1 = map(float, t_exposure_ms)

    print(f"=== Fetching Langmuir Probe Data for Shot {shot} ===")
    lang = LangmuirFetcher(shot=shot, server=server, gamma_sheath=gamma_sheath, q_source=q_source)
    lang.fetch_probes(probes=probes or DEFAULT_SHELF_PROBES)
    active = {p: d for p, d in lang.data.items()
              if len(d["time_ms"]) > 10 and (
                  np.any(np.isfinite(d["Te_eV"]) & (d["Te_eV"] > 0))
                  or np.any(np.isfinite(d["q_parallel_W_m2"]) & (d["q_parallel_W_m2"] > 0))
              )}
    if len(active) < 2:
        raise RuntimeError(f"Fewer than two active probes for shot {shot}")
    labels = sorted(active, key=lambda p: active[p]["r"])
    r_probes = np.array([active[p]["r"] for p in labels])
    z_probes = np.array([active[p]["z"] for p in labels])
    x_m = r_probes - r_dimes
    print(f"Active probes: {len(labels)}")
    for p, x in zip(labels, x_m):
        print(f"  {p:4s}: R = {active[p]['r']:.4f} m (x = {x*1e3:+6.1f} mm), "
              f"Z = {active[p]['z']:.4f} m, q from {active[p]['q_source']}")

    coverage = probe_coverage(r_probes, z_probes, labels, r_dimes, z_dimes,
                              max_distance_m=max_probe_distance_m, allow_distant=allow_distant_probes)
    print(f"DiMES center from {coverage.source_probes} (nearest {coverage.nearest_distance_m*1e3:.1f} mm)")

    print(f"\n=== Fetching {efit_tree} Equilibrium for Shot {shot} ===")
    efit = EFITFetcher(shot=shot, tree=efit_tree, server=server).fetch()
    bevel = bevel_check(efit.helicity(0.5*(t_exp0 + t_exp1)), bevel_design_helicity, theta_tilt_deg)
    tilt_eff = bevel["effective_tilt_deg"]
    print(f"Field helicity {bevel['helicity']:+d}; bevel orientation {bevel['status']} "
          f"(effective tilt {tilt_eff:+.1f} deg)")

    # ------------------------------------------------------------------
    # 1. Bin-averaged spatiotemporal matrices
    # ------------------------------------------------------------------
    edges = np.arange(t_range_ms[0], t_range_ms[1] + 0.5*dt_ms, dt_ms)
    centers = 0.5*(edges[:-1] + edges[1:])
    t_s = centers/1000.0
    qpar = _binned_matrix(lang, labels, "q_parallel_MW_m2", edges, centers)
    te = _binned_matrix(lang, labels, "Te_eV", edges, centers)
    jsat = _binned_matrix(lang, labels, "Jsat_A_cm2", edges, centers)
    alpha = np.vstack([alpha_time_interpolator(efit, active[p]["r"], active[p]["z"])(centers)
                       for p in labels])
    qperp = qpar*incidence_factor(alpha, tilt_eff)
    qfloor = qpar*np.sin(np.radians(alpha))

    # ------------------------------------------------------------------
    # 2. Exposure-window profile and DiMES-center band
    # ------------------------------------------------------------------
    window = (centers >= t_exp0) & (centers <= t_exp1)
    q25, q75 = np.nanpercentile(qperp[:, window], [25, 75], axis=1)
    df_profile = pd.DataFrame({
        "probe": labels, "R_m": r_probes, "Z_m": z_probes, "x_mm": x_m*1e3,
        "Te_mean_eV": np.nanmean(te[:, window], axis=1),
        "Jsat_parallel_mean_A_cm2": np.nanmean(jsat[:, window], axis=1),
        "alpha_B_mean_deg": np.nanmean(alpha[:, window], axis=1),
        "q_parallel_mean_MW_m2": np.nanmean(qpar[:, window], axis=1),
        "q_perp_floor_mean_MW_m2": np.nanmean(qfloor[:, window], axis=1),
        "q_perp_tilted_mean_MW_m2": np.nanmean(qperp[:, window], axis=1),
        "q_perp_tilted_p25_MW_m2": q25,
        "q_perp_tilted_p75_MW_m2": q75,
        "q_source": [active[p]["q_source"] for p in labels],
    })
    prof_csv = out_p / f"shot_{shot}_radial_profile_exposure.csv"
    df_profile.to_csv(prof_csv, index=False)

    band = center_band(x_m, df_profile["q_perp_tilted_mean_MW_m2"].values, coverage,
                       0.0, sample_half_width_m)

    # ------------------------------------------------------------------
    # 3. DiMES-center time traces
    # ------------------------------------------------------------------
    alpha_c = alpha_time_interpolator(efit, r_dimes, z_dimes)(centers)
    qpar_c = interpolate_at_position(r_probes, qpar, coverage, r_dimes)
    df_center = pd.DataFrame({
        "time_s": t_s, "time_ms": centers,
        "Te_eV": interpolate_at_position(r_probes, te, coverage, r_dimes),
        "Jsat_parallel_A_cm2": interpolate_at_position(r_probes, jsat, coverage, r_dimes),
        "alpha_B_deg": alpha_c,
        "q_parallel_MW_m2": qpar_c,
        "q_perp_tilted_MW_m2": qpar_c*incidence_factor(alpha_c, tilt_eff),
        "q_perp_floor_MW_m2": qpar_c*np.sin(np.radians(alpha_c)),
    })
    ts_csv = out_p / f"shot_{shot}_timetrace_dimes_center.csv"
    df_center.to_csv(ts_csv, index=False)

    # Package-ready inputs: ELM-resolving bins for the source, analysis grid for the profile.
    fine_edges = np.arange(t_range_ms[0], t_range_ms[1] + 0.5*export_dt_ms, export_dt_ms)
    fine_centers = 0.5*(fine_edges[:-1] + fine_edges[1:])
    qpar_fine = interpolate_at_position(
        r_probes, _binned_matrix(lang, labels, "q_parallel_W_m2", fine_edges, fine_centers),
        coverage, r_dimes)
    input_csv = write_thermal_input(out_p / f"shot_{shot}_dimes_thermal_input.csv",
                                    fine_centers/1000.0, qpar_fine,
                                    alpha_time_interpolator(efit, r_dimes, z_dimes)(fine_centers))
    matrix_csv = write_profile_matrix(out_p / f"shot_{shot}_q_parallel_profile_matrix.csv",
                                      t_s, x_m, qpar*1e6)

    center = {k: float(np.nanmean(df_center[k].values[window]))
              for k in ("Te_eV", "Jsat_parallel_A_cm2", "alpha_B_deg", "q_parallel_MW_m2",
                        "q_perp_floor_MW_m2", "q_perp_tilted_MW_m2")}
    summary = {
        "shot": shot, "exposure_window_ms": [t_exp0, t_exp1], "dt_ms": dt_ms,
        "export_dt_ms": export_dt_ms, "theta_tilt_deg": theta_tilt_deg,
        "effective_tilt_deg": tilt_eff, "helicity": bevel["helicity"],
        "bevel_status": bevel["status"], "gamma": gamma_sheath, "q_source": q_source,
        "jsat_convention": JSAT_CONVENTION,
        "dimes": {"R_m": r_dimes, "Z_m": z_dimes, "source_probes": coverage.source_probes,
                  "nearest_probe_distance_m": coverage.nearest_distance_m,
                  "extrapolated": coverage.extrapolated},
        "center_window_means": center,
        "center_q_perp_tilted_band_MW_m2": band,
    }
    summary_json = out_p / f"shot_{shot}_dimes_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2))

    print("\n" + "=" * 72)
    print(f" EXPOSURE-WINDOW MEANS AT DiMES CENTER (R = {r_dimes:.3f} m, Z = {z_dimes:.3f} m)")
    print(f" Window: {t_exp0:.0f} - {t_exp1:.0f} ms | Tilt: {theta_tilt_deg:.1f} deg "
          f"({bevel['status']}) | from {coverage.source_probes}")
    print("=" * 72)
    print(f"  Electron Temperature Te:          {center['Te_eV']:8.2f} eV")
    print(f"  Field-aligned Jsat:               {center['Jsat_parallel_A_cm2']:8.2f} A/cm^2")
    print(f"  Parallel Heat Flux q_parallel:    {center['q_parallel_MW_m2']:8.2f} MW/m^2")
    print(f"  EFIT Grazing Angle alpha_B:       {center['alpha_B_deg']:8.2f} deg")
    print(f"  Floor Incident Heat Flux:         {center['q_perp_floor_MW_m2']:8.2f} MW/m^2")
    print(f"  Tilted Sample Heat Flux (q_perp): {center['q_perp_tilted_MW_m2']:8.2f} MW/m^2")
    print(f"  Interpolation band (q_perp):      {band['low']:.2f} - {band['high']:.2f} MW/m^2")
    print("=" * 72)
    for path in (prof_csv, ts_csv, input_csv, matrix_csv, summary_json):
        print(f"Saved {path}")

    plot_path = None
    if make_plot:
        plot_path = out_p / f"shot_{shot}_dimes_heat_flux_time_evolution.png"
        _plot(shot, t_s, x_m, qpar, qperp, df_profile, df_center, band, (t_exp0, t_exp1),
              sample_half_width_m, holder_radius_m, tilt_eff, plot_path)
        print(f"Saved {plot_path}")

    return {"shot": shot, "summary": summary, "profile": df_profile, "center": df_center,
            "plot_path": plot_path, "prof_csv": prof_csv, "ts_csv": ts_csv,
            "input_csv": input_csv, "matrix_csv": matrix_csv, "summary_json": summary_json}


def _plot(shot, t_s, x_m, qpar, qperp, df_profile, df_center, band, window_ms,
          half_width, holder_radius, tilt_eff, path):
    x_mm = x_m*1e3
    w_mm, h_mm = half_width*1e3, holder_radius*1e3
    t0, t1 = window_ms[0]/1000.0, window_ms[1]/1000.0
    # Figure without pyplot: saving needs no GUI backend.
    fig = Figure(figsize=(15, 12))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.2, 1.0, 1.0], hspace=0.32, wspace=0.25)
    T_mesh, X_mesh = np.meshgrid(t_s, x_mm)

    for col, (data, cmap, label, title) in enumerate((
            (qpar, "inferno", r"$q_\parallel$ [MW/m²]",
             f"DIII-D #{shot}: Parallel Heat Flux $q_\\parallel(x, t)$ (bin means)"),
            (qperp, "turbo", r"Tilted Sample $q_\perp$ [MW/m²]",
             f"Incident Heat Flux on {tilt_eff:.0f}° Tilted Sample $q_\\perp(x, t)$"))):
        ax = fig.add_subplot(gs[0, col])
        finite = data[np.isfinite(data)]
        vmax = float(np.percentile(finite, 98)) if finite.size else 1.0
        if not np.isfinite(vmax) or vmax <= 0.0:
            vmax = 1.0
        mesh = ax.pcolormesh(T_mesh, X_mesh, np.nan_to_num(data), cmap=cmap, shading="auto",
                             vmin=0, vmax=vmax)
        fig.colorbar(mesh, ax=ax, pad=0.02).set_label(label, fontweight="bold")
        ax.axhline(0, color="cyan", ls="--", lw=1.8, label="DiMES Center ($x = 0$)")
        ax.axhspan(-h_mm, h_mm, color="cyan", alpha=0.15, label=f"DiMES Holder (Ø{2*h_mm:.0f} mm)")
        ax.axhspan(-w_mm, w_mm, color="lime", alpha=0.25, label=f"W Sample ({2*w_mm:.1f} mm)")
        for t in (t0, t1):
            ax.axvline(t, color="white", ls=":", lw=1.5)
        ax.set_ylabel("Radial Position $x = R - R_{DiMES}$ [mm]", fontweight="bold")
        ax.set_xlabel("Time [s]", fontweight="bold")
        ax.set_title(title, fontweight="bold")
        if col == 0:
            ax.legend(loc="upper right", fontsize=8.5, framealpha=0.85)

    # Radial profiles: 100 ms averages around snapshot times
    ax3 = fig.add_subplot(gs[1, 0])
    snaps = np.linspace(t0, t1, 6)
    colors = colormaps["plasma"](np.linspace(0.1, 0.9, len(snaps)))
    for ts, color in zip(snaps, colors):
        sel = np.abs(t_s - ts) <= 0.05
        ax3.plot(x_mm, np.nanmean(qperp[:, sel], axis=1), "o-", color=color, lw=1.8, ms=4.5,
                 label=f"t = {ts:.2f} s")
    ax3.axvline(0, color="black", ls="--", lw=1.5, label="DiMES Center")
    ax3.axvspan(-w_mm, w_mm, color="gold", alpha=0.25, label="W Sample")
    ax3.set_xlabel("Radial Position $x$ [mm]", fontweight="bold")
    ax3.set_ylabel(r"Incident $q_\perp$ [MW/m²]", fontweight="bold")
    ax3.set_title("Radial Profiles (100 ms averages)", fontweight="bold")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="upper right", fontsize=8.5, ncol=2)

    # Exposure-window profile with quartile band, floor flux and center band
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.fill_between(x_mm, df_profile["q_perp_tilted_p25_MW_m2"], df_profile["q_perp_tilted_p75_MW_m2"],
                     color="crimson", alpha=0.18, label="Tilted $q_\\perp$ 25–75% range in time")
    ax4.plot(x_mm, df_profile["q_perp_tilted_mean_MW_m2"], "s-", color="crimson", lw=2.2, ms=6,
             label=f"Tilted Sample $q_\\perp$ mean (θ = {tilt_eff:.0f}°)")
    ax4.plot(x_mm, df_profile["q_perp_floor_mean_MW_m2"], "^--", color="blue", lw=1.8,
             label=r"Flat Floor $q_\parallel\sin\alpha_B$ mean")
    if "eich_q0" in band:
        fine = np.linspace(x_m.min(), x_m.max(), 400)
        fit = {k[5:]: v for k, v in band.items() if k.startswith("eich_") and k[5:] in
               ("q0", "x_sep", "lambda_q", "S", "q_bg")}
        ax4.plot(fine*1e3, eich_value(fit, fine), color="gray", lw=1.2, label="Eich fit")
    ax4.errorbar([0], [band["interpolated"]], yerr=[[band["interpolated"]-band["low"]],
                 [band["high"]-band["interpolated"]]], fmt="o", color="red", ms=10, capsize=5,
                 zorder=5, label=f"Center: {band['interpolated']:.2f} MW/m² "
                                 f"[{band['low']:.2f}–{band['high']:.2f}]")
    ax4.axvspan(-h_mm, h_mm, color="cyan", alpha=0.12, label="Graphite Holder")
    ax4.axvspan(-w_mm, w_mm, color="gold", alpha=0.3, label="W Sample")
    ax4.set_xlabel("Radial Position $x$ [mm]", fontweight="bold")
    ax4.set_ylabel(r"Time-Averaged $q_\perp$ [MW/m²]", fontweight="bold")
    ax4.set_title(f"Exposure-Window Profile (t = {t0:.1f} - {t1:.1f} s)", fontweight="bold")
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc="upper right", fontsize=8)

    # Center traces: tilted and floor q_perp share one axis
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.axvspan(t0, t1, color="gray", alpha=0.15, label="Exposure Window")
    ax5.plot(df_center["time_s"], df_center["q_perp_tilted_MW_m2"], color="red", lw=1.4,
             label=f"Tilted sample $q_\\perp$ (θ = {tilt_eff:.0f}°)")
    ax5.plot(df_center["time_s"], df_center["q_perp_floor_MW_m2"], color="purple", lw=1.2,
             label=r"Flat floor $q_\parallel\sin\alpha_B$")
    ax5.set_xlabel("Time [s]", fontweight="bold")
    ax5.set_ylabel(r"Incident $q_\perp$ [MW/m²]", fontweight="bold")
    ax5.set_title("Heat Flux at DiMES Center ($x = 0$, bin means)", fontweight="bold")
    ax5.grid(True, alpha=0.3)
    ax5.legend(loc="upper right", fontsize=8.5)

    ax6 = fig.add_subplot(gs[2, 1])
    ax6.plot(df_center["time_s"], df_center["Te_eV"], color="orangered", lw=1.8, label=r"$T_e(t)$ [eV]")
    ax6.plot(df_center["time_s"], df_center["Jsat_parallel_A_cm2"], color="navy", lw=1.8,
             label=r"$J_{\mathrm{sat},\parallel}(t)$ [A/cm²]")
    ax6.set_xlabel("Time [s]", fontweight="bold")
    ax6.set_ylabel(r"$T_e$ [eV] / $J_{\mathrm{sat}}$ [A/cm²]", fontweight="bold")
    ax6.grid(True, alpha=0.3)
    ax6_twin = ax6.twinx()
    ax6_twin.plot(df_center["time_s"], df_center["alpha_B_deg"], "g--", lw=2.0, label=r"EFIT $\alpha_B(t)$ [°]")
    ax6_twin.set_ylabel(r"Grazing Angle $\alpha_B$ [deg]", color="green", fontweight="bold")
    ax6_twin.tick_params(axis="y", labelcolor="green")
    ax6.set_title("Local Plasma Parameters & Magnetic Grazing Angle", fontweight="bold")
    lines_l, labels_l = ax6.get_legend_handles_labels()
    lines_r, labels_r = ax6_twin.get_legend_handles_labels()
    ax6.legend(lines_l + lines_r, labels_l + labels_r, loc="upper right", fontsize=8.5)

    fig.savefig(path, dpi=200, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description="DiMES heat-flux analysis for one DIII-D shot.")
    parser.add_argument("shot", type=int, nargs="?", default=DEFAULT_SHOT, help="Shot number (default 207742)")
    parser.add_argument("--exposure", type=float, nargs=2, default=(1500.0, 4200.0), metavar=("T0", "T1"),
                        help="Exposure window [ms] (default 1500 4200)")
    parser.add_argument("--range", type=float, nargs=2, default=(500.0, 4600.0), metavar=("T0", "T1"),
                        help="Analysis time range [ms] (default 500 4600)")
    parser.add_argument("--dt-ms", type=float, default=10.0, help="Analysis bin width [ms] (default 10)")
    parser.add_argument("--export-dt-ms", type=float, default=1.0,
                        help="Bin width [ms] of the pfc_thermal input export (default 1)")
    parser.add_argument("--tilt", type=float, default=5.0, help="Bevel tilt [deg] (default 5)")
    parser.add_argument("--gamma", type=float, default=7.0, help="Sheath heat transmission factor (default 7)")
    parser.add_argument("--q-source", choices=Q_SOURCES, default="computed",
                        help="q_parallel from gamma*TEMP*JSAT ('computed') or tree HEATFLUX ('tree', gamma = 7)")
    parser.add_argument("--bevel-helicity", type=int, choices=(-1, 1), default=None,
                        help="sign(Ip*F) the bevel was machined to face; checks orientation")
    parser.add_argument("--allow-distant-probes", action="store_true",
                        help="Use the nearest probe even if distant (flagged)")
    parser.add_argument("--outdir", type=str, default=None, help="Output directory (default ./output_<shot>)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        run_shot_analysis(args.shot, t_exposure_ms=args.exposure, t_range_ms=args.range, dt_ms=args.dt_ms,
                          export_dt_ms=args.export_dt_ms, output_dir=args.outdir, theta_tilt_deg=args.tilt,
                          gamma_sheath=args.gamma, q_source=args.q_source,
                          bevel_design_helicity=args.bevel_helicity,
                          allow_distant_probes=args.allow_distant_probes)
    except ProbeCoverageError as exc:
        raise SystemExit(f"Probe coverage error: {exc}")
    except RuntimeError as exc:
        raise SystemExit(str(exc))


if __name__ == "__main__":
    main()
