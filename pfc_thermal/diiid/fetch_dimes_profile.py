"""
fetch_dimes_profile.py
======================
Unified pipeline combining DIII-D Langmuir probes (shelf S-probes and floor F-probes)
with EFIT01 equilibria to produce:
1. Radial profile of parallel heat flux q_parallel(R).
2. Magnetic grazing angle alpha_B(R) at each probe.
3. Floor perpendicular heat flux: q_perp_floor(R) = q_parallel(R) * sin(alpha_B(R)).
4. Tilted-sample heat flux: q_perp_sample(R) = q_parallel(R) * max(0, sin(alpha_B(R) + theta)).
5. Values and a time trace at the DiMES center (R = 1.486 m, Z = -1.249 m), interpolated
   between the bracketing probes on the DiMES surface.

Probe q_parallel = gamma * Te * JSAT uses the field-aligned tree JSAT (q_source='tree'
uses the tree HEATFLUX node instead, which fixes gamma = 7). If no probe on
the DiMES surface brackets or lies near DiMES, the pipeline stops with
ProbeCoverageError unless allow_distant_probes=True.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from .export import write_thermal_input
from .diagnostics.efit import (
    DIMES_R_NOMINAL,
    DIMES_Z_NOMINAL,
    EFITFetcher,
)
from .diagnostics.langmuir import DEFAULT_DIMES_PROBES, Q_SOURCES, LangmuirFetcher
from .processing import (
    MAX_PROBE_DISTANCE_M,
    ProbeCoverageError,
    bevel_check,
    bin_average,
    fill_gaps,
    incidence_factor,
    interpolate_at_position,
    probe_coverage,
)

logger = logging.getLogger(__name__)


@dataclass
class DiMESProfileResult:
    """Dataclass holding combined Langmuir and EFIT profile results."""

    shot: int
    t_min_ms: float
    t_max_ms: float
    theta_tilt_deg: float
    df_profile: pd.DataFrame
    # Scalar values at the DiMES center
    r_dimes: float = DIMES_R_NOMINAL
    z_dimes: float = DIMES_Z_NOMINAL
    Te_dimes_eV: float = np.nan
    ne_dimes_m3: float = np.nan
    Jsat_dimes_A_cm2: float = np.nan
    q_parallel_dimes_MW_m2: float = np.nan
    alpha_B_dimes_deg: float = np.nan
    q_perp_floor_dimes_MW_m2: float = np.nan
    q_perp_tilted_dimes_MW_m2: float = np.nan
    df_timetrace_dimes: Optional[pd.DataFrame] = None
    # Provenance of the DiMES values
    source_probes: str = ""
    nearest_probe_distance_m: float = np.nan
    extrapolated: bool = False
    helicity: int = 0
    bevel_status: str = "unchecked"
    effective_tilt_deg: float = np.nan

    def summary(self) -> str:
        """Format an executive text summary of the results."""
        lines = [
            "=" * 72,
            f" DiMES EXPOSURE HEAT FLUX PROFILE - DIII-D SHOT #{self.shot}",
            f" Averaging Window: {self.t_min_ms:.0f} - {self.t_max_ms:.0f} ms | Tilt: {self.theta_tilt_deg:.1f} deg",
            "=" * 72,
            f" Conditions at DiMES Center (R = {self.r_dimes:.3f} m, Z = {self.z_dimes:.3f} m):",
            f"  Source probes:                  {self.source_probes} "
            f"(nearest {self.nearest_probe_distance_m*1e3:.1f} mm)",
        ]
        if self.extrapolated:
            lines.append("  WARNING: DiMES values are EXTRAPOLATED from a distant probe.")
        lines += [
            f"  Electron Temperature Te:        {self.Te_dimes_eV:8.2f} eV",
            f"  Field-aligned Jsat:             {self.Jsat_dimes_A_cm2:8.2f} A/cm^2",
            f"  Plasma Density ne:             {self.ne_dimes_m3:8.2e} m^-3",
            f"  Parallel Heat Flux q_parallel:  {self.q_parallel_dimes_MW_m2:8.2f} MW/m^2",
            f"  Magnetic Grazing Angle alpha_B: {self.alpha_B_dimes_deg:8.2f} deg",
            f"  Field helicity sign(Ip*F):      {self.helicity:+d} | bevel orientation: {self.bevel_status}",
            f"  Total Incident Angle (alpha+theta_eff): {(self.alpha_B_dimes_deg + self.effective_tilt_deg):8.2f} deg",
            "-" * 72,
            f"  Perpendicular Heat Flux (Flat Floor):    {self.q_perp_floor_dimes_MW_m2:8.2f} MW/m^2",
            f"  Perpendicular Heat Flux (Tilted Sample): {self.q_perp_tilted_dimes_MW_m2:8.2f} MW/m^2",
            "=" * 72,
        ]
        return "\n".join(lines)


def alpha_time_interpolator(efit_fetcher: EFITFetcher, r: float, z: float):
    """alpha_B(t_ms) at (r, z); NaN outside the EFIT time range (no extrapolation)."""
    df = efit_fetcher.get_time_series_at_point(r=r, z=z)
    if len(df) < 2:
        value = float(df["alpha_B_deg"].iloc[0]) if len(df) else np.nan
        return lambda t: np.full(np.shape(t), value)
    return interp1d(df["time_ms"].values, df["alpha_B_deg"].values, kind="linear",
                    bounds_error=False, fill_value=np.nan)


def get_dimes_exposure_profile(
    shot: int,
    t_min_ms: float = 2500.0,
    t_max_ms: float = 4000.0,
    theta_tilt_deg: float = 5.0,
    probes: Optional[List[str]] = None,
    efit_tree: Optional[str] = None,
    server: Optional[str] = None,
    r_dimes: float = DIMES_R_NOMINAL,
    z_dimes: float = DIMES_Z_NOMINAL,
    gamma_sheath: float = 7.0,
    q_source: str = "computed",
    compute_timetrace: bool = True,
    dt_ms: float = 1.0,
    max_probe_distance_m: float = MAX_PROBE_DISTANCE_M,
    allow_distant_probes: bool = False,
    bevel_design_helicity: Optional[int] = None,
) -> DiMESProfileResult:
    """
    Fetch Langmuir probe and EFIT data to compute radial heat flux profiles and
    the perpendicular heat flux incident on the DiMES sample.

    Parameters
    ----------
    shot : DIII-D shot number.
    t_min_ms, t_max_ms : Averaging window [ms].
    theta_tilt_deg : Sample toroidal bevel tilt [deg] (default: 5.0 deg).
    probes : Langmuir probes to query (default: floor F-1 to F-11 and shelf S-1 to S20).
    efit_tree, server : EFIT MDSplus tree and server.
    r_dimes, z_dimes : DiMES center [m] (default R = 1.486 m on the shelf at Z = -1.249 m).
    gamma_sheath : Sheath heat transmission coefficient (default: 7.0).
    q_source : 'computed' (gamma_sheath * TEMP * JSAT) or 'tree' (HEATFLUX node, gamma = 7).
    compute_timetrace : Also compute the time trace at DiMES.
    dt_ms : Bin width [ms] of the bin-averaged time trace (default 1 ms, the probe rate).
    max_probe_distance_m : Largest acceptable distance to the nearest same-surface probe
        when DiMES is not bracketed (default 10 mm).
    allow_distant_probes : Use the nearest probe even when it is distant or on another
        surface; results are flagged as extrapolated.
    bevel_design_helicity : sign(Ip*F) the bevel was machined for; None leaves the
        orientation unchecked. A mismatch uses a tilt of -theta (usually shadowed).
    """
    if probes is None:
        probes = DEFAULT_DIMES_PROBES

    t_mid_ms = 0.5 * (t_min_ms + t_max_ms)

    # 1. Fetch Langmuir probe data
    logger.info("Fetching Langmuir data for shot %d...", shot)
    lang_fetcher = LangmuirFetcher(shot=shot, server=server, gamma_sheath=gamma_sheath,
                                   q_source=q_source)
    lang_fetcher.fetch_probes(probes=probes)

    if not lang_fetcher.data:
        raise RuntimeError(f"No active Langmuir probe data found for shot {shot} with probes {probes}")

    # Compute radial profile
    df_lp = lang_fetcher.get_radial_profile(t_start_ms=t_min_ms, t_end_ms=t_max_ms, probes=probes)
    if df_lp.empty:
        raise RuntimeError(f"Langmuir radial profile is empty for shot {shot} in window [{t_min_ms}, {t_max_ms}] ms")
    df_lp = df_lp.sort_values("r_m").reset_index(drop=True)

    # 2. Coverage of the DiMES position by probes on its surface
    coverage = probe_coverage(df_lp["r_m"].values, df_lp["z_m"].values, list(df_lp["probe"]),
                              r_dimes, z_dimes, max_distance_m=max_probe_distance_m,
                              allow_distant=allow_distant_probes)

    # 3. Fetch EFIT equilibrium
    logger.info("Fetching EFIT equilibrium (%s) for shot %d...", efit_tree, shot)
    efit_fetcher = EFITFetcher(shot=shot, tree=efit_tree, server=server)
    efit_fetcher.fetch()

    # Magnetic angles at each probe's own (R, Z)
    b_res = efit_fetcher.calculate_bfield(r=df_lp["r_m"].values, z=df_lp["z_m"].values, time_ms=t_mid_ms)
    alpha_b_deg = np.atleast_1d(b_res["alpha_B_deg"])

    bevel = bevel_check(efit_fetcher.helicity(t_mid_ms), bevel_design_helicity, theta_tilt_deg)
    tilt_eff = bevel["effective_tilt_deg"]

    # 4. Combine profiles and calculate perpendicular heat fluxes
    df_combined = df_lp.copy()
    df_combined["x_dimes_m"] = df_combined["r_m"] - r_dimes
    df_combined["x_dimes_mm"] = (df_combined["r_m"] - r_dimes) * 1000.0
    df_combined["alpha_B_deg"] = alpha_b_deg
    df_combined["alpha_B_rad"] = np.radians(alpha_b_deg)
    df_combined["theta_tilt_deg"] = theta_tilt_deg
    df_combined["effective_tilt_deg"] = tilt_eff
    df_combined["q_perp_floor_MW_m2"] = df_combined["q_parallel_MW_m2"] * np.sin(np.radians(alpha_b_deg))
    df_combined["q_perp_tilted_MW_m2"] = df_combined["q_parallel_MW_m2"] * incidence_factor(alpha_b_deg, tilt_eff)

    # 5. Conditions at the DiMES center
    alpha_d = float(efit_fetcher.calculate_bfield(r=r_dimes, z=z_dimes, time_ms=t_mid_ms)["alpha_B_deg"])
    r_arr = df_combined["r_m"].values

    def _interp_val(key: str) -> float:
        value = float(interpolate_at_position(r_arr, df_combined[key].values, coverage, r_dimes))
        return max(0.0, value) if np.isfinite(value) else np.nan

    Te_d = _interp_val("Te_eV")
    ne_d = _interp_val("ne_m3")
    Jsat_d = _interp_val("Jsat_A_cm2")
    q_par_d = _interp_val("q_parallel_MW_m2")
    q_perp_floor_d = q_par_d * np.sin(np.radians(alpha_d))
    q_perp_tilted_d = q_par_d * float(incidence_factor(alpha_d, tilt_eff))

    # 6. Bin-averaged time trace at DiMES from the same source probes
    df_tt = None
    if compute_timetrace:
        edges = np.arange(t_min_ms, t_max_ms + 0.5*dt_ms, dt_ms)
        centers = 0.5 * (edges[:-1] + edges[1:])
        labels = list(df_combined["probe"])
        rows = {}
        for key in ("q_parallel_MW_m2", "Te_eV", "Jsat_A_cm2"):
            matrix = np.zeros((len(labels), len(centers)))
            for i, label in enumerate(labels):
                pdata = lang_fetcher.data[label]
                binned = bin_average(pdata["time_ms"], pdata[key], edges)
                matrix[i] = fill_gaps(binned, centers, pdata["time_ms"][0], pdata["time_ms"][-1])
            rows[key] = interpolate_at_position(r_arr, matrix, coverage, r_dimes)
        alpha_ts = alpha_time_interpolator(efit_fetcher, r_dimes, z_dimes)(centers)
        q_sub = rows["q_parallel_MW_m2"]
        df_tt = pd.DataFrame({
            "time_s": centers / 1000.0,
            "time_ms": centers,
            "Te_eV": rows["Te_eV"],
            "Jsat_A_cm2": rows["Jsat_A_cm2"],
            "q_parallel_MW_m2": q_sub,
            "alpha_B_deg": alpha_ts,
            "q_perp_floor_MW_m2": q_sub * np.sin(np.radians(alpha_ts)),
            "q_perp_tilted_MW_m2": q_sub * incidence_factor(alpha_ts, tilt_eff),
        })

    return DiMESProfileResult(
        shot=shot,
        t_min_ms=t_min_ms,
        t_max_ms=t_max_ms,
        theta_tilt_deg=theta_tilt_deg,
        df_profile=df_combined,
        r_dimes=r_dimes,
        z_dimes=z_dimes,
        Te_dimes_eV=Te_d,
        ne_dimes_m3=ne_d,
        Jsat_dimes_A_cm2=Jsat_d,
        q_parallel_dimes_MW_m2=q_par_d,
        alpha_B_dimes_deg=alpha_d,
        q_perp_floor_dimes_MW_m2=q_perp_floor_d,
        q_perp_tilted_dimes_MW_m2=q_perp_tilted_d,
        df_timetrace_dimes=df_tt,
        source_probes=coverage.source_probes,
        nearest_probe_distance_m=coverage.nearest_distance_m,
        extrapolated=coverage.extrapolated,
        helicity=bevel["helicity"],
        bevel_status=bevel["status"],
        effective_tilt_deg=tilt_eff,
    )


def plot_dimes_profile(
    res: DiMESProfileResult,
    output_path: Optional[Union[str, Path]] = None,
) -> None:
    """Generate a 3-panel figure of the combined profile."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 11))
    ax1, ax2, ax3 = fig.subplots(3, 1, sharex=True)
    df = res.df_profile

    # Panel 1: Te and Jsat
    ax1.errorbar(df["r_m"], df["Te_eV"], yerr=df.get("Te_std", 0.0), fmt="o-",
                 color="crimson", lw=1.8, label=r"$T_e$ [eV]")
    ax1.set_ylabel("Electron Temperature $T_e$ [eV]", color="crimson", fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="crimson")
    ax1.grid(True, alpha=0.3)

    ax1_r = ax1.twinx()
    ax1_r.errorbar(df["r_m"], df["Jsat_A_cm2"], yerr=df.get("Jsat_std", 0.0), fmt="s--",
                   color="navy", lw=1.8, label=r"$J_{\mathrm{sat}}$ [A/cm²]")
    ax1_r.set_ylabel(r"Field-aligned $J_{\mathrm{sat}}$ [A/cm²]", color="navy", fontweight="bold")
    ax1_r.tick_params(axis="y", labelcolor="navy")
    ax1.axvline(res.r_dimes, color="gray", ls=":", lw=1.5, label="DiMES Center")
    ax1.set_title(
        f"DIII-D #{res.shot} Langmuir Profile near DiMES (t = {res.t_min_ms:.0f} - {res.t_max_ms:.0f} ms)",
        fontweight="bold",
    )

    # Panel 2: Parallel heat flux and EFIT grazing angle
    ax2.errorbar(df["r_m"], df["q_parallel_MW_m2"], yerr=df.get("q_parallel_std", 0.0), fmt="D-",
                 color="darkmagenta", lw=2.0, label=r"$q_\parallel$ [MW/m²]")
    ax2.set_ylabel(r"$q_\parallel$ [MW/m²]", color="darkmagenta", fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="darkmagenta")
    ax2.grid(True, alpha=0.3)

    ax2_r = ax2.twinx()
    ax2_r.plot(df["r_m"], df["alpha_B_deg"], "o--", color="darkorange", lw=2.0, label=r"$\alpha_B$ [deg]")
    ax2_r.set_ylabel(r"Magnetic Grazing Angle $\alpha_B$ [°]", color="darkorange", fontweight="bold")
    ax2_r.tick_params(axis="y", labelcolor="darkorange")
    ax2.axvline(res.r_dimes, color="gray", ls=":", lw=1.5)

    # Panel 3: Perpendicular incident heat fluxes
    ax3.plot(df["r_m"], df["q_perp_floor_MW_m2"], "b^--", lw=2.0,
             label=r"Flat Divertor Floor: $q_\parallel \sin(\alpha_B)$")
    ax3.plot(df["r_m"], df["q_perp_tilted_MW_m2"], "rs-", lw=2.5,
             label=f"DiMES Tilted Sample (θ={res.effective_tilt_deg:.1f}°): "
                   r"$q_\parallel \sin(\alpha_B + \theta)$")
    ax3.axvline(res.r_dimes, color="gray", ls=":", lw=1.5, label=f"DiMES Center ({res.r_dimes:.3f} m)")
    label = f"DiMES center: {res.q_perp_tilted_dimes_MW_m2:.2f} MW/m²"
    if res.extrapolated:
        label += " (EXTRAPOLATED)"
    ax3.scatter([res.r_dimes], [res.q_perp_tilted_dimes_MW_m2], color="red", s=120, zorder=5, label=label)
    ax3.set_xlabel("Major Radius $R$ [m]", fontweight="bold")
    ax3.set_ylabel(r"Incident $q_\perp$ [MW/m²]", fontweight="bold")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="upper right", framealpha=0.9)

    fig.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=200)
        logger.info("Saved profile figure to %s", output_path)


def main():
    parser = argparse.ArgumentParser(
        description="Unified DIII-D Langmuir probe + EFIT heat flux profile pipeline for DiMES."
    )
    parser.add_argument("shot", type=int, help="DIII-D shot number (e.g. 207742)")
    parser.add_argument("--tmin", type=float, default=2500.0, help="Window start [ms] (default: 2500)")
    parser.add_argument("--tmax", type=float, default=4000.0, help="Window end [ms] (default: 4000)")
    parser.add_argument("--tilt", type=float, default=5.0, help="Sample toroidal bevel tilt [deg] (default: 5.0)")
    parser.add_argument("--tree", type=str, default=None, help="EFIT tree (from local settings by default)")
    parser.add_argument("--server", type=str, default=None, help="MDSplus server (from local settings by default)")
    parser.add_argument("--gamma", type=float, default=7.0, help="Sheath heat transmission factor (default: 7.0)")
    parser.add_argument("--q-source", choices=Q_SOURCES, default="computed",
                        help="q_parallel from gamma*TEMP*JSAT ('computed') or tree HEATFLUX ('tree', gamma = 7)")
    parser.add_argument("--dt-ms", type=float, default=1.0, help="Time-trace bin width [ms] (default: 1)")
    parser.add_argument("--max-probe-distance-mm", type=float, default=MAX_PROBE_DISTANCE_M*1e3,
                        help="Largest distance to the nearest probe when DiMES is not bracketed (default: 10)")
    parser.add_argument("--allow-distant-probes", action="store_true",
                        help="Use the nearest probe even if distant or on another surface (flagged)")
    parser.add_argument("--bevel-helicity", type=int, choices=(-1, 1), default=None,
                        help="sign(Ip*F) the bevel was machined to face; checks orientation")
    parser.add_argument("--outdir", type=str, default="./output_dimes", help="Output directory")
    parser.add_argument("--plot", action="store_true", help="Generate profile and trace plots")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        res = get_dimes_exposure_profile(
            shot=args.shot,
            t_min_ms=args.tmin,
            t_max_ms=args.tmax,
            theta_tilt_deg=args.tilt,
            efit_tree=args.tree,
            server=args.server,
            gamma_sheath=args.gamma,
            q_source=args.q_source,
            dt_ms=args.dt_ms,
            max_probe_distance_m=args.max_probe_distance_mm/1e3,
            allow_distant_probes=args.allow_distant_probes,
            bevel_design_helicity=args.bevel_helicity,
        )
    except ProbeCoverageError as exc:
        raise SystemExit(f"Probe coverage error: {exc}")
    except RuntimeError as exc:
        raise SystemExit(str(exc))

    print("\n" + res.summary())

    out_p = Path(args.outdir)
    out_p.mkdir(parents=True, exist_ok=True)

    prof_csv = out_p / f"shot_{args.shot}_dimes_radial_profile.csv"
    res.df_profile.to_csv(prof_csv, index=False)
    print(f"\nSaved radial profile CSV: {prof_csv}")

    if res.df_timetrace_dimes is not None:
        tt = res.df_timetrace_dimes
        tt_csv = out_p / f"shot_{args.shot}_dimes_timetrace.csv"
        tt.to_csv(tt_csv, index=False)
        print(f"Saved DiMES time-trace CSV: {tt_csv}")
        input_csv = write_thermal_input(out_p / f"shot_{args.shot}_dimes_thermal_input.csv",
                                        tt["time_s"], tt["q_parallel_MW_m2"]*1e6, tt["alpha_B_deg"])
        print(f"Saved pfc_thermal input CSV: {input_csv}")

    if args.plot:
        plot_path = out_p / f"shot_{args.shot}_dimes_exposure_profile.png"
        plot_dimes_profile(res, output_path=plot_path)
        print(f"Saved exposure profile plot: {plot_path}")


if __name__ == "__main__":
    main()
