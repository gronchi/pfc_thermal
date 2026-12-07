"""
Fetch time series and radial profiles from the DIII-D fixed Langmuir probes on the
lower divertor floor (F-probes) and shelf (S-probes) around the DiMES port
(R ≈ 1.486 m, Z ≈ -1.249 m).

Tree conventions, verified against shot 207742 (probe S-6 = PROBE_017):
- TIME [ms]; TEMP [eV]; JSAT [A/cm²]; ANGLE [deg]; AREA [cm²]; ISAT [A]; R, Z [m].
- JSAT = |ISAT|/AREA and AREA follows sin(ANGLE): JSAT is a field-aligned current
  density, so q_parallel = gamma * Te * JSAT with no 1/sin(alpha) factor.
- HEATFLUX [kW/cm²] is the tree's parallel heat flux and equals 7 * TEMP * JSAT:
  gamma = 7 is fixed in the tree. By default (q_source='computed') q_parallel is
  computed from TEMP and JSAT with the requested gamma, which reproduces HEATFLUX for
  gamma = 7. q_source='tree' uses HEATFLUX directly. Either way, a probe whose
  HEATFLUX is not 7 * TEMP * JSAT is reported with a warning.
- DENS is labeled '10^12 cm-3' but holds plain cm^-3 values (median ~1.5e13).
"""

from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# Normalization of tree JSAT (see module docstring); pass to pfc_thermal as jsat_convention.
JSAT_CONVENTION = "parallel"
# Gamma used by the tree HEATFLUX node.
TREE_HEATFLUX_GAMMA = 7.0
# Sources of q_parallel: 'computed' = gamma*TEMP*JSAT, 'tree' = HEATFLUX node.
Q_SOURCES = ("computed", "tree")
# Relative deviation of HEATFLUX/(TEMP*JSAT) from TREE_HEATFLUX_GAMMA that triggers a warning.
TREE_GAMMA_TOLERANCE = 0.01
# Plausible sheath-edge densities [m^-3]; values outside indicate a unit error.
DENSITY_SANITY_RANGE_M3 = (1.0e16, 1.0e22)

# Standard floor probes covering the lower divertor floor
DEFAULT_FLOOR_PROBES = [f"F-{i}" for i in range(1, 12)]
# Standard divertor shelf probes spanning directly across DiMES (R ≈ 1.486 m).
# Tree labels have a hyphen below 10 only (S-1 ... S-9, S10 ... S20).
DEFAULT_SHELF_PROBES = [f"S-{i}" for i in range(1, 10)] + [f"S{i}" for i in range(10, 21)]
# Combined probes surrounding DiMES region
DEFAULT_DIMES_PROBES = DEFAULT_FLOOR_PROBES + DEFAULT_SHELF_PROBES

def clean_time_series(
    t: np.ndarray,
    *signals: Optional[np.ndarray]
) -> Tuple[np.ndarray, ...]:
    """
    Keep finite, strictly increasing samples; drop digitizer dead time and glitches.

    An isolated forward timestamp spike is removed first, so that a single bad
    sample does not discard the rest of the shot. Remaining samples are kept only
    when their time exceeds every earlier kept time, which removes trailing
    dead-time blocks (repeated or reset timestamps). Signals shorter than t are
    returned unchanged.
    """
    t = np.asarray(t, float)
    n = len(t)
    keep = np.isfinite(t)
    # Isolated forward spikes: t[i] above both neighbors while the neighbors are ordered.
    if n >= 3:
        mid = np.arange(1, n-1)
        spike = (t[mid] > t[mid+1]) & (t[mid-1] < t[mid+1])
        keep[mid[spike]] = False
    last = -np.inf
    for i in np.flatnonzero(keep):
        if t[i] > last:
            last = t[i]
        else:
            keep[i] = False
    dropped = n - int(keep.sum())
    if dropped:
        logger.info("Dropped %d non-monotonic or non-finite samples of %d", dropped, n)
    cleaned = [sig[keep] if sig is not None and len(sig) == n else sig for sig in signals]
    return (t[keep], *cleaned)


class LangmuirFetcher:
    """
    Interface for querying fixed Langmuir probe signals from DIII-D MDSplus.
    """

    def __init__(
        self,
        shot: int,
        server: Optional[str] = None,
        gamma_sheath: float = 7.0,
        q_source: str = "computed",
    ):
        """
        q_source : 'computed' (gamma_sheath * TEMP * JSAT, default) or 'tree' (the
            HEATFLUX node, which fixes gamma = 7; gamma_sheath must then be 7).
            Probes without HEATFLUX fall back to the computed value, and probes
            without TEMP/JSAT use HEATFLUX scaled by gamma_sheath / 7.
        """
        if server is None:
            from ..configuration import resolve_settings
            server = resolve_settings().server
        if q_source not in Q_SOURCES:
            raise ValueError(f"q_source must be one of {Q_SOURCES}, got '{q_source}'")
        if q_source == "tree" and not np.isclose(gamma_sheath, TREE_HEATFLUX_GAMMA):
            raise ValueError(f"q_source='tree' uses the tree's gamma = {TREE_HEATFLUX_GAMMA:g}; "
                             f"use q_source='computed' for gamma_sheath = {gamma_sheath:g}")
        self.shot = shot
        self.server = server
        self.gamma_sheath = gamma_sheath
        self.q_source = q_source
        self.data: Dict[str, Dict[str, np.ndarray]] = {}

    @staticmethod
    def _signal(conn, node: str, length: int) -> Optional[np.ndarray]:
        """Fetch a 1D signal matching the time base, or None."""
        try:
            values = np.asarray(conn.get(node).data(), dtype=float).ravel()
        except Exception:
            return None
        return values if len(values) == length else None

    @staticmethod
    def _tree_gamma(label: str, te: Optional[np.ndarray], jsat_si: Optional[np.ndarray],
                    q_tree: Optional[np.ndarray]) -> float:
        """Median HEATFLUX / (TEMP * JSAT); warns when it is not the tree's gamma = 7."""
        if te is None or jsat_si is None or q_tree is None:
            return np.nan
        product = te * jsat_si
        good = np.isfinite(product) & np.isfinite(q_tree) & (product > 0) & (q_tree > 0)
        if not np.any(good):
            return np.nan
        gamma = float(np.median(q_tree[good] / product[good]))
        if abs(gamma / TREE_HEATFLUX_GAMMA - 1.) > TREE_GAMMA_TOLERANCE:
            warnings.warn(f"Probe {label}: tree HEATFLUX = {gamma:.3g} * TEMP * JSAT (median), not "
                          f"{TREE_HEATFLUX_GAMMA:g} * TEMP * JSAT; HEATFLUX and the computed q_parallel differ.")
        return gamma

    def fetch_probes(
        self,
        probes: Optional[List[str]] = None,
        max_probe_index: int = 108
    ) -> Dict[str, Dict[str, np.ndarray]]:
        """
        Fetch data for specified probe labels (e.g. ['S-6', 'S-7', ...]).
        If probes is None, defaults to DEFAULT_DIMES_PROBES (floor and shelf).
        """
        try:
            import MDSplus
        except ImportError:
            raise ImportError("MDSplus python package is required to fetch Langmuir data from DIII-D.")

        target_probes = probes or DEFAULT_DIMES_PROBES

        logger.info("Connecting to MDSplus server %s, tree 'LANGMUIR', shot %d", self.server, self.shot)
        conn = MDSplus.Connection(self.server)
        try:
            conn.openTree("LANGMUIR", self.shot)
        except Exception as e:
            raise ConnectionError(f"Could not open 'LANGMUIR' tree for shot {self.shot} on {self.server}: {e}")

        found_data = {}
        try:
            for idx in range(1, max_probe_index + 1):
                pname = f"\\LANGMUIR::TOP.PROBE_{idx:03d}"
                try:
                    raw_label = conn.get(f"{pname}:LABEL").data()
                    if isinstance(raw_label, bytes):
                        raw_label = raw_label.decode("ascii")
                    label = str(raw_label).strip()
                except Exception:
                    continue

                if target_probes and (label not in target_probes and "all" not in target_probes):
                    continue

                try:
                    pnum = int(conn.get(f"{pname}:PNUM").data())
                except Exception:
                    pnum = 0

                # Read the coordinates for this probe and shot.
                try:
                    r_val = float(conn.get(f"{pname}:R").data())
                    z_val = float(conn.get(f"{pname}:Z").data())
                except Exception:
                    r_val, z_val = 0.0, 0.0

                if not np.isfinite(r_val) or not np.isfinite(z_val) or r_val <= 0.1:
                    logger.warning("Probe %s has no usable coordinates; skipped", label)
                    continue

                # Signals
                try:
                    t = np.asarray(conn.get(f"{pname}:TIME").data(), dtype=float).ravel()
                except Exception:
                    continue
                if len(t) == 0:
                    continue

                te = self._signal(conn, f"{pname}:TEMP", len(t))  # [eV]
                jsat_cm2 = self._signal(conn, f"{pname}:JSAT", len(t))  # [A/cm²], field-aligned
                dens_cm3 = self._signal(conn, f"{pname}:DENS", len(t))  # [cm^-3] despite its label
                vpot = self._signal(conn, f"{pname}:POT", len(t))  # [V]
                angle = self._signal(conn, f"{pname}:ANGLE", len(t))  # [deg]
                hf_kw_cm2 = self._signal(conn, f"{pname}:HEATFLUX", len(t))  # [kW/cm²] = 7*Te*Jsat

                jsat_si = None if jsat_cm2 is None else jsat_cm2 * 1.0e4  # A/cm² -> A/m²
                dens_si = None if dens_cm3 is None else dens_cm3 * 1.0e6  # cm^-3 -> m^-3
                q_tree = None if hf_kw_cm2 is None else hf_kw_cm2 * 1.0e7  # kW/cm² -> W/m²

                tree_gamma = self._tree_gamma(label, te, jsat_si, q_tree)
                if self.q_source == "tree" and q_tree is not None:
                    q_parallel = np.maximum(q_tree, 0.)
                    q_source = "tree_heatflux"
                elif te is not None and jsat_si is not None:
                    # Field-aligned sheath heat flux with the requested gamma; Te, Jsat clipped at 0.
                    q_parallel = self.gamma_sheath * np.maximum(te, 0.) * np.maximum(jsat_si, 0.)
                    q_source = "computed"
                elif q_tree is not None:
                    q_parallel = np.maximum(q_tree, 0.) * (self.gamma_sheath / TREE_HEATFLUX_GAMMA)
                    q_source = "tree_heatflux_scaled"
                else:
                    logger.warning("Probe %s has neither TEMP/JSAT nor HEATFLUX; skipped", label)
                    continue

                nan = np.full_like(t, np.nan)
                signals = [x if x is not None else nan
                           for x in (te, jsat_si, dens_si, vpot, angle, q_tree)]
                (t_clean, te_c, jsat_c, dens_c, vpot_c, angle_c, qtree_c,
                 qpar_c) = clean_time_series(t, *signals, q_parallel)

                found_data[label] = {
                    "mds_index": idx,
                    "pnum": pnum,
                    "r": r_val,
                    "z": z_val,
                    "time_ms": t_clean,
                    "time_s": t_clean / 1000.0,
                    "Te_eV": te_c,
                    "Jsat_A_m2": jsat_c,
                    "Jsat_A_cm2": jsat_c / 1.0e4,
                    "ne_m3": dens_c,
                    "Vpot_V": vpot_c,
                    "angle_tree_deg": angle_c,
                    "q_parallel_W_m2": qpar_c,
                    "q_parallel_MW_m2": qpar_c / 1.0e6,
                    "q_parallel_tree_W_m2": qtree_c,
                    "q_source": q_source,
                    "gamma": TREE_HEATFLUX_GAMMA if q_source == "tree_heatflux" else self.gamma_sheath,
                    "tree_gamma": tree_gamma,
                }
                finite_ne = dens_c[np.isfinite(dens_c) & (dens_c > 0)]
                if len(finite_ne):
                    median_ne = float(np.median(finite_ne))
                    low, high = DENSITY_SANITY_RANGE_M3
                    if not low <= median_ne <= high:
                        warnings.warn(f"Probe {label}: median density {median_ne:.3g} m^-3 is outside "
                                      f"{low:.0e}-{high:.0e} m^-3; check DENS units.")
                logger.info("Fetched probe %s (idx %d, R=%.3f m, q from %s): %d valid points",
                            label, idx, r_val, q_source, len(t_clean))
        finally:
            conn.closeTree("LANGMUIR", self.shot)
        self.data = found_data
        return found_data

    def get_radial_profile(
        self,
        t_start_ms: float,
        t_end_ms: float,
        probes: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Compute time-averaged radial profile across active probes between t_start_ms and t_end_ms.

        Means use every raw sample in the window. Returns a DataFrame sorted by R with
        columns ['probe', 'r_m', 'z_m', 'Te_eV', 'Te_std', 'Jsat_A_cm2', 'Jsat_std',
        'ne_m3', 'ne_std', 'q_parallel_MW_m2', 'q_parallel_std', 'count', 'q_source'].
        """
        if not self.data:
            self.fetch_probes(probes=probes)

        records = []
        for label, pdata in self.data.items():
            if probes and "all" not in probes and label not in probes:
                continue
            t = pdata["time_ms"]
            mask = (t >= t_start_ms) & (t <= t_end_ms)
            if not np.any(mask):
                continue

            te_sub = pdata["Te_eV"][mask]
            jsat_sub = pdata["Jsat_A_cm2"][mask]
            ne_sub = pdata["ne_m3"][mask]
            qpar_sub = pdata["q_parallel_MW_m2"][mask]

            records.append({
                "probe": label,
                "r_m": pdata["r"],
                "z_m": pdata["z"],
                "Te_eV": float(np.nanmean(te_sub)),
                "Te_std": float(np.nanstd(te_sub)),
                "Jsat_A_cm2": float(np.nanmean(jsat_sub)),
                "Jsat_std": float(np.nanstd(jsat_sub)),
                "ne_m3": float(np.nanmean(ne_sub)) if np.any(np.isfinite(ne_sub)) else np.nan,
                "ne_std": float(np.nanstd(ne_sub)) if np.any(np.isfinite(ne_sub)) else np.nan,
                "q_parallel_MW_m2": float(np.nanmean(qpar_sub)),
                "q_parallel_std": float(np.nanstd(qpar_sub)),
                "count": int(np.sum(mask)),
                "q_source": pdata.get("q_source", "computed"),
            })

        df_prof = pd.DataFrame(records)
        if not df_prof.empty:
            df_prof = df_prof.sort_values("r_m").reset_index(drop=True)
        return df_prof

    def export_to_csv(self, output_dir: Union[str, Path], prefix: str = "") -> List[Path]:
        """Export all fetched probe time series to CSV files in output_dir."""
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        saved = []
        pre = f"{prefix}_" if prefix else ""
        for label, pdata in self.data.items():
            fname = out_p / f"{pre}shot_{self.shot}_{label}.csv"
            df = pd.DataFrame({
                "time_s": pdata["time_s"],
                "time_ms": pdata["time_ms"],
                "Te_eV": pdata["Te_eV"],
                "Jsat_parallel_A_m2": pdata["Jsat_A_m2"],
                "ne_m3": pdata["ne_m3"],
                "angle_tree_deg": pdata["angle_tree_deg"],
                "q_parallel_W_m2": pdata["q_parallel_W_m2"],
                "q_parallel_tree_W_m2": pdata["q_parallel_tree_W_m2"],
            })
            df.to_csv(fname, index=False)
            saved.append(fname)
        return saved


def main():
    parser = argparse.ArgumentParser(
        description="Fetch DIII-D Langmuir probe data (floor F- and shelf S-probes) from MDSplus."
    )
    parser.add_argument("shot", type=int, help="DIII-D shot number (e.g. 207742)")
    parser.add_argument(
        "--probes",
        nargs="+",
        default=DEFAULT_DIMES_PROBES,
        help="Probes to query (default: F-1 to F-11 and S-1 to S20)",
    )
    parser.add_argument("--tmin", type=float, default=2000.0, help="Window start time [ms] (default: 2000)")
    parser.add_argument("--tmax", type=float, default=4000.0, help="Window end time [ms] (default: 4000)")
    parser.add_argument("--gamma", type=float, default=7.0, help="Sheath heat transmission factor (default: 7.0)")
    parser.add_argument("--q-source", choices=Q_SOURCES, default="computed",
                        help="q_parallel from gamma*TEMP*JSAT ('computed', default) or the tree HEATFLUX node ('tree', gamma = 7)")
    parser.add_argument("--outdir", type=str, default="./output_langmuir", help="Directory to save CSV outputs")
    parser.add_argument("--server", type=str, default=None, help="MDSplus server (from local settings by default)")
    parser.add_argument("--plot", action="store_true", help="Plot the radial heat flux profile")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        fetcher = LangmuirFetcher(shot=args.shot, server=args.server, gamma_sheath=args.gamma,
                                  q_source=args.q_source)
    except RuntimeError as error:
        parser.error(str(error))
    print(f"Fetching Langmuir data for shot {args.shot} on server {fetcher.server}...")
    fetcher.fetch_probes(probes=args.probes)

    if not fetcher.data:
        print(f"No active data found for requested probes in shot {args.shot}.")
        return

    print(f"\n--- Radial Heat Flux Profile (t = {args.tmin:.0f} - {args.tmax:.0f} ms) ---")
    df_prof = fetcher.get_radial_profile(t_start_ms=args.tmin, t_end_ms=args.tmax, probes=args.probes)
    if not df_prof.empty:
        print(df_prof.to_string(index=False))

    saved_files = fetcher.export_to_csv(args.outdir)
    print(f"\nExported {len(saved_files)} probe CSV files to {args.outdir}")

    if args.plot and not df_prof.empty:
        import matplotlib.pyplot as plt
        from .efit import DIMES_R_NOMINAL
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
        ax1.errorbar(df_prof["r_m"], df_prof["Te_eV"], yerr=df_prof["Te_std"], fmt="o-", color="tab:red", label="Te [eV]")
        ax1_twin = ax1.twinx()
        ax1_twin.errorbar(df_prof["r_m"], df_prof["Jsat_A_cm2"], yerr=df_prof["Jsat_std"], fmt="s--", color="tab:blue", label="Jsat [A/cm²]")
        ax1.axvline(DIMES_R_NOMINAL, color="gray", ls=":", label=f"DiMES Center (R={DIMES_R_NOMINAL:.3f} m)")
        ax1.set_ylabel("Electron Temperature Te [eV]", color="tab:red")
        ax1_twin.set_ylabel("Field-aligned Jsat [A/cm²]", color="tab:blue")
        ax1.set_title(f"DIII-D #{args.shot} Langmuir Probes (t = {args.tmin:.0f} - {args.tmax:.0f} ms)")
        ax1.grid(True, alpha=0.3)

        ax2.errorbar(df_prof["r_m"], df_prof["q_parallel_MW_m2"], yerr=df_prof["q_parallel_std"], fmt="o-", color="darkred", lw=2, label="q_parallel")
        ax2.axvline(DIMES_R_NOMINAL, color="gray", ls=":", label="DiMES Center")
        ax2.set_xlabel("Major Radius R [m]")
        ax2.set_ylabel("Parallel Heat Flux q_parallel [MW/m²]")
        ax2.grid(True, alpha=0.3)
        ax2.legend()

        plt.tight_layout()
        out_plot = Path(args.outdir) / f"shot_{args.shot}_langmuir_radial_profile.png"
        fig.savefig(out_plot, dpi=200)
        print(f"Saved profile plot to: {out_plot}")
        plt.close(fig)


if __name__ == "__main__":
    main()
