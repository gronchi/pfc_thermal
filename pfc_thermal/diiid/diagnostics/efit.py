"""
Fetch magnetic reconstruction equilibrium from DIII-D EFIT01 (via MDSplus)
and calculate magnetic pitch / grazing angles (alpha_B) at the divertor floor
and DiMES sample position.

Physics Background:
In axisymmetric tokamak geometry:
    B = B_R * R_hat + B_phi * phi_hat + B_Z * Z_hat
where:
    B_R(R, Z) = -(1/R) * d(psi)/dZ
    B_Z(R, Z) =  (1/R) * d(psi)/dR
    B_phi(R, Z) = F(psi) / R, with F at the boundary (FPOL edge value) in the SOL
    B_pol = sqrt(B_R^2 + B_Z^2)
    B_tot = sqrt(B_pol^2 + B_phi^2)

Magnetic grazing angle alpha_B to a surface with unit normal n_hat:
    sin(alpha_B) = |B . n_hat| / B_tot

For a horizontal divertor floor (n_hat = +Z_hat):
    sin(alpha_B) = |B_Z| / B_tot  =>  alpha_B = arcsin(|B_Z| / B_tot) [rad or deg]

Only magnitudes enter alpha_B, so the psi sign convention does not matter. The field
helicity sign(Ip * F) is reported separately: a toroidally beveled sample faces the
incoming flow only for the helicity it was machined for (see processing.bevel_check).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

logger = logging.getLogger(__name__)

DEFAULT_EFIT_TREE = "EFIT01"

# Nominal DiMES position on DIII-D (lower divertor shelf R-port)
DIMES_R_NOMINAL = 1.486   # [m] (reference x = 0 at sample center)
DIMES_Z_NOMINAL = -1.249  # [m] sample face / shelf height
DIVERTOR_FLOOR_Z = -1.362 # [m] lower floor (Z ≈ -1.362 m for F-probes), not at DiMES
DIVERTOR_SHELF_Z = -1.249 # [m] divertor shelf (Z ≈ -1.249 m for S-probes and DiMES)
DIIID_RZERO = 1.6955       # [m] EFIT reference radius for BCENTR (fallback only)


class EFITFetcher:
    """
    Interface for querying EFIT equilibrium from DIII-D MDSplus and computing
    local magnetic vector components and grazing angles.
    """

    def __init__(
        self,
        shot: int,
        tree: Optional[str] = None,
        server: Optional[str] = None,
    ):
        from ..configuration import resolve_settings
        settings = resolve_settings(server=server, efit_tree=tree)
        server, tree = settings.server, settings.efit_tree
        self.shot = shot
        self.tree = tree or DEFAULT_EFIT_TREE
        self.server = server
        self.gtime: np.ndarray = np.array([])
        self.R: np.ndarray = np.array([])
        self.Z: np.ndarray = np.array([])
        self.psirz: np.ndarray = np.array([])
        self.bcentr: np.ndarray = np.array([])
        self.fpol: np.ndarray = np.array([])
        self.ssibry: np.ndarray = np.array([])
        self.ssimag: np.ndarray = np.array([])
        self.cpasma: np.ndarray = np.array([])
        self.rzero: float = DIIID_RZERO
        self.limiter: np.ndarray = np.array([])
        self._loaded: bool = False

    def fetch(self) -> EFITFetcher:
        """Fetch GEQDSK equilibrium fields from the specified EFIT tree."""
        from ..configuration import import_mdsplus
        MDSplus = import_mdsplus()

        logger.info("Opening tree '%s' for shot %d on %s", self.tree, self.shot, self.server)
        conn = MDSplus.Connection(self.server)
        try:
            conn.openTree(self.tree, self.shot)
        except Exception as e:
            raise ConnectionError(f"Could not open '{self.tree}' for shot {self.shot} on {self.server}: {e}")

        path = r"\TOP.RESULTS.GEQDSK:"
        try:
            self.gtime = np.asarray(conn.get(path + "GTIME").data(), dtype=float)
            self.R = np.asarray(conn.get(path + "R").data(), dtype=float)
            self.Z = np.asarray(conn.get(path + "Z").data(), dtype=float)
            self.psirz = np.asarray(conn.get(path + "PSIRZ").data(), dtype=float)
            self.bcentr = np.asarray(conn.get(path + "BCENTR").data(), dtype=float)
            self.fpol = np.asarray(conn.get(path + "FPOL").data(), dtype=float)
            self.ssibry = np.asarray(conn.get(path + "SSIBRY").data(), dtype=float)
            self.ssimag = np.asarray(conn.get(path + "SSIMAG").data(), dtype=float)
            self.cpasma = np.asarray(conn.get(path + "CPASMA").data(), dtype=float)
        except Exception as e:
            conn.closeTree(self.tree, self.shot)
            raise RuntimeError(f"Error fetching GEQDSK signals from {self.tree}: {e}")

        try:
            self.rzero = float(np.asarray(conn.get(path + "RZERO").data(), dtype=float).ravel()[0])
        except Exception:
            self.rzero = DIIID_RZERO
        try:
            self.limiter = np.asarray(conn.get(path + "LIM").data(), dtype=float)
        except Exception:
            self.limiter = np.array([])

        conn.closeTree(self.tree, self.shot)
        self._loaded = True
        logger.info("Loaded EFIT %s: %d time slices (%.0f to %.0f ms), grid %dx%d",
                    self.tree, len(self.gtime), self.gtime[0], self.gtime[-1], len(self.R), len(self.Z))
        return self

    def _ensure_loaded(self):
        if not self._loaded:
            self.fetch()

    def get_time_index(self, time_ms: float) -> int:
        """Find the index of the closest time slice in GTIME."""
        self._ensure_loaded()
        return int(np.argmin(np.abs(self.gtime - time_ms)))

    def edge_f(self, t_idx: int) -> float:
        """Poloidal current function F = R*B_phi at the boundary [T m] (vacuum value in the SOL)."""
        fpol = np.asarray(self.fpol)
        if fpol.ndim == 2 and fpol.shape[0] == len(self.gtime) and fpol.shape[1] > 0:
            return float(fpol[t_idx, -1])
        return float(self.bcentr[t_idx]) * self.rzero

    def helicity(self, time_ms: float) -> int:
        """Field helicity sign(Ip * F) at the nearest equilibrium (+1 or -1)."""
        t_idx = self.get_time_index(time_ms)
        return int(np.sign(float(self.cpasma[t_idx]) * self.edge_f(t_idx)))

    def calculate_bfield(
        self,
        r: Union[float, np.ndarray],
        z: Union[float, np.ndarray],
        time_ms: float,
    ) -> Dict[str, Union[float, np.ndarray]]:
        """
        Calculate B-field components at target coordinate(s) (r, z) for a given time slice.

        Parameters
        ----------
        r : float or 1D array of major radii [m]
        z : float or 1D array of vertical positions [m]
        time_ms : time in milliseconds

        Returns
        -------
        dict with keys:
            'BR': radial magnetic field [T]
            'BZ': vertical magnetic field [T]
            'Bt': toroidal magnetic field [T]
            'Bpol': poloidal magnetic field [T]
            'Btot': total magnetic field magnitude [T]
            'pitch_deg': magnetic pitch angle to toroidal direction [deg]
            'alpha_B_deg': grazing angle to horizontal floor (+z normal) [deg]
            'time_ms': actual equilibrium time [ms]
        """
        self._ensure_loaded()
        t_idx = self.get_time_index(time_ms)
        actual_time = float(self.gtime[t_idx])

        psi_slice = self.psirz[t_idx]  # shape (nZ, nR)
        # Compute 2D derivatives: dpsi/dZ and dpsi/dR
        dpsi_dZ, dpsi_dR = np.gradient(psi_slice, self.Z, self.R)

        interp_dpsi_dR = RegularGridInterpolator((self.Z, self.R), dpsi_dR, bounds_error=False, fill_value=np.nan)
        interp_dpsi_dZ = RegularGridInterpolator((self.Z, self.R), dpsi_dZ, bounds_error=False, fill_value=np.nan)

        is_scalar = np.isscalar(r) and np.isscalar(z)
        r_arr = np.atleast_1d(r).astype(float)
        z_arr = np.atleast_1d(z).astype(float)

        if len(r_arr) != len(z_arr):
            if len(z_arr) == 1:
                z_arr = np.full_like(r_arr, z_arr[0])
            elif len(r_arr) == 1:
                r_arr = np.full_like(z_arr, r_arr[0])
            else:
                raise ValueError(f"Incompatible shapes for r ({len(r_arr)}) and z ({len(z_arr)})")

        pts = np.column_stack([z_arr, r_arr])
        val_dpsi_dZ = interp_dpsi_dZ(pts)
        val_dpsi_dR = interp_dpsi_dR(pts)

        # Poloidal field components in right-handed (R, phi, Z):
        # By Ampere's law, Ip > 0 (+phi) gives B_Z < 0 on the outboard side (R > R_mag),
        # which requires psi_phys to decrease from axis (SSIMAG) to boundary (SSIBRY).
        # Multiplying by -sign(Ip) * sign(SSIBRY - SSIMAG) makes (BR, BZ) COCOS-invariant.
        poloidal_sign = 1.0
        if len(self.cpasma) > t_idx and len(self.ssibry) > t_idx and len(self.ssimag) > t_idx:
            ip = float(self.cpasma[t_idx])
            dpsi_sep = float(self.ssibry[t_idx]) - float(self.ssimag[t_idx])
            if np.isfinite(ip) and ip != 0.0 and np.isfinite(dpsi_sep) and dpsi_sep != 0.0:
                poloidal_sign = float(-np.sign(ip) * np.sign(dpsi_sep))
        br = poloidal_sign * (-val_dpsi_dZ / r_arr)
        bz = poloidal_sign * (val_dpsi_dR / r_arr)

        # Toroidal field from the boundary F(psi): exact for the vacuum field in the SOL.
        bt = self.edge_f(t_idx) / r_arr

        b_pol = np.hypot(br, bz)
        b_tot = np.hypot(b_pol, bt)

        # Grazing angle to horizontal floor (normal = +Z): sin(alpha) = |BZ| / Btot
        sin_alpha = np.clip(np.abs(bz) / np.maximum(b_tot, 1e-6), 0.0, 1.0)
        alpha_rad = np.arcsin(sin_alpha)
        alpha_deg = np.degrees(alpha_rad)

        pitch_deg = np.degrees(np.arctan2(b_pol, np.abs(bt)))

        if is_scalar:
            return {
                "BR": float(br[0]),
                "BZ": float(bz[0]),
                "Bt": float(bt[0]),
                "Bpol": float(b_pol[0]),
                "Btot": float(b_tot[0]),
                "alpha_B_deg": float(alpha_deg[0]),
                "alpha_B_rad": float(alpha_rad[0]),
                "pitch_deg": float(pitch_deg[0]),
                "time_ms": actual_time,
                "R": float(r_arr[0]),
                "Z": float(z_arr[0]),
            }

        return {
            "BR": br,
            "BZ": bz,
            "Bt": bt,
            "Bpol": b_pol,
            "Btot": b_tot,
            "alpha_B_deg": alpha_deg,
            "alpha_B_rad": alpha_rad,
            "pitch_deg": pitch_deg,
            "time_ms": actual_time,
            "R": r_arr,
            "Z": z_arr,
        }

    def get_time_series_at_point(
        self,
        r: float = DIMES_R_NOMINAL,
        z: float = DIMES_Z_NOMINAL,
        t_start_ms: Optional[float] = None,
        t_end_ms: Optional[float] = None,
    ) -> pd.DataFrame:
        """
        Compute time evolution of magnetic angle alpha_B(t) and B-field at a point.
        """
        self._ensure_loaded()
        t_mask = np.ones(len(self.gtime), dtype=bool)
        if t_start_ms is not None:
            t_mask &= (self.gtime >= t_start_ms)
        if t_end_ms is not None:
            t_mask &= (self.gtime <= t_end_ms)

        selected_times = self.gtime[t_mask]
        records = []
        for t_ms in selected_times:
            res = self.calculate_bfield(r=r, z=z, time_ms=t_ms)
            records.append({
                "time_ms": res["time_ms"],
                "time_s": res["time_ms"] / 1000.0,
                "R": r,
                "Z": z,
                "BR": res["BR"],
                "BZ": res["BZ"],
                "Bt": res["Bt"],
                "Bpol": res["Bpol"],
                "Btot": res["Btot"],
                "alpha_B_deg": res["alpha_B_deg"],
                "alpha_B_rad": res["alpha_B_rad"],
                "pitch_deg": res["pitch_deg"],
            })

        return pd.DataFrame(records)

    def get_floor_radial_profile(
        self,
        time_ms: float,
        r_min: float = 1.40,
        r_max: float = 1.65,
        nr: int = 51,
        z_floor: float = DIVERTOR_SHELF_Z,
    ) -> pd.DataFrame:
        """
        Compute radial profile of magnetic grazing angle alpha_B(R) at height z_floor.

        The default is the shelf height of DiMES and the S-probes. The lower floor
        (DIVERTOR_FLOOR_Z) lies at smaller R; a single Z is only meaningful along
        one horizontal surface.
        """
        r_grid = np.linspace(r_min, r_max, nr)
        z_grid = np.full_like(r_grid, z_floor)
        res = self.calculate_bfield(r=r_grid, z=z_grid, time_ms=time_ms)
        df = pd.DataFrame({
            "R_m": res["R"],
            "Z_m": res["Z"],
            "time_ms": res["time_ms"],
            "BR_T": res["BR"],
            "BZ_T": res["BZ"],
            "Bt_T": res["Bt"],
            "Bpol_T": res["Bpol"],
            "Btot_T": res["Btot"],
            "alpha_B_deg": res["alpha_B_deg"],
            "alpha_B_rad": res["alpha_B_rad"],
            "pitch_deg": res["pitch_deg"],
        })
        return df


def main():
    parser = argparse.ArgumentParser(
        description="Fetch magnetic equilibrium from EFIT01 on DIII-D and calculate magnetic grazing angle."
    )
    parser.add_argument("shot", type=int, help="DIII-D shot number (e.g. 185000)")
    parser.add_argument("--tree", type=str, default=None, help="EFIT tree name (from local settings by default)")
    parser.add_argument("--server", type=str, default=None, help="MDSplus server (from local settings by default)")
    parser.add_argument("--time", type=float, default=3000.0, help="Target time slice [ms] (default: 3000)")
    parser.add_argument("--r", type=float, default=DIMES_R_NOMINAL, help=f"Major radius [m] (default: {DIMES_R_NOMINAL})")
    parser.add_argument("--z", type=float, default=DIMES_Z_NOMINAL, help=f"Vertical position [m] (default: {DIMES_Z_NOMINAL})")
    parser.add_argument("--timeseries", action="store_true", help="Extract full time-series evolution at (R, Z)")
    parser.add_argument("--profile", action="store_true", help="Extract radial profile along floor at target time")
    parser.add_argument("--outdir", type=str, default="./output_efit", help="Output directory for CSV and plots")
    parser.add_argument("--plot", action="store_true", help="Generate equilibrium and angle plots")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        fetcher = EFITFetcher(shot=args.shot, tree=args.tree, server=args.server)
    except RuntimeError as error:
        parser.error(str(error))
    print(f"Fetching EFIT equilibrium for shot {args.shot} ({fetcher.tree}) on {fetcher.server}...")
    fetcher.fetch()

    # Point evaluation
    res = fetcher.calculate_bfield(r=args.r, z=args.z, time_ms=args.time)
    print("\n" + "=" * 70)
    print(f" MAGNETIC EQUILIBRIUM AT POINT: R = {args.r:.4f} m, Z = {args.z:.4f} m")
    print(f" Shot: {args.shot} | Tree: {fetcher.tree} | Time: {res['time_ms']:.1f} ms")
    print("=" * 70)
    print(f"  Radial Field BR:         {res['BR']:10.4f} T")
    print(f"  Vertical Field BZ:       {res['BZ']:10.4f} T")
    print(f"  Toroidal Field Bt:       {res['Bt']:10.4f} T")
    print(f"  Poloidal Field Bpol:     {res['Bpol']:10.4f} T")
    print(f"  Total Field Btot:        {res['Btot']:10.4f} T")
    print(f"  Poloidal Pitch Angle:    {res['pitch_deg']:10.3f}°")
    print(f"  Floor Grazing Angle alpha_B: {res['alpha_B_deg']:8.3f}° ({res['alpha_B_rad']:7.4f} rad)")
    print(f"  Field helicity sign(Ip*F): {fetcher.helicity(args.time):+d}")
    print("=" * 70)

    out_p = Path(args.outdir)
    out_p.mkdir(parents=True, exist_ok=True)

    if args.timeseries:
        df_ts = fetcher.get_time_series_at_point(r=args.r, z=args.z)
        ts_file = out_p / f"shot_{args.shot}_efit_timeseries_R{args.r:.3f}.csv"
        df_ts.to_csv(ts_file, index=False)
        print(f"Saved time-series ({len(df_ts)} slices) to: {ts_file}")

    if args.profile:
        df_prof = fetcher.get_floor_radial_profile(time_ms=args.time, z_floor=args.z)
        prof_file = out_p / f"shot_{args.shot}_efit_floor_profile_t{args.time:.0f}.csv"
        df_prof.to_csv(prof_file, index=False)
        print(f"Saved floor radial profile to: {prof_file}")

    if args.plot:
        import matplotlib.pyplot as plt
        df_prof = fetcher.get_floor_radial_profile(time_ms=args.time, z_floor=args.z)
        df_ts = fetcher.get_time_series_at_point(r=args.r, z=args.z)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
        # Panel 1: Radial profile of alpha_B along divertor floor
        ax1.plot(df_prof["R_m"], df_prof["alpha_B_deg"], "r-", lw=2.2, label=r"Floor Grazing Angle $\alpha_B(R)$")
        ax1.axvline(DIMES_R_NOMINAL, color="blue", ls="--", label=f"DiMES Location (R = {DIMES_R_NOMINAL:.3f} m)")
        ax1.set_xlabel("Major Radius R [m]", fontweight="bold")
        ax1.set_ylabel("Magnetic Grazing Angle α_B [deg]", fontweight="bold")
        ax1.set_title(f"DIII-D #{args.shot} Lower Divertor Shelf: α_B(R) at t = {args.time:.0f} ms", fontweight="bold")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        # Panel 2: Time evolution at DiMES
        ax2.plot(df_ts["time_s"], df_ts["alpha_B_deg"], "tab:purple", lw=2.2, label=r"$\alpha_B(t)$ at DiMES")
        ax2.set_xlabel("Time [s]", fontweight="bold")
        ax2.set_ylabel("Magnetic Grazing Angle α_B [deg]", fontweight="bold")
        ax2.set_title(f"DIII-D #{args.shot} DiMES Location (R={args.r:.3f} m): α_B vs Time", fontweight="bold")
        ax2.grid(True, alpha=0.3)
        ax2.legend()

        plt.tight_layout()
        plot_path = out_p / f"shot_{args.shot}_efit_magnetic_angle.png"
        fig.savefig(plot_path, dpi=200)
        print(f"Saved plot to: {plot_path}")
        plt.close(fig)


if __name__ == "__main__":
    main()
