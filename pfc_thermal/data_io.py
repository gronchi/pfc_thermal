"""
Data I/O module for DiMES thermal modeling.

Handles:
- Loading experimental Langmuir probe time-series from CSV / tabular files
- Loading measured radial profiles q_parallel(x, t) as a SpatioTemporalProfile
- Exporting simulation results to CSV and compressed NumPy (.npz) archives
"""

from typing import Optional
import warnings
import numpy as np
import pandas as pd

from .plasma import PlasmaHeatSource, LangmuirProbeData, normalize_jsat_convention
from .profiles import SpatioTemporalProfile
from .solver_3d import SimulationResult

# Recognized column names (lower case) and their factor to SI units.
TIME_COLUMNS = {"time": 1., "t": 1., "time_s": 1., "times": 1., "t_s": 1., "time_ms": 1e-3}
QPAR_COLUMNS = {"q_parallel": 1., "q_par": 1., "qpar": 1., "q_parallel_w_m2": 1.,
                "q_par_wm2": 1., "q_parallel_mw_m2": 1e6}
TE_COLUMNS = {"te": 1., "te_ev": 1., "t_e": 1., "te(ev)": 1., "electron_temp": 1.}
JSAT_COLUMNS = {"jsat": 1., "j_sat": 1., "jsat_a_m2": 1., "jsat(a/m2)": 1., "jsat_a_cm2": 1e4}
CURRENT_COLUMNS = ("isat", "i_sat", "isat_a", "i_sat_a")
ALPHA_COLUMNS = ("alpha_b_deg", "alpha_b", "alpha_deg")


def _find_column(cols, candidates, explicit):
    """Return (column name, SI factor) for an explicit or recognized column."""
    if explicit is not None:
        key = explicit.lower().strip()
        if key not in cols:
            raise ValueError(f"Column {explicit!r} was not found in the CSV")
        return cols[key], (candidates.get(key, 1.)
                          if isinstance(candidates, dict) else 1.)
    for candidate in candidates:
        if candidate in cols:
            factor = candidates[candidate] if isinstance(candidates, dict) else 1.
            return cols[candidate], factor
    return None, 1.


def load_langmuir_time_series(csv_path: str,
                              gamma: float = 7.0,
                              alpha_B_deg: float = 2.0,
                              time_col: Optional[str] = None,
                              te_col: Optional[str] = None,
                              jsat_col: Optional[str] = None,
                              qpar_col: Optional[str] = None,
                              isat_col: Optional[str] = None,
                              alpha_col: Optional[str] = None,
                              probe_area_m2: Optional[float] = None,
                              jsat_convention: Optional[str] = None) -> PlasmaHeatSource:
    """
    Load time-dependent Langmuir probe or parallel heat flux data from CSV.

    Parameters
    ----------
    csv_path : str or file-like
        CSV path or readable stream with a header row.
    gamma : float
        Sheath heat transmission factor for probe data. Defaults to 7.
    alpha_B_deg : float
        Grazing angle in degrees when the file has no angle column.
    time_col : str, optional
        Time column in seconds. The header ``time_ms`` selects milliseconds.
    te_col : str, optional
        Electron temperature column in eV.
    jsat_col : str, optional
        Current density in A/m², or A/cm² for ``Jsat_A_cm2``.
    qpar_col : str, optional
        Parallel heat flux in W/m², or MW/m² for ``q_parallel_MW_m2``.
        Direct flux takes precedence over probe data.
    isat_col : str, optional
        Total ion current in amperes. Supply the corresponding collection area.
    alpha_col : str, optional
        Grazing angle per row in degrees. Recognized headers include ``alpha_B_deg``.
    probe_area_m2 : float, optional
        Collection area in m² for converting total current to the selected density convention.
    jsat_convention : str, optional
        Use ``parallel`` for DIII-D tree JSAT or ``floor_normal`` for current
        per floor-plane area. Omission for probe input selects ``floor_normal`` with a warning.
    """
    df = pd.read_csv(csv_path)
    cols = {c.lower().strip(): c for c in df.columns}

    time_col, time_factor = _find_column(cols, TIME_COLUMNS, time_col)
    if time_col is None:
        raise ValueError(f"Could not identify time column in CSV. Found: {list(df.columns)}")

    time_arr = df[time_col].values.astype(float)*time_factor
    if (len(time_arr) == 0 or not np.all(np.isfinite(time_arr))
            or np.any(np.diff(time_arr) <= 0)):
        raise ValueError("CSV times must be finite, nonempty and strictly increasing")

    alpha_col, _ = _find_column(cols, ALPHA_COLUMNS, alpha_col)
    alpha_arr = None
    if alpha_col is not None:
        alpha_arr = df[alpha_col].values.astype(float)
        if np.any(~np.isfinite(alpha_arr)):
            raise ValueError("Grazing angle column must be finite")
        alpha_B_deg = float(alpha_arr[0])

    # Check for direct parallel heat flux column
    qpar_col, qpar_factor = _find_column(cols, QPAR_COLUMNS, qpar_col)
    if qpar_col is not None:
        q_par_arr = df[qpar_col].values.astype(float)*qpar_factor
        if np.any(~np.isfinite(q_par_arr)) or np.any(q_par_arr < 0):
            raise ValueError("Parallel heat flux must be finite and nonnegative")
        return PlasmaHeatSource(
            time_mode="series",
            time_array=time_arr,
            q_parallel_array=q_par_arr,
            alpha_B_deg=alpha_B_deg,
            alpha_B_array=alpha_arr
        )

    # Otherwise identify Te and Jsat
    te_col, _ = _find_column(cols, TE_COLUMNS, te_col)
    explicit_jsat = jsat_col
    if isat_col is not None:
        if jsat_col is not None:
            raise ValueError("Specify either jsat_col or isat_col, not both")
        isat_col, _ = _find_column(cols, CURRENT_COLUMNS, isat_col)
    else:
        jsat_col, jsat_factor = _find_column(cols, JSAT_COLUMNS, jsat_col)

    # Recognizable total-current headers must never bypass area conversion,
    # even if supplied through the older jsat_col argument.
    if explicit_jsat is not None and explicit_jsat.lower().strip() in CURRENT_COLUMNS:
        isat_col, jsat_col = jsat_col, None
    if jsat_col is None and isat_col is None:
        isat_col = next((cols[c] for c in CURRENT_COLUMNS if c in cols), None)
    if te_col is None or (jsat_col is None and isat_col is None):
        raise ValueError(
            f"CSV must contain either 'q_parallel' or both ('Te', 'Jsat'). Found: {list(df.columns)}"
        )

    if jsat_convention is None:
        warnings.warn("jsat_convention was not specified; assuming 'floor_normal'. "
                      "DIII-D LANGMUIR tree JSAT is field-aligned: pass "
                      "jsat_convention='parallel' for it.", UserWarning, stacklevel=2)
        jsat_convention = "floor_normal"
    jsat_convention = normalize_jsat_convention(jsat_convention)

    Te_arr = df[te_col].values.astype(float)
    if isat_col is not None:
        if probe_area_m2 is None or not np.isfinite(probe_area_m2) or probe_area_m2 <= 0:
            raise ValueError("Isat is total current in A; provide a positive probe_area_m2")
        Jsat_arr = df[isat_col].values.astype(float)/probe_area_m2
    else:
        Jsat_arr = df[jsat_col].values.astype(float)*jsat_factor
    if (np.any(~np.isfinite(Te_arr)) or np.any(Te_arr < 0)
            or np.any(~np.isfinite(Jsat_arr)) or np.any(Jsat_arr < 0)):
        raise ValueError("Te and Jsat must be finite and nonnegative")

    # Calculate q_parallel(t); a floor-normal density is projected by the local angle.
    q_par_arr = gamma * Te_arr * Jsat_arr
    if jsat_convention == "floor_normal":
        angle = alpha_arr if alpha_arr is not None else np.full_like(time_arr, alpha_B_deg)
        q_par_arr = q_par_arr / np.sin(np.radians(np.maximum(angle, 0.05)))

    probe = LangmuirProbeData(gamma=gamma, alpha_B_deg=alpha_B_deg,
                              jsat_convention=jsat_convention)
    return PlasmaHeatSource(
        time_mode="series",
        time_array=time_arr,
        q_parallel_array=q_par_arr,
        probe_data=probe,
        alpha_B_array=alpha_arr
    )


def load_spatiotemporal_profile(csv_path: str, reference_x_m: float = 0.0,
                                min_reference_fraction: float = 1e-3) -> SpatioTemporalProfile:
    """
    Load a measured q_parallel(x, t) table as a profile factor normalized at reference_x_m.

    The CSV has a time column ('time_s', or 'time_ms') and one column per radial
    position named 'x_m=<position in meters>'. Values may be in any consistent
    unit. The factor is q(x, t)/q(reference_x_m, t), so the profile is paired with
    a source carrying q_parallel(t) at the reference position (for example the
    DIII-D DiMES-center export). When the reference value is below
    min_reference_fraction of its largest value, the factor is set to 1 (uniform).
    """
    df = pd.read_csv(csv_path)
    cols = {c.lower().strip(): c for c in df.columns}
    time_col, time_factor = _find_column(cols, TIME_COLUMNS, None)
    if time_col is None:
        raise ValueError(f"Could not identify time column in CSV. Found: {list(df.columns)}")
    x_cols = [c for c in df.columns if c.strip().lower().startswith("x_m=")]
    if len(x_cols) < 2:
        raise ValueError("Profile CSV needs at least two 'x_m=<value>' columns")
    x = np.array([float(c.split("=", 1)[1]) for c in x_cols])
    order = np.argsort(x)
    x = x[order]
    values = df[x_cols].values.astype(float)[:, order]
    times = df[time_col].values.astype(float)*time_factor
    if np.any(~np.isfinite(values)) or np.any(values < 0):
        raise ValueError("Profile values must be finite and nonnegative")
    reference = np.array([np.interp(reference_x_m, x, row) for row in values])
    floor = min_reference_fraction*max(float(reference.max()), 0.)
    usable = reference > max(floor, 0.)
    factors = np.ones_like(values)
    factors[usable] = values[usable]/reference[usable, None]
    return SpatioTemporalProfile(x, times, factors)


def export_results_to_csv(result: SimulationResult, output_path: str):
    """Save 1D time history and energy balance to CSV."""
    df = pd.DataFrame({
        "time_s": result.time,
        "T_max_surface_K": result.T_max_surface,
        "T_mean_surface_K": result.T_mean_surface,
        "T_bottom_center_K": result.T_bottom_center,
        "q_plasma_peak_W_m2": result.q_plasma_history,
        "energy_in_J": result.energy_in,
        "energy_radiated_top_J": result.energy_radiated_top,
        "energy_lost_graphite_J": result.energy_lost_graphite,
        "energy_internal_change_J": result.energy_internal_change,
        "energy_balance_error_pct": result.energy_balance_error_percent,
    })
    for field, column in (
        ("energy_evaporated_top", "energy_evaporated_top_J"),
        ("energy_vapor_shielded", "energy_vapor_shielded_J"),
        ("m_dot_evap_history", "m_dot_evap_peak_kg_m2_s"),
        ("mass_loss_cumulative_history", "mass_loss_cumulative_kg"),
        ("vapor_shielding_history", "vapor_shielding_fraction"),
        ("divertlet_pressure_history", "divertlet_pressure_Pa"),
    ):
        value = getattr(result, field, None)
        if value is not None:
            df[column] = value
    df.to_csv(output_path, index=False)
    print(f"Exported simulation time history to {output_path}")


def export_results_to_npz(result: SimulationResult, output_path: str):
    """Save full 3D simulation results and snapshots to compressed NumPy archive."""
    np.savez_compressed(
        output_path,
        time=result.time,
        T_max_surface=result.T_max_surface,
        T_mean_surface=result.T_mean_surface,
        T_bottom_center=result.T_bottom_center,
        q_plasma_history=result.q_plasma_history,
        snapshot_times=np.array(result.snapshot_times),
        snapshots_surface=np.array(result.snapshots_surface),
        snapshots_3d=np.array(result.snapshots_3d),
        T_final=result.T_final,
        energy_in=result.energy_in,
        energy_radiated_top=result.energy_radiated_top,
        energy_lost_graphite=result.energy_lost_graphite,
        energy_internal_change=result.energy_internal_change,
        material_name=result.material.name,
        cross_section=result.geometry.cross_section,
        tilt_deg=result.geometry.toroidal_tilt_deg,
        peak_temperature=result.peak_temperature,
        melted=result.melted,
        **{field: getattr(result, field) for field in (
            "energy_evaporated_top", "energy_vapor_shielded",
            "m_dot_evap_history", "mass_loss_cumulative_history",
            "vapor_shielding_history", "divertlet_pressure_history")
           if getattr(result, field, None) is not None},
        dryout_occurred=result.dryout_occurred,
        dryout_time=np.nan if result.dryout_time is None else result.dryout_time,
    )
    print(f"Exported full 3D simulation snapshots to {output_path}")
