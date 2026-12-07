"""
processing.py
=============
Shared processing for DIII-D DiMES heat-flux analysis:

- bin_average: energy-conserving bin means of 1 ms probe signals on a coarser grid
  (point sampling aliases ELMs and depends on the sampling phase).
- probe_coverage / interpolate_at_position: interpolation at the DiMES position from
  the bracketing probes on the same surface; distant or one-sided coverage raises
  ProbeCoverageError unless explicitly allowed.
- fit_eich / center_band: an Eich fit to a time-averaged profile and the spread of
  plausible estimates at the DiMES center when the probes undersample the peak.
- bevel_check: compares the field helicity with the helicity a toroidal bevel was
  machined for. A bevel facing away from the incoming flow sees sin(alpha_B - tilt).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
from scipy.optimize import curve_fit

from pfc_thermal.profiles import EichProfile

# Default largest acceptable distance [m] between DiMES and the nearest probe used.
MAX_PROBE_DISTANCE_M = 0.010
# Probes more than this [m] above or below DiMES are on a different surface.
SURFACE_Z_TOLERANCE_M = 0.020
# Largest gap [m] between bracketing probes that is still interpolated linearly.
MAX_BRACKET_GAP_M = 0.040


class ProbeCoverageError(RuntimeError):
    """No probe on the DiMES surface is close enough to represent the DiMES position."""


def bin_average(t: np.ndarray, y: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Mean of finite samples y(t) in each [edges[i], edges[i+1]) bin; NaN for empty bins."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    edges = np.asarray(edges, float)
    valid = np.isfinite(t) & np.isfinite(y)
    index = np.searchsorted(edges, t[valid], side="right") - 1
    inside = (index >= 0) & (index < len(edges) - 1)
    sums = np.bincount(index[inside], weights=y[valid][inside], minlength=len(edges) - 1)
    counts = np.bincount(index[inside], minlength=len(edges) - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


def fill_gaps(values: np.ndarray, centers: np.ndarray, t_first: float, t_last: float) -> np.ndarray:
    """Interpolate empty bins inside [t_first, t_last]; set bins outside the data to 0."""
    out = np.asarray(values, float).copy()
    good = np.isfinite(out)
    if not np.any(good):
        return np.zeros_like(out)
    inside = (centers >= t_first) & (centers <= t_last)
    gaps = ~good & inside
    out[gaps] = np.interp(centers[gaps], centers[good], out[good])
    out[~good & ~inside] = 0.0
    return out


@dataclass
class ProbeCoverage:
    """How the probe array covers a target position."""
    nearest_index: int
    nearest_distance_m: float
    left_index: Optional[int]
    right_index: Optional[int]
    bracketed: bool
    extrapolated: bool
    labels: Sequence[str]

    @property
    def source_probes(self) -> str:
        if self.bracketed:
            return f"{self.labels[self.left_index]}+{self.labels[self.right_index]}"
        return str(self.labels[self.nearest_index])


def probe_coverage(r_probes: Sequence[float], z_probes: Sequence[float], labels: Sequence[str],
                   r_target: float, z_target: float,
                   max_distance_m: float = MAX_PROBE_DISTANCE_M,
                   z_tolerance_m: float = SURFACE_Z_TOLERANCE_M,
                   allow_distant: bool = False,
                   max_bracket_gap_m: float = MAX_BRACKET_GAP_M) -> ProbeCoverage:
    """
    Locate probes on the target's surface that bracket r_target.

    The target is bracketed when same-surface probes lie on both sides no more than
    max_bracket_gap_m apart. Raises ProbeCoverageError when it is not bracketed and
    no same-surface probe lies within max_distance_m, unless allow_distant is True;
    then the nearest probe is used and the result is flagged as extrapolated.
    """
    r = np.asarray(r_probes, float)
    z = np.asarray(z_probes, float)
    same_surface = np.abs(z - z_target) <= z_tolerance_m
    if not np.any(same_surface):
        message = (f"No probe within {z_tolerance_m*1e3:.0f} mm of Z = {z_target:.3f} m "
                   f"(probe Z range {z.min():.3f} to {z.max():.3f} m).")
        if not allow_distant:
            raise ProbeCoverageError(message + " Pass allow_distant_probes=True to use the "
                                     "nearest probe anyway.")
        warnings.warn(message + " Using the nearest probe on another surface.")
        candidates = np.arange(len(r))
    else:
        candidates = np.flatnonzero(same_surface)

    distance = np.hypot(r - r_target, z - z_target)
    nearest = int(candidates[np.argmin(distance[candidates])])
    left = [i for i in candidates if r[i] <= r_target]
    right = [i for i in candidates if r[i] > r_target]
    left_i = max(left, key=lambda i: r[i]) if left else None
    right_i = min(right, key=lambda i: r[i]) if right else None
    bracketed = left_i is not None and right_i is not None and np.any(same_surface)
    if bracketed and (r[right_i] - r[left_i]) > max_bracket_gap_m:
        bracketed = False  # neighbors too far apart to interpolate meaningfully
    extrapolated = not bracketed and distance[nearest] > max_distance_m
    if extrapolated or not np.any(same_surface):
        message = (f"Nearest usable probe {labels[nearest]} is {distance[nearest]*1e3:.0f} mm "
                   f"from the target (R = {r_target:.3f} m, Z = {z_target:.3f} m); limit "
                   f"{max_distance_m*1e3:.0f} mm.")
        if not allow_distant:
            raise ProbeCoverageError(message + " Pass allow_distant_probes=True to use it anyway.")
        warnings.warn(message + " Values are extrapolated from that probe.")
        extrapolated = True
    return ProbeCoverage(nearest, float(distance[nearest]), left_i, right_i, bracketed,
                         extrapolated, list(labels))


def interpolate_at_position(r_probes: Sequence[float], values: np.ndarray,
                            coverage: ProbeCoverage, r_target: float) -> np.ndarray:
    """
    Value(s) at r_target: linear between bracketing probes, else the nearest probe.

    values has shape (n_probes,) or (n_probes, n_times).
    """
    values = np.asarray(values, float)
    r = np.asarray(r_probes, float)
    if coverage.bracketed:
        i, j = coverage.left_index, coverage.right_index
        w = (r_target - r[i]) / (r[j] - r[i])
        return (1 - w) * values[i] + w * values[j]
    return values[coverage.nearest_index]


def _eich_model(x, q0, x_sep, lambda_q, spread, q_bg):
    return q0*EichProfile(lambda_q=lambda_q, S=spread, x_sep=x_sep).evaluate(np.asarray(x, float)) + q_bg


def fit_eich(x_m: Sequence[float], q: Sequence[float]) -> Optional[Dict[str, float]]:
    """
    Least-squares Eich fit q(x) = q0 * f_Eich(x; x_sep, lambda_q, S) + q_bg.

    x_m in meters along the target, q in any unit. Returns the parameters, or None
    when the fit fails or there are fewer than five finite points.
    """
    x = np.asarray(x_m, float)
    y = np.asarray(q, float)
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    if len(x) < 5 or np.max(y) <= 0:
        return None
    peak = float(np.max(y))
    x_peak = float(x[np.argmax(y)])
    span = float(np.ptp(x))
    p0 = [peak, x_peak, max(span/10, 2e-3), max(span/50, 1e-3), max(float(np.min(y)), 0.)]
    bounds = ([0., x.min(), 5e-4, 1e-4, 0.], [20*peak, x.max(), 0.5, 0.05, peak])
    try:
        params, _ = curve_fit(_eich_model, x, y, p0=p0, bounds=bounds, maxfev=20000)
    except (RuntimeError, ValueError):
        return None
    names = ("q0", "x_sep", "lambda_q", "S", "q_bg")
    result = dict(zip(names, map(float, params)))
    result["rms"] = float(np.sqrt(np.mean((_eich_model(x, *params) - y)**2)))
    return result


def eich_value(fit: Dict[str, float], x_m) -> np.ndarray:
    """Evaluate a fit_eich result at x_m [m]."""
    return _eich_model(x_m, fit["q0"], fit["x_sep"], fit["lambda_q"], fit["S"], fit["q_bg"])


def center_band(x_m: Sequence[float], q: Sequence[float], coverage: ProbeCoverage,
                x_target: float = 0.0, sample_half_width_m: float = 0.0059) -> Dict[str, float]:
    """
    Spread of estimates of a time-averaged profile at x_target.

    Estimates: linear interpolation (or nearest probe), nearest-probe value, Eich fit
    at x_target and the Eich mean over the sample footprint. 'low' and 'high' bound
    them; they describe interpolation uncertainty only, not probe or sheath-model error.
    """
    x = np.asarray(x_m, float)
    y = np.asarray(q, float)
    estimates = {
        "interpolated": float(interpolate_at_position(x, y, coverage, x_target)),
        "nearest_probe": float(y[coverage.nearest_index]),
    }
    fit = fit_eich(x, y)
    if fit is not None:
        estimates["eich_at_center"] = float(eich_value(fit, x_target))
        footprint = np.linspace(x_target - sample_half_width_m, x_target + sample_half_width_m, 201)
        estimates["eich_sample_mean"] = float(np.mean(eich_value(fit, footprint)))
    values = list(estimates.values())
    estimates["low"] = float(min(values))
    estimates["high"] = float(max(values))
    if fit is not None:
        estimates.update({f"eich_{k}": v for k, v in fit.items()})
    return estimates


def bevel_check(helicity: int, design_helicity: Optional[int], tilt_deg: float) -> Dict[str, object]:
    """
    Effective toroidal tilt toward the incoming flow.

    design_helicity is sign(Ip * F) (EFIT convention) of the discharges the bevel was
    machined to face. For a sample on the outer divertor leg, reversing the helicity
    reverses the toroidal direction of the incoming flow, so the bevel then faces away
    and receives sin(alpha_B - tilt), usually zero (shadowed). Without a design
    helicity the orientation is unchecked and the bevel is assumed to face the flow.
    """
    if design_helicity is None:
        return {"status": "unchecked", "effective_tilt_deg": float(tilt_deg), "helicity": int(helicity)}
    if int(np.sign(design_helicity)) not in (-1, 1):
        raise ValueError("bevel design helicity must be +1 or -1")
    if int(helicity) not in (-1, 1):
        warnings.warn(f"Field helicity {int(helicity)} is undefined (zero plasma current or toroidal field); "
                      f"leaving bevel orientation unchecked.")
        return {"status": "unknown", "effective_tilt_deg": float(tilt_deg), "helicity": int(helicity)}
    if int(np.sign(design_helicity)) == int(helicity):
        return {"status": "facing", "effective_tilt_deg": float(tilt_deg), "helicity": int(helicity)}
    warnings.warn(f"Field helicity {helicity:+d} is opposite to the bevel design helicity "
                  f"{int(design_helicity):+d}: the bevel faces away from the incoming flow.")
    return {"status": "reversed", "effective_tilt_deg": -float(tilt_deg), "helicity": int(helicity)}


def incidence_factor(alpha_deg, tilt_deg) -> np.ndarray:
    """max(0, sin(alpha_B + tilt)), the projection used by pfc_thermal."""
    return np.maximum(np.sin(np.radians(np.asarray(alpha_deg, float) + tilt_deg)), 0.0)


# Re-exported from machine-agnostic pfc_thermal.tools for backward compatibility.
from ..tools import (
    BinnedFlux,
    fit_eich_decay_length,
    normalize_downward_bfield,
    piecewise_linear_bin_average,
    reconstruct_eich_profile,
)
