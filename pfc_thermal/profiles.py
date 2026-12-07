"""
Radial and 2D spatial heat flux profiles for divertor strike point exposures.

Supports:
- Uniform (homogeneous along X / radial, default)
- Exponential Scrape-Off Layer (SOL) decay
- Gaussian strike point profile
- Eich divertor profile (Gaussian convolution with exponential SOL decay)
- Experimental / Interpolated profile from radial Langmuir probe arrays
- Arbitrary custom functional forms
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Union, Optional
import numpy as np
from scipy.special import erfc, erfcx
from scipy.interpolate import interp1d
from scipy.optimize import minimize_scalar
from functools import lru_cache


def _eich_shape(u, c):
    """Stable exponential/Gaussian convolution in u=(x-x_sep)/S."""
    u = np.asarray(u, float)
    result = np.empty_like(u)
    positive = c-u >= 0
    result[positive] = .5*np.exp(-u[positive]**2)*erfcx(c-u[positive])
    result[~positive] = .5*np.exp(c*(c-2*u[~positive]))*erfc(c-u[~positive])
    return result


@lru_cache(maxsize=128)
def _eich_peak(c):
    upper = max(12., np.sqrt(max(0., -np.log(c)))+4)
    fit = minimize_scalar(lambda u: -float(_eich_shape(u, c)),
                          bounds=(-1., upper), method="bounded",
                          options={"xatol": 1e-12})
    return -float(fit.fun)


class HeatFluxProfile(ABC):
    """Abstract base class for spatial heat flux profiles.

    Time-dependent profiles set time_dependent = True and override evaluate_at;
    solvers then re-evaluate the profile at every forcing time.
    """
    time_dependent = False

    @abstractmethod
    def evaluate(self, x: Union[float, np.ndarray], y: Optional[Union[float, np.ndarray]] = None) -> Union[float, np.ndarray]:
        """Evaluate profile factor f(x, y) at radial position x and toroidal position y."""
        pass

    def evaluate_at(self, x, y=None, t: Optional[float] = None):
        """Evaluate f(x, y, t); static profiles ignore t."""
        return self.evaluate(x, y)

    def __call__(self, x: Union[float, np.ndarray], y: Optional[Union[float, np.ndarray]] = None) -> Union[float, np.ndarray]:
        return self.evaluate(x, y)


@dataclass
class UniformProfile(HeatFluxProfile):
    """Homogeneous heat flux across the entire sample (default)."""

    def evaluate(self, x: Union[float, np.ndarray], y: Optional[Union[float, np.ndarray]] = None) -> Union[float, np.ndarray]:
        if isinstance(x, np.ndarray):
            return np.ones_like(x, dtype=float)
        return 1.0


@dataclass
class ExponentialSOLProfile(HeatFluxProfile):
    """
    Exponential power decay into Scrape-Off Layer (SOL).

    Parameters:
    -----------
    lambda_q : Decay length [m] (typically 0.005 to 0.020 m in divertor)
    x_sep : Strike point / separatrix radial position relative to sample center [m] (default 0.0)
    lambda_pfr : Private flux region decay length [m] (for x < x_sep, optional)
    """
    lambda_q: float = 0.010  # 10 mm
    x_sep: float = 0.0
    lambda_pfr: Optional[float] = None

    def __post_init__(self):
        if not np.isfinite(self.lambda_q) or self.lambda_q <= 0:
            raise ValueError("lambda_q must be finite and positive")
        if not np.isfinite(self.x_sep):
            raise ValueError("x_sep must be finite")
        if self.lambda_pfr is not None and (not np.isfinite(self.lambda_pfr) or self.lambda_pfr <= 0):
            raise ValueError("lambda_pfr must be finite and positive when specified")

    def evaluate(self, x: Union[float, np.ndarray], y: Optional[Union[float, np.ndarray]] = None) -> Union[float, np.ndarray]:
        dx = x - self.x_sep
        if isinstance(dx, np.ndarray):
            factor = np.zeros_like(dx, dtype=float)
            sol_mask = dx >= 0
            factor[sol_mask] = np.exp(-dx[sol_mask] / self.lambda_q)
            if self.lambda_pfr is not None:
                pfr_mask = ~sol_mask
                factor[pfr_mask] = np.exp(dx[pfr_mask] / self.lambda_pfr)
            else:
                factor[~sol_mask] = 1.0  # constant inside separatrix if no PFR decay given
            return factor
        else:
            if dx >= 0:
                return float(np.exp(-dx / self.lambda_q))
            elif self.lambda_pfr is not None:
                return float(np.exp(dx / self.lambda_pfr))
            return 1.0


@dataclass
class GaussianProfile(HeatFluxProfile):
    """
    Gaussian strike point heat flux profile.

    Parameters:
    -----------
    x_peak : Radial position of peak heat flux [m] (0.0 = sample center)
    sigma : Gaussian width parameter [m] (FWHM ≈ 2.355 * sigma)
    """
    x_peak: float = 0.0
    sigma: float = 0.010  # 10 mm

    def __post_init__(self):
        if not np.isfinite(self.x_peak):
            raise ValueError("x_peak must be finite")
        if not np.isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError("sigma must be finite and positive")

    def evaluate(self, x: Union[float, np.ndarray], y: Optional[Union[float, np.ndarray]] = None) -> Union[float, np.ndarray]:
        return np.exp(-0.5 * ((x - self.x_peak) / self.sigma) ** 2)


@dataclass
class EichProfile(HeatFluxProfile):
    """
    Standard Eich divertor heat flux profile (Eich et al., PRL 2011 / NF 2013).
    Formulated as a Gaussian power spreading parameter S convoluted with an
    exponential decay length lambda_q.

    q(s) = (q0 / 2) * exp((S / (2*lambda_q))^2 - (s - s0) / lambda_q) * erfc(S / (2*lambda_q) - (s - s0) / S) + q_bg
    """
    lambda_q: float = 0.008  # SOL decay length mapped to divertor [m] (8 mm)
    S: float = 0.003  # Power spreading parameter [m] (3 mm)
    x_sep: float = 0.0  # Separatrix position relative to sample center [m]
    q_bg_ratio: float = 0.0  # Background flux fraction

    def evaluate(self, x: Union[float, np.ndarray], y: Optional[Union[float, np.ndarray]] = None) -> Union[float, np.ndarray]:
        if any(not np.isfinite(v) or v <= 0 for v in (self.S, self.lambda_q)):
            raise ValueError("Eich S and lambda_q must be finite and positive")
        if not np.isfinite(self.q_bg_ratio) or self.q_bg_ratio < 0:
            raise ValueError("Eich background must be finite and nonnegative")
        c = self.S/(2*self.lambda_q)
        u = (np.asarray(x, float)-self.x_sep)/self.S
        result = (_eich_shape(u, c)+self.q_bg_ratio)/(_eich_peak(c)+self.q_bg_ratio)
        return float(result) if result.ndim == 0 else result


@dataclass
class InterpolatedProfile(HeatFluxProfile):
    """
    Profile interpolated from experimental radial Langmuir probe measurements.

    Parameters:
    -----------
    x_points : Radial positions of probes relative to sample center [m]
    q_values : Measured heat flux or relative amplitude at each probe
    kind : 'linear' or 'cubic'
    fill_value : 'extrapolate' or boundary value
    """
    x_points: np.ndarray
    q_values: np.ndarray
    kind: str = "linear"

    def __post_init__(self):
        # Sort by x
        sort_idx = np.argsort(self.x_points)
        self.x_points = np.asarray(self.x_points)[sort_idx]
        self.q_values = np.asarray(self.q_values)[sort_idx]
        # Normalize to peak value = 1.0 if not already
        peak = np.max(self.q_values)
        if peak > 0:
            self._norm_q = self.q_values / peak
        else:
            self._norm_q = self.q_values

        self._interp = interp1d(
            self.x_points, self._norm_q,
            kind=self.kind,
            bounds_error=False,
            fill_value=(self._norm_q[0], self._norm_q[-1])
        )

    def evaluate(self, x: Union[float, np.ndarray], y: Optional[Union[float, np.ndarray]] = None) -> Union[float, np.ndarray]:
        res = self._interp(x)
        return np.maximum(res, 0.0)


class SpatioTemporalProfile(HeatFluxProfile):
    """
    Measured radial profile factor f(x, t), bilinearly interpolated.

    Parameters:
    -----------
    x_points : Radial positions relative to sample center [m], strictly increasing
    time_points : Times [s], strictly increasing
    values : Nonnegative factors, shape (len(time_points), len(x_points))

    Values are held constant outside the x and time ranges. The factor multiplies
    the source's q_parallel(t); load_spatiotemporal_profile builds it from a
    measured q_parallel(x, t) normalized at a reference position.
    """
    time_dependent = True

    def __init__(self, x_points, time_points, values):
        self.x_points = np.asarray(x_points, float)
        self.time_points = np.asarray(time_points, float)
        self.values = np.asarray(values, float)
        if (self.x_points.ndim != 1 or self.time_points.ndim != 1
                or self.values.shape != (len(self.time_points), len(self.x_points))):
            raise ValueError("values must have shape (len(time_points), len(x_points))")
        for axis in (self.x_points, self.time_points):
            if len(axis) == 0 or np.any(~np.isfinite(axis)) or np.any(np.diff(axis) <= 0):
                raise ValueError("x_points and time_points must be finite and strictly increasing")
        if np.any(~np.isfinite(self.values)) or np.any(self.values < 0):
            raise ValueError("Profile factors must be finite and nonnegative")

    @staticmethod
    def _weights(axis, value):
        value = np.clip(value, axis[0], axis[-1])
        upper = np.clip(np.searchsorted(axis, value, side="right"), 1, max(len(axis)-1, 1))
        lower = upper-1
        if len(axis) == 1:
            return np.zeros_like(lower), np.zeros_like(lower), np.zeros(np.shape(value))
        weight = (value-axis[lower])/(axis[upper]-axis[lower])
        return lower, upper, weight

    def evaluate_at(self, x, y=None, t: Optional[float] = None):
        x_arr = np.asarray(x, float)
        t_val = self.time_points[0] if t is None else float(t)
        i0, i1, wt = self._weights(self.time_points, np.asarray(t_val))
        row = (1-wt)*self.values[i0] + wt*self.values[i1]
        result = np.interp(x_arr, self.x_points, row)
        return float(result) if result.ndim == 0 else result

    def evaluate(self, x, y=None):
        return self.evaluate_at(x, y, None)


@dataclass
class CustomProfile(HeatFluxProfile):
    """Wrap any callable f(x) or f(x, y)."""
    func: Callable

    def evaluate(self, x: Union[float, np.ndarray], y: Optional[Union[float, np.ndarray]] = None) -> Union[float, np.ndarray]:
        try:
            return self.func(x, y)
        except TypeError:
            return self.func(x)
