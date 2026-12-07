"""
Vapor shielding models for liquid metal plasma-facing components.

Models the mitigation of incoming parallel plasma heat flux caused by volumetric
excitation and line radiation of evaporated liquid metal atoms (e.g. Li I, Li II, Sn):
  q_effective = (1 - eta_vs) * q_plasma
where eta_vs in [0, 1) is the vapor shielding efficiency.
"""

from abc import ABC, abstractmethod
from typing import Union, Optional
import numpy as np
from scipy.special import expit

R_GAS = 8.314462618


class VaporShieldingModel(ABC):
    """Abstract base class for vapor shielding models."""

    @abstractmethod
    def shielding_fraction(self, T_surf: Union[float, np.ndarray],
                           m_dot_evap: Union[float, np.ndarray],
                           **kwargs) -> Union[float, np.ndarray]:
        """
        Fraction of incoming heat flux dissipated by the vapor cloud:
        eta_vs in [0, 1).
        """
        pass

    def effective_heat_flux(self, q_plasma: Union[float, np.ndarray],
                            T_surf: Union[float, np.ndarray],
                            m_dot_evap: Union[float, np.ndarray],
                            **kwargs) -> Union[float, np.ndarray]:
        """Effective heat flux penetrating the vapor cloud to reach the target."""
        eta = self.shielding_fraction(T_surf, m_dot_evap, **kwargs)
        return (1.0 - eta) * q_plasma


class NoVaporShielding(VaporShieldingModel):
    """No shielding: full plasma heat flux deposits directly onto target."""

    def shielding_fraction(self, T_surf: Union[float, np.ndarray],
                           m_dot_evap: Union[float, np.ndarray],
                           **kwargs) -> Union[float, np.ndarray]:
        return np.zeros_like(T_surf, dtype=float)


class SigmoidVaporShielding(VaporShieldingModel):
    """
    Uncalibrated empirical closure; defaults are illustrative, not experimental fits.

    eta_vs = eta_max * (m_dot^n) / (m_dot^n + m_dot_crit^n)

    Parameters:
    -----------
    eta_max : Asymptotic maximum shielding fraction (default 0.75, i.e. 75% load dissipated)
    m_dot_crit : Critical evaporative mass flux for 50% max shielding [kg/(m^2*s)] (default 2e-4)
    steepness_n : Transition exponent (default 2.5)
    """

    def __init__(self, eta_max: float = 0.75, m_dot_crit: float = 2.0e-4, steepness_n: float = 2.5):
        if not 0.0 <= eta_max < 1.0:
            raise ValueError(f"eta_max must lie in [0, 1), got {eta_max}")
        if not np.isfinite(m_dot_crit) or m_dot_crit <= 0.0:
            raise ValueError(f"m_dot_crit must be positive, got {m_dot_crit}")
        self.eta_max = float(eta_max)
        self.m_dot_crit = float(m_dot_crit)
        self.n = float(steepness_n)
        if not np.isfinite(self.n) or self.n <= 0:
            raise ValueError("steepness_n must be finite and positive")

    def shielding_fraction(self, T_surf: Union[float, np.ndarray],
                           m_dot_evap: Union[float, np.ndarray],
                           **kwargs) -> Union[float, np.ndarray]:
        m = np.maximum(np.asarray(m_dot_evap, float), 0.0)
        with np.errstate(divide="ignore"):
            fraction = self.eta_max * expit(self.n * (np.log(m)-np.log(self.m_dot_crit)))
        return float(fraction) if np.ndim(fraction) == 0 else fraction


class ArealDensityVaporShielding(VaporShieldingModel):
    """
    Vapor shielding based on estimated line-integrated neutral/ion column density.

    N_vapor = (m_dot / M) * N_A * (L_cloud / v_th)  [atoms/m^2]
    This is a steady residence-time estimate unless column_density is supplied
    by the cavity. The opacity closure is not an atomic radiation calculation.
    eta_vs = eta_max * (1 - exp(-N_vapor / N_crit))

    Parameters:
    -----------
    molar_mass : Molar mass of vapor atoms [kg/mol] (default 0.00694 for Li)
    cloud_length_m : Characteristic vapor cloud thickness [m] (default 0.02 m = 2 cm)
    eta_max : Maximum shielding fraction (default 0.80)
    N_crit : Critical column density for opacity [atoms/m^2] (default 5e19)
    """

    def __init__(self, molar_mass: float = 0.006941, cloud_length_m: float = 0.02,
                 eta_max: float = 0.80, N_crit: float = 5.0e19):
        self.M = float(molar_mass)
        self.L = float(cloud_length_m)
        self.eta_max = float(eta_max)
        self.N_crit = float(N_crit)
        if any(not np.isfinite(x) or x <= 0 for x in (self.M, self.L, self.N_crit)):
            raise ValueError("Molar mass, cloud length and N_crit must be positive")
        if not 0 <= self.eta_max < 1:
            raise ValueError("eta_max must lie in [0, 1)")

    def shielding_fraction(self, T_surf: Union[float, np.ndarray],
                           m_dot_evap: Union[float, np.ndarray],
                           **kwargs) -> Union[float, np.ndarray]:
        T = np.maximum(np.asarray(T_surf, float), 10.0)
        m = np.maximum(np.asarray(m_dot_evap, float), 0.0)
        v_th = np.sqrt(8.0 * R_GAS * T / (np.pi * self.M))
        tau = self.L / np.maximum(v_th, 10.0)
        n_column = (m / self.M) * tau * 6.02214076e23  # [atoms/m^2]
        if "column_density" in kwargs:
            n_column = np.broadcast_to(np.asarray(kwargs["column_density"], float), T.shape)
            if np.any(~np.isfinite(n_column)) or np.any(n_column < 0):
                raise ValueError("Column density must be finite and nonnegative")
        fraction = self.eta_max * -np.expm1(-n_column / self.N_crit)
        return float(fraction) if np.ndim(fraction) == 0 else fraction


def create_vapor_shielding_model(model: Union[str, VaporShieldingModel, None] = None,
                                 eta_max: Optional[float] = None, **kwargs) -> VaporShieldingModel:
    """Instantiate a vapor shielding model from a string key or existing instance."""
    if model is None or (isinstance(model, str) and model.lower() in ("none", "off", "disabled")):
        return NoVaporShielding()
    if isinstance(model, VaporShieldingModel):
        return model
    key = str(model).lower().strip().replace(" ", "_")
    extra = dict(kwargs)
    if eta_max is not None:
        extra["eta_max"] = eta_max
    if key in ("sigmoid", "empirical"):
        return SigmoidVaporShielding(**extra)
    if key in ("areal_density", "density", "column"):
        return ArealDensityVaporShielding(**extra)
    raise ValueError(f"Unknown vapor shielding model '{model}'. Available: 'none', 'sigmoid', 'areal_density'")
