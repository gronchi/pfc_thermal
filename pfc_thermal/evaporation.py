"""
Surface evaporation kinetics module for liquid metals and CPS plasma-facing components.

For equal surface and vapor temperatures, the Hertz-Knudsen flux is:
  m_dot_evap = alpha_e * sqrt(M / (2*pi*R*T_s)) * max(0, P_sat(T_s) - P_back)  [kg/(m^2*s)]
  q_evap = m_dot_evap * Delta_H_vap                                              [W/m^2]
"""

from abc import ABC, abstractmethod
from typing import Union
import numpy as np

from .materials import Material
from .materials_liquid import LiquidMetal, CPSComposite

R_GAS = 8.314462618  # [J/(mol*K)]


class EvaporationModel(ABC):
    """Abstract base class for surface evaporation models."""

    @abstractmethod
    def mass_flux(self, T_surf: Union[float, np.ndarray], P_back: Union[float, np.ndarray] = 0.0, T_vapor=None) -> Union[float, np.ndarray]:
        """Evaporative mass flux [kg/(m^2*s)] at surface temperature T_surf [K]."""
        pass

    @abstractmethod
    def heat_flux(self, T_surf: Union[float, np.ndarray], P_back: Union[float, np.ndarray] = 0.0, T_vapor=None) -> Union[float, np.ndarray]:
        """Evaporative cooling heat flux [W/m^2] at surface temperature T_surf [K]."""
        pass

    @abstractmethod
    def d_heat_flux_dT(self, T_surf: Union[float, np.ndarray], P_back: Union[float, np.ndarray] = 0.0, T_vapor=None) -> Union[float, np.ndarray]:
        """Derivative of evaporative heat flux with respect to surface temperature [W/(m^2*K)]."""
        pass


class NoEvaporation(EvaporationModel):
    """Zero evaporation model for non-volatile solid materials."""

    def mass_flux(self, T_surf: Union[float, np.ndarray], P_back: Union[float, np.ndarray] = 0.0, T_vapor=None) -> Union[float, np.ndarray]:
        return np.zeros_like(T_surf, dtype=float)

    def heat_flux(self, T_surf: Union[float, np.ndarray], P_back: Union[float, np.ndarray] = 0.0, T_vapor=None) -> Union[float, np.ndarray]:
        return np.zeros_like(T_surf, dtype=float)

    def d_heat_flux_dT(self, T_surf: Union[float, np.ndarray], P_back: Union[float, np.ndarray] = 0.0, T_vapor=None) -> Union[float, np.ndarray]:
        return np.zeros_like(T_surf, dtype=float)


class HertzKnudsenEvaporation(EvaporationModel):
    """
    Hertz-Knudsen-Langmuir kinetic evaporation model for liquid metals.

    Parameters:
    -----------
    liquid_metal : LiquidMetal instance (e.g. Lithium, Tin)
    alpha_e : Evaporation / condensation accommodation coefficient [0, 1] (default 1.0)
    """

    def __init__(self, liquid_metal: LiquidMetal, alpha_e: float = 1.0):
        if not isinstance(liquid_metal, LiquidMetal):
            raise TypeError(f"liquid_metal must be an instance of LiquidMetal, got {type(liquid_metal)}")
        if not 0.0 < alpha_e <= 1.0:
            raise ValueError(f"alpha_e must lie in (0, 1], got {alpha_e}")
        self.lm = liquid_metal
        self.alpha_e = float(alpha_e)
        self.M = float(liquid_metal.molar_mass)
        self.L_vap = float(liquid_metal.latent_heat_vap)

    def mass_flux(self, T_surf: Union[float, np.ndarray], P_back: Union[float, np.ndarray] = 0.0, T_vapor=None) -> Union[float, np.ndarray]:
        """
        Net evaporative mass flux into vacuum or against vapor back-pressure:
        Incoming vapor uses its own temperature if supplied. Net condensation
        is clipped: this is an evaporation-only approximation.
        """
        T = np.maximum(np.asarray(T_surf, float), 10.0)
        P_sat = self.lm.P_sat(T)
        Tv = T if T_vapor is None else np.asarray(T_vapor, float)
        if np.any(~np.isfinite(Tv)) or np.any(Tv <= 0) or np.any(np.asarray(P_back) < 0):
            raise ValueError("Vapor temperature must be positive and pressure nonnegative")
        delta_P = np.maximum(P_sat - P_back*np.sqrt(T/Tv), 0.0)
        coeff = self.alpha_e * np.sqrt(self.M / (2.0 * np.pi * R_GAS * T))
        result = coeff * delta_P
        return float(result) if np.ndim(result) == 0 else result

    def heat_flux(self, T_surf: Union[float, np.ndarray], P_back: Union[float, np.ndarray] = 0.0, T_vapor=None) -> Union[float, np.ndarray]:
        """
        Evaporative cooling power density [W/m^2]:
        q_evap = m_dot * Delta_H_vap
        """
        m_dot = self.mass_flux(T_surf, P_back, T_vapor=T_vapor)
        return m_dot * self.L_vap

    def d_heat_flux_dT(self, T_surf: Union[float, np.ndarray], P_back: Union[float, np.ndarray] = 0.0, T_vapor=None) -> Union[float, np.ndarray]:
        """
        Numerical derivative dq_evap / dT [W/(m^2*K)] for Newton iteration.
        Uses central differences with scaled perturbation to robustly handle the nonlinear P_sat(T).
        """
        T = np.maximum(np.asarray(T_surf, float), 10.0)
        h = np.maximum(1e-4, 1e-5 * T)
        q_plus = self.heat_flux(T + h, P_back, T_vapor=T_vapor)
        q_minus = self.heat_flux(T - h, P_back, T_vapor=T_vapor)
        slope = (q_plus - q_minus) / (2.0 * h)
        return np.maximum(slope, 0.0)


def create_evaporation_model(material: Material, alpha_e: float = 1.0, enabled: bool = True) -> EvaporationModel:
    """Helper to instantiate the appropriate evaporation model for a material."""
    if not enabled:
        return NoEvaporation()
    if isinstance(material, LiquidMetal):
        return HertzKnudsenEvaporation(material, alpha_e=alpha_e)
    if isinstance(material, CPSComposite):
        return HertzKnudsenEvaporation(material.liquid, alpha_e=alpha_e)
    return NoEvaporation()
