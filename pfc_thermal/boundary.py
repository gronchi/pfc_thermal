"""
Boundary conditions module for DiMES samples.

Models:
- In vacuum: surface radiation to vessel / ambient walls
- Surrounded by graphite: radiation exchange across gap and optional contact conduction
- Top face: incident plasma heat flux minus radiation to vacuum
- Side faces: radiation to graphite enclosure + contact conductance (default=0)
- Bottom face: radiation to graphite holder + contact conductance (default=0)
"""

from dataclasses import dataclass
from typing import Callable, Union, Optional, Any
import numpy as np

STEFAN_BOLTZMANN = 5.670374419e-8  # [W/(m^2 * K^4)]

Temperature = Union[float, Callable[[float], float]]


def _reservoir_temperature(value: Temperature, t: float, name: str) -> float:
    """Evaluate a constant or time-dependent reservoir temperature [K]."""
    result = float(value(t)) if callable(value) else float(value)
    if not np.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be finite and positive, got {result} at t={t}")
    return result


@dataclass
class GapClosureModel:
    """
    Dynamic thermal expansion gap closure model for DiMES samples.

    As the sample heats up, it thermally expands radially:
      Delta_R(T) = R_0 * alpha_L * (T_mean - T_ref)
      delta(t) = delta_0 - Delta_R(T)

    When clearance gap delta(t) approaches zero, microscopic asperities make
    contact and side contact conduction h_contact_side activates smoothly:
      h_eff = h_closed / (1 + exp(delta / roughness))

    Parameters:
    -----------
    initial_gap_radial : Initial cold radial clearance gap [m] (default 100 um = 1e-4 m)
    h_contact_closed : Contact conductance when gap closes [W/(m^2*K)] (default 1500 W/(m^2*K))
    roughness_scale : Surface roughness scale [m] for smooth asperity contact (default 10 um = 1e-5 m)
    T_ref : Reference cold assembly temperature [K] (default 300 K)
    enabled : Whether gap closure mechanism is active (default True)
    """
    initial_gap_radial: float = 1.0e-4  # 100 microns
    h_contact_closed: float = 1500.0   # W/(m^2 * K)
    roughness_scale: float = 1.0e-5    # 10 microns
    T_ref: float = 300.0               # Kelvin
    enabled: bool = True

    def __post_init__(self):
        if not np.isfinite(self.initial_gap_radial):
            raise ValueError("initial_gap_radial must be finite")
        if not np.isfinite(self.h_contact_closed) or self.h_contact_closed < 0:
            raise ValueError("h_contact_closed must be finite and nonnegative")
        if not np.isfinite(self.roughness_scale) or self.roughness_scale <= 0:
            raise ValueError("roughness_scale must be finite and positive")
        if not np.isfinite(self.T_ref) or self.T_ref <= 0:
            raise ValueError("T_ref must be finite and positive")

    def calculate_gap(self, T_mean: float, R_sample: float, alpha_L: float) -> float:
        """
        Remaining radial clearance gap [m]:
        delta(T) = delta_0 - R_0 * alpha_L * max(T_mean - T_ref, 0)
        """
        if not self.enabled:
            return self.initial_gap_radial
        expansion = R_sample * alpha_L * max(T_mean - self.T_ref, 0.0)
        return float(self.initial_gap_radial - expansion)

    def effective_h_contact(self, gap_radial: float) -> float:
        """
        Effective side contact conductance via smooth Fermi-Dirac asperity contact:
        h_eff = h_closed / (1 + exp(gap / roughness))

        Zero nominal clearance (``gap_radial == 0``) is the 50% asperity-engagement
        midpoint (``h_eff = 0.5 * h_contact_closed``); reaching 95% of ``h_closed``
        requires roughly ``3 * roughness_scale`` of compressive interference.
        """
        if not self.enabled:
            return 0.0
        scaled_gap = np.clip(gap_radial / self.roughness_scale, -50.0, 50.0)
        return float(self.h_contact_closed / (1.0 + np.exp(scaled_gap)))


@dataclass
class ConvectiveCooling:
    """Active convective cooling boundary law (e.g. water/He-cooled CuCrZr tube bore).

    Models ``q_cool = h_coolant(T_wall, t) * (T_wall - T_coolant(t))`` [W/m²].

    Parameters
    ----------
    h_coolant : float or callable
        Heat transfer coefficient [W/(m²·K)], either a nonnegative constant or a
        callable ``h(T_wall, t)`` (e.g. Sieder-Tate / subcooled boiling correlation).
    T_coolant : float or callable
        Bulk coolant temperature [K], constant or callable ``T_coolant(t)``.
    """

    h_coolant: Union[float, Callable[[np.ndarray, float], np.ndarray]] = 5.0e4
    T_coolant: Temperature = 323.15

    def __post_init__(self):
        if not callable(self.h_coolant):
            val = float(self.h_coolant)
            if not np.isfinite(val) or val < 0.0:
                raise ValueError("h_coolant must be finite and nonnegative")
            self.h_coolant = val
        if not callable(self.T_coolant):
            val = float(self.T_coolant)
            if not np.isfinite(val) or val <= 0.0:
                raise ValueError("T_coolant must be finite and positive")
            self.T_coolant = val

    def coolant_temperature(self, t: float = 0.0) -> float:
        temp = float(self.T_coolant(t)) if callable(self.T_coolant) else float(self.T_coolant)
        if not np.isfinite(temp) or temp <= 0.0:
            raise ValueError("T_coolant must be finite and positive")
        return temp

    def flux_and_derivative(
        self, T_wall: np.ndarray, t: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(q_cool [W/m²], dq_cool/dT [W/(m²·K)])`` at wall temperatures ``T_wall``."""
        T = np.asarray(T_wall, dtype=float)
        Tc = self.coolant_temperature(t)
        if not callable(self.h_coolant):
            h = float(self.h_coolant)
            return h * (T - Tc), np.full_like(T, h, dtype=float)
        h0 = np.asarray(self.h_coolant(T, t), dtype=float)
        if np.any(~np.isfinite(h0)) or np.any(h0 < 0.0):
            raise ValueError("h_coolant(T_wall, t) must be finite and nonnegative")
        q0 = h0 * (T - Tc)
        dT = np.maximum(1e-4, 1e-5 * np.abs(T))
        qp = np.asarray(self.h_coolant(T + dT, t), dtype=float) * (T + dT - Tc)
        qm = np.asarray(self.h_coolant(T - dT, t), dtype=float) * (T - dT - Tc)
        dq = np.maximum((qp - qm) / (2.0 * dT), 0.0)
        return q0, dq


@dataclass
class BoundaryConditions:
    """
    Thermal boundary conditions for a DiMES sample in tokamak vacuum surrounded by graphite.

    Parameters:
    -----------
    T_vessel : Vacuum vessel wall / ambient chamber temperature [K] (default 300 K),
               constant or a callable T_vessel(t)
    T_graphite : Surrounding graphite holder temperature [K] (default 300 K), constant
                 or a callable T_graphite(t). The holder is a prescribed reservoir: a
                 constant value ignores holder heating by the plasma and by the sample,
                 which biases fitted contact conductances. Supply a measured or modeled
                 holder history when it matters.
    emissivity_graphite : Emissivity of surrounding ATJ graphite walls [-] (default 0.85)
    h_contact_side : Contact thermal conductance between sample side and graphite [W/(m^2*K)]
                     Default = 0.0 (pure radiation loss, as requested)
    h_contact_bottom : Contact thermal conductance between sample bottom and graphite [W/(m^2*K)]
                       Default = 0.0 (pure radiation loss, as requested)
    gap_model : Optional dynamic GapClosureModel for thermal expansion contact
    """
    T_vessel: Temperature = 300.0  # Kelvin
    T_graphite: Temperature = 300.0  # Kelvin
    emissivity_graphite: float = 0.85
    h_contact_side: float = 0.0  # W/(m^2 * K)
    h_contact_bottom: float = 0.0  # W/(m^2 * K)
    gap_model: Optional[GapClosureModel] = None
    evaporation_model: Optional[Any] = None
    vapor_shielding_model: Optional[Any] = None
    divertlet_cavity: Optional[Any] = None
    cps_hydraulics: Optional[Any] = None

    def __post_init__(self):
        if not 0 <= self.emissivity_graphite <= 1:
            raise ValueError("Graphite emissivity must lie in [0, 1]")
        if any(not np.isfinite(v) or v < 0
               for v in (self.h_contact_side, self.h_contact_bottom)):
            raise ValueError("Contact conductances must be finite and nonnegative")
        # Constant temperatures are checked now; callables when evaluated.
        self.vessel_temperature(0.0)
        self.graphite_temperature(0.0)

    @property
    def time_dependent(self) -> bool:
        return callable(self.T_vessel) or callable(self.T_graphite)

    def vessel_temperature(self, t: float = 0.0) -> float:
        """Vessel reservoir temperature [K] at time t [s]."""
        return _reservoir_temperature(self.T_vessel, t, "T_vessel")

    def graphite_temperature(self, t: float = 0.0) -> float:
        """Graphite holder reservoir temperature [K] at time t [s]."""
        return _reservoir_temperature(self.T_graphite, t, "T_graphite")

    def effective_gap_emissivity(self, eps_sample: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Effective radiative exchange factor between sample and enclosing graphite pocket:
        F_sg = 1 / (1/eps_sample + 1/eps_graphite - 1)
        """
        eps = np.clip(np.asarray(eps_sample, float), 0., 1.)
        graphite = self.emissivity_graphite
        denominator = eps + graphite - eps*graphite
        return np.divide(eps*graphite, denominator,
                         out=np.zeros_like(eps), where=denominator > 0)

    def top_radiation_flux(self, T_surf: Union[float, np.ndarray],
                           eps_sample: Union[float, np.ndarray], t: float = 0.0) -> Union[float, np.ndarray]:
        """
        Radiative heat loss from top surface directly to vacuum vessel:
        q_rad = eps_sample * sigma * (T_surf^4 - T_vessel^4) [W/m^2]
        """
        T_clamped = np.maximum(T_surf, 10.0)
        return eps_sample * STEFAN_BOLTZMANN * (T_clamped**4 - self.vessel_temperature(t)**4)

    def side_heat_loss(self, T_side: Union[float, np.ndarray],
                       eps_sample: Union[float, np.ndarray], t: float = 0.0) -> Union[float, np.ndarray]:
        """
        Total heat loss from side faces to surrounding graphite:
        q_side = q_rad_gap + q_contact_conduction [W/m^2]
        """
        T_clamped = np.maximum(T_side, 10.0)
        T_g = self.graphite_temperature(t)
        F_sg = self.effective_gap_emissivity(eps_sample)
        q_rad = F_sg * STEFAN_BOLTZMANN * (T_clamped**4 - T_g**4)
        q_cond = self.h_contact_side * (T_clamped - T_g)
        return q_rad + q_cond

    def bottom_heat_loss(self, T_bot: Union[float, np.ndarray],
                         eps_sample: Union[float, np.ndarray], t: float = 0.0) -> Union[float, np.ndarray]:
        """
        Total heat loss from bottom face to graphite holder:
        q_bot = q_rad_gap + q_contact_conduction [W/m^2]
        """
        T_clamped = np.maximum(T_bot, 10.0)
        T_g = self.graphite_temperature(t)
        F_sg = self.effective_gap_emissivity(eps_sample)
        q_rad = F_sg * STEFAN_BOLTZMANN * (T_clamped**4 - T_g**4)
        q_cond = self.h_contact_bottom * (T_clamped - T_g)
        return q_rad + q_cond

    def linearized_top_radiation_coeff(self, T_surf: Union[float, np.ndarray],
                                       eps_sample: Union[float, np.ndarray],
                                       T_env: Optional[Union[float, np.ndarray]] = None) -> Union[float, np.ndarray]:
        """Linearized radiation heat transfer coefficient h_rad [W/(m^2*K)] for top surface."""
        T_c = np.maximum(T_surf, 10.0)
        T_e = self.vessel_temperature() if T_env is None else T_env
        return eps_sample * STEFAN_BOLTZMANN * (T_c + T_e) * (T_c**2 + T_e**2)

    def linearized_graphite_gap_coeff(self, T_face: Union[float, np.ndarray],
                                      eps_sample: Union[float, np.ndarray],
                                      T_env: Optional[Union[float, np.ndarray]] = None) -> Union[float, np.ndarray]:
        """Linearized radiation heat transfer coefficient h_rad [W/(m^2*K)] for graphite gap."""
        T_c = np.maximum(T_face, 10.0)
        T_e = self.graphite_temperature() if T_env is None else T_env
        F_sg = self.effective_gap_emissivity(eps_sample)
        return F_sg * STEFAN_BOLTZMANN * (T_c + T_e) * (T_c**2 + T_e**2)
