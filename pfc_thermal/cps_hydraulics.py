"""
Capillary replenishment and dryout limit hydraulics for CPS liquid metal divertors.

Models:
- Laplace-Young capillary driving head in porous mesh
- Darcy viscous drag through porous matrix
- Transverse magnetic field MHD pressure drop (Hartmann / Lorentz drag)
- Capillary limit mass replenishment flux m_dot_cap_max [kg/(m^2*s)]
- Critical Heat Flux (CHF) for capillary dryout [W/m^2]
- Dynamic liquid surface recession and bare-mesh dryout tracking.
"""

from dataclasses import dataclass
from typing import Optional, Union
import numpy as np

from .materials_liquid import LiquidMetal, CPSComposite


@dataclass
class CPSHydraulics:
    """
    Evaluates capillary driving limits and dryout risks in a CPS divertor sample.

    Parameters:
    -----------
    pore_radius_m : Characteristic pore radius [m] (default 25 um)
    porosity : Volume void fraction of mesh [0, 1] (default 0.5)
    permeability_m2 : Darcy permeability [m^2]
    wick_length_m : Liquid replenishment path length [m] (e.g. sample thickness, default 0.005 m = 5 mm)
    contact_angle_deg : Liquid-solid wetting contact angle (default 0 deg for fully wetted W-Li)
    B_field_T : Transverse magnetic field strength [Tesla] (default 2.0 T)
    wall_conductance_ratio : Pore mesh electrical conductance ratio c_w (default 0.05)
    initial_liquid_overlayer_m : Initial excess liquid layer above mesh [m] (default 50 um)
    """
    pore_radius_m: float = 25.0e-6
    porosity: float = 0.5
    permeability_m2: Optional[float] = None
    wick_length_m: float = 0.005
    contact_angle_deg: float = 0.0
    B_field_T: float = 2.0
    wall_conductance_ratio: float = 0.05
    initial_liquid_overlayer_m: float = 5.0e-5

    # State tracking
    film_thickness_m: float = 5.0e-5
    dryout_occurred: bool = False
    dryout_time: Optional[float] = None

    def __post_init__(self):
        if self.pore_radius_m <= 0:
            raise ValueError(f"pore_radius_m must be positive, got {self.pore_radius_m}")
        if not 0.0 < self.porosity < 1.0:
            raise ValueError(f"porosity must lie in (0, 1), got {self.porosity}")
        if self.permeability_m2 is None:
            eps = self.porosity
            # Blake-Kozeny permeability
            self.permeability_m2 = (eps**3 * self.pore_radius_m**2) / (37.5 * (1.0 - eps)**2)
        for value in (self.pore_radius_m, self.wick_length_m, self.permeability_m2):
            if not np.isfinite(value) or value <= 0:
                raise ValueError("Pore radius, wick length and permeability must be positive")
        for value in (self.B_field_T, self.wall_conductance_ratio, self.initial_liquid_overlayer_m):
            if not np.isfinite(value) or value < 0:
                raise ValueError("Field, wall conductance and overlayer must be nonnegative")
        if not np.isfinite(self.contact_angle_deg) or not 0 <= self.contact_angle_deg <= 180:
            raise ValueError("Contact angle must lie in [0, 180]")
        self.reset()

    def reset(self):
        self.film_thickness_m = float(self.initial_liquid_overlayer_m)
        self.dryout_occurred = False
        self.dryout_time = None

    def capillary_pressure_head(self, liquid_metal: LiquidMetal, T_surf: float) -> float:
        """
        Maximum Laplace-Young capillary pressure driving refill [Pa]:
        Delta_P_cap = (2 * gamma_st * cos(theta)) / r_pore
        """
        gamma = float(liquid_metal.gamma_st(T_surf))
        cos_theta = np.cos(np.radians(self.contact_angle_deg))
        return float(2.0 * gamma * max(cos_theta, 0.0) / self.pore_radius_m)

    def max_replenishment_flux(self, liquid_metal: LiquidMetal, T_surf: float) -> float:
        """
        Maximum sustainable replenishment mass flux m_dot_cap_max [kg/(m^2*s)]
        balancing capillary head against Darcy viscous losses and MHD drag.
        """
        if T_surf <= liquid_metal.T_melt:
            return 0.0
        P_cap = self.capillary_pressure_head(liquid_metal, T_surf)
        mu = float(liquid_metal.mu(T_surf))
        rho = float(liquid_metal.rho(T_surf))
        L = self.wick_length_m
        kappa = self.permeability_m2

        # Viscous hydraulic resistance: Delta_P_visc / (m_dot / rho) = mu * L / kappa
        R_visc = (mu * L / kappa) / rho

        # MHD drag resistance: Delta_P_MHD / (m_dot / rho) ~ sigma_el * B^2 * L * c_w
        # Electrical conductivity of liquid lithium ~ 3e6 S/m, tin ~ 2e6 S/m
        sigma_el = 3.0e6 if liquid_metal.name.lower().startswith("li") else 2.0e6
        R_mhd = (sigma_el * (self.B_field_T**2) * L * self.wall_conductance_ratio) / rho

        total_resistance = R_visc + R_mhd
        if total_resistance <= 0.0:
            return 1e6
        return float(P_cap / total_resistance)

    def critical_heat_flux(self, liquid_metal: LiquidMetal, T_surf: float) -> float:
        """Evaporative supply limit [W/m^2], not total incident CHF."""
        m_dot_max = self.max_replenishment_flux(liquid_metal, T_surf)
        return float(m_dot_max * liquid_metal.latent_heat_vap)

    def update(self, dt: float, liquid_metal: LiquidMetal, T_surf: float,
               m_dot_evap_flux: float, current_time: float = 0.0) -> dict:
        """
        Advance hydraulic state and check for dryout.

        Returns diagnostic dictionary:
        - 'm_dot_cap_max': Maximum replenishment flux [kg/(m^2*s)]
        - 'margin_to_dryout': Ratio m_dot_cap_max / m_dot_evap (>1 is safe, <1 is starving)
        - 'film_thickness_um': Remaining surface liquid thickness [um]
        - 'dryout': Whether dryout has occurred.
        """
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("dt must be finite and nonnegative")
        m_dot_max = self.max_replenishment_flux(liquid_metal, T_surf)
        m_evap = max(float(m_dot_evap_flux), 0.0)
        rho = float(liquid_metal.rho(T_surf))

        # Net liquid consumption beyond maximum capillary replenishment
        net_recession_rate = max(0.0, m_evap - m_dot_max) / rho
        old_thickness = self.film_thickness_m
        self.film_thickness_m = max(0.0, self.film_thickness_m - net_recession_rate * dt)

        if (dt > 0 and net_recession_rate > 0 and self.film_thickness_m <= 0.0
                and not self.dryout_occurred):
            self.dryout_occurred = True
            self.dryout_time = float(max(0.0, current_time-dt + old_thickness/net_recession_rate))

        margin = m_dot_max / np.maximum(m_evap, 1e-12)
        return {
            "m_dot_cap_max": m_dot_max,
            "margin_to_dryout": margin,
            "film_thickness_um": self.film_thickness_m * 1e6,
            "dryout": self.dryout_occurred,
            "dryout_time": self.dryout_time,
        }
