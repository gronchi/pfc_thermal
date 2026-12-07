"""
Divertlet / Vapor Box Cavity model for liquid metal plasma-facing components.

Models a recessed divertlet cup / baffled cavity containing liquid metal without
requiring expensive 3D MHD computations. Solves the neutral particle and mass
balance inside the cavity to determine:
- Cavity neutral vapor density n_v [atoms/m^3]
- Cavity vapor back-pressure P_v [Pa]
- Re-condensation onto cooled divertlet sidewalls [kg/s]
- Vapor leakage through the entrance aperture into the tokamak SOL [kg/s]
- Retention / trapping efficiency of the divertlet geometry.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np

R_GAS = 8.314462618
K_BOLTZMANN = 1.380649e-23
AVOGADRO = 6.02214076e23


@dataclass
class DivertletCavity:
    """
    Zero-D / lumped-conductance model for a recessed divertlet cavity.

    Parameters:
    -----------
    target_area_m2 : Area of the liquid metal CPS target at cavity floor [m^2]
    recess_depth_m : Depth of the cavity recess H [m] (e.g. 0.010 m = 10 mm)
    aperture_area_m2 : Area of entrance aperture / slit connecting cavity to SOL [m^2]
    wall_area_m2 : Surface area of side/baffle walls available for condensation [m^2]
    T_wall : Temperature of the condensing baffle walls [K] (default 450 K)
    sticking_coeff : Condensation sticking probability on baffle walls [0, 1] (default 0.95)
    molar_mass : Molar mass of vapor atoms [kg/mol] (default 0.006941 for Li)
    quasi_steady : If True, uses instantaneous quasi-steady neutral balance (fast & robust)
    T_gas : Prescribed isothermal vapor temperature [K]; defaults to T_wall.
            Cold walls are absorbing sinks; wall re-emission is not modeled.
    """
    target_area_m2: float
    recess_depth_m: float = 0.010
    aperture_area_m2: Optional[float] = None
    wall_area_m2: Optional[float] = None
    T_wall: float = 450.0
    sticking_coeff: float = 0.95
    molar_mass: float = 0.006941
    quasi_steady: bool = True
    T_gas: Optional[float] = None  # prescribed isothermal neutral temperature [K]

    # State variables
    n_vapor: float = 0.0       # [atoms/m^3]
    P_vapor: float = 0.0       # [Pa]
    m_escaped: float = 0.0     # [kg] cumulative leakage to SOL
    m_condensed: float = 0.0   # [kg] cumulative condensed on walls

    def __post_init__(self):
        if self.target_area_m2 <= 0:
            raise ValueError(f"target_area_m2 must be positive, got {self.target_area_m2}")
        if self.recess_depth_m <= 0:
            raise ValueError(f"recess_depth_m must be positive, got {self.recess_depth_m}")
        # Default aperture is equal to target area if not specified
        if self.aperture_area_m2 is None:
            self.aperture_area_m2 = self.target_area_m2
        # Default sidewall area: perimeter of circular cup * depth
        if self.wall_area_m2 is None:
            perimeter = 2.0 * np.sqrt(np.pi * self.target_area_m2)
            self.wall_area_m2 = perimeter * self.recess_depth_m
        if self.T_gas is None:
            self.T_gas = self.T_wall
        for value in (self.target_area_m2, self.recess_depth_m, self.molar_mass,
                      self.T_wall, self.T_gas):
            if not np.isfinite(value) or value <= 0:
                raise ValueError("Cavity dimensions, temperatures and molar mass must be positive")
        for value in (self.aperture_area_m2, self.wall_area_m2):
            if not np.isfinite(value) or value < 0:
                raise ValueError("Cavity areas must be finite and nonnegative")
        if not np.isfinite(self.sticking_coeff) or not 0 <= self.sticking_coeff <= 1:
            raise ValueError("Sticking coefficient must lie in [0, 1]")

        self.volume_m3 = self.target_area_m2 * self.recess_depth_m
        # Dushman Clausing factor for molecular transmission through a circular duct:
        # W = 1 / (1 + 0.75 * L / D_eq), matching the exact Knudsen limit 4*D/(3*L).
        d_eq = max(2.0 * np.sqrt(self.aperture_area_m2 / np.pi), 1e-4)
        self.clausing_factor = float(1.0 / (1.0 + 0.75 * self.recess_depth_m / d_eq))

    def reset(self):
        """Start an independent exposure with an empty cavity."""
        self.n_vapor = self.P_vapor = self.m_escaped = self.m_condensed = 0.0

    def conductances(self):
        v = self.thermal_velocity(self.T_gas)
        return self.conductance_aperture(v), self.conductance_condensation(v)

    def commit(self, density, dt):
        """Commit a coupled backward-Euler (or algebraic steady) solution."""
        if not np.isfinite(dt) or dt < 0 or density < 0 or not np.isfinite(density):
            raise ValueError("Invalid cavity state or timestep")
        self.n_vapor = float(density)
        self.P_vapor = self.n_vapor * K_BOLTZMANN * self.T_gas
        esc, cond = self.conductances()
        self.m_escaped += esc*density*dt*self.molar_mass/AVOGADRO
        self.m_condensed += cond*density*dt*self.molar_mass/AVOGADRO

    def thermal_velocity(self, T_gas: float) -> float:
        """Mean thermal speed of neutral vapor atoms [m/s]."""
        T = np.maximum(float(T_gas), 10.0)
        return float(np.sqrt(8.0 * R_GAS * T / (np.pi * self.molar_mass)))

    def conductance_aperture(self, v_th: float) -> float:
        """Knudsen molecular escape conductance [m^3/s]."""
        return 0.25 * self.aperture_area_m2 * v_th * self.clausing_factor

    def conductance_condensation(self, v_th: float) -> float:
        """Effective condensation sink conductance on walls [m^3/s]."""
        return 0.25 * self.wall_area_m2 * v_th * self.sticking_coeff

    def update(self, dt: float, T_target: float, m_dot_evap_flux: float) -> float:
        """
        Advance cavity vapor state over time step dt [s].

        Parameters:
        -----------
        dt : Timestep [s]
        T_target : Retained for API compatibility; gas temperature is prescribed by T_gas.
        m_dot_evap_flux : Evaporation mass flux from target [kg/(m^2*s)]

        Returns:
        --------
        P_vapor : Cavity vapor back-pressure [Pa]
        """
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("dt must be finite and nonnegative")
        if dt == 0:
            return self.P_vapor
        T_gas = self.T_gas
        v_th = self.thermal_velocity(T_gas)
        C_esc = self.conductance_aperture(v_th)
        C_cond = self.conductance_condensation(v_th)
        total_sink = C_esc + C_cond

        # Evaporated atom rate [atoms/s]
        if not np.isfinite(m_dot_evap_flux) or m_dot_evap_flux < 0:
            raise ValueError("Evaporative source must be finite and nonnegative")
        m_dot_total = float(m_dot_evap_flux) * self.target_area_m2
        N_dot_evap = (m_dot_total / self.molar_mass) * AVOGADRO

        if self.quasi_steady:
            if total_sink == 0:
                if N_dot_evap > 0:
                    raise ValueError("No prescribed-source steady state in a sealed cavity")
                return self.P_vapor
            self.n_vapor = N_dot_evap / total_sink
            integral_n = self.n_vapor * dt
        elif total_sink == 0:
            integral_n = self.n_vapor*dt + .5*N_dot_evap/self.volume_m3*dt**2
            self.n_vapor += N_dot_evap/self.volume_m3*dt
        else:
            # Dynamic ODE: V * dn/dt = N_dot_evap - total_sink * n
            tau = self.volume_m3 / total_sink
            n_inf = N_dot_evap / total_sink
            one_minus_factor = -np.expm1(-dt/tau)
            integral_n = n_inf*dt + (self.n_vapor-n_inf)*tau*one_minus_factor
            self.n_vapor += (n_inf-self.n_vapor)*one_minus_factor

        # Cavity static vapor pressure P = n * k_B * T [Pa]
        self.P_vapor = float(self.n_vapor * K_BOLTZMANN * T_gas)

        # Mass accounting
        self.m_escaped += integral_n*C_esc*self.molar_mass/AVOGADRO
        self.m_condensed += integral_n*C_cond*self.molar_mass/AVOGADRO

        return self.P_vapor

    @property
    def retention_efficiency(self) -> float:
        """Condensed fraction of cumulative outgoing mass (excludes gas storage)."""
        total = self.m_escaped + self.m_condensed
        if total <= 0.0:
            return 1.0
        return float(self.m_condensed / total)
