"""
Liquid metal and Capillary Porous System (CPS) composite materials for DiMES.

Provides:
- LiquidMetal: Material subclass containing phase-change thermophysics, surface tension,
  viscosity, and saturated vapor pressure for fusion liquid metals (Li, Sn).
- Lithium: Pure Lithium (solid, liquid, evaporation parameters).
- Tin: Pure Tin (solid, liquid, evaporation parameters).
- CPSComposite: Refractory metal mesh (e.g. Tungsten, 316L) infiltrated with liquid metal,
  providing effective density, specific heat, thermal conductivity, and pore structure.
"""

from dataclasses import dataclass
from typing import Callable, Union, Optional, Literal
import numpy as np

from .materials import Material, Tungsten, StainlessSteel316L


@dataclass
class LiquidMetal(Material):
    """
    Representation of a liquid metal with surface tension, viscosity, and vapor pressure.

    Parameters:
    -----------
    T_melt : Melting temperature [K]
    T_boil : Normal boiling temperature at 1 atm [K]
    latent_heat_fusion : Latent heat of melting [J/kg]
    latent_heat_vap : Latent heat of vaporization [J/kg]
    molar_mass : Molar mass [kg/mol]
    surface_tension : Surface tension gamma_st(T) [N/m]
    viscosity : Dynamic viscosity mu(T) [Pa*s]
    vapor_pressure : Saturated vapor pressure P_sat(T) [Pa]
    """
    T_melt: float = 453.69
    T_boil: float = 1617.2
    latent_heat_fusion: float = 4.3e5   # [J/kg]
    latent_heat_vap: float = 1.96e7     # [J/kg]
    molar_mass: float = 0.006941        # [kg/mol]
    surface_tension: Union[float, Callable[[Union[float, np.ndarray]], Union[float, np.ndarray]]] = 0.35
    viscosity: Union[float, Callable[[Union[float, np.ndarray]], Union[float, np.ndarray]]] = 5.0e-4
    vapor_pressure: Callable[[Union[float, np.ndarray]], Union[float, np.ndarray]] = lambda T: np.zeros_like(T)
    melting_half_width: float = 15.0
    vapor_pressure_range: tuple = (730.0, 1970.0)
    vapor_pressure_source: str = ""

    def __post_init__(self):
        if self.melting_half_width <= 0 or self.molar_mass <= 0:
            raise ValueError("Melting half-width and molar mass must be positive")
        self.specific_heat_breakpoints = tuple(sorted(set((
            *self.specific_heat_breakpoints, self.T_melt - self.melting_half_width,
            self.T_melt, self.T_melt + self.melting_half_width))))

    def liquid_fraction(self, T):
        return _smooth_phase_fraction(T, self.T_melt, self.melting_half_width)

    def cp(self, T):
        """Apparent heat capacity including regularized fusion latent heat."""
        u = np.clip((np.asarray(T, float) - self.T_melt) / self.melting_half_width, -1., 1.)
        return super().cp(T) + self.latent_heat_fusion * .75 * (1-u*u) / self.melting_half_width

    def enthalpy_change(self, T, T_ref=300.0):
        # Material integrates self.cp, with quadrature split at the phase boundaries.
        # Its constant-cp shortcut must not bypass the latent contribution.
        if not callable(self.specific_heat):
            return (self.specific_heat * (np.asarray(T)-np.asarray(T_ref))
                    + self.latent_heat_fusion *
                    (self.liquid_fraction(T)-self.liquid_fraction(T_ref)))
        return super().enthalpy_change(T, T_ref)

    def P_sat(self, T: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Saturated vapor pressure [Pa] at temperature T [K]."""
        return self._evaluate(self.vapor_pressure, T)

    def gamma_st(self, T: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Surface tension [N/m] at temperature T [K]."""
        return self._evaluate(self.surface_tension, T)

    def mu(self, T: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Dynamic viscosity [Pa*s] at temperature T [K]."""
        return self._evaluate(self.viscosity, T)


def _smooth_phase_fraction(T: Union[float, np.ndarray], T_melt: float, half_width: float = 15.0) -> Union[float, np.ndarray]:
    """
    Smooth C^1 Hermite cubic transition fraction s in [0, 1] across melting zone:
      s(-1) = 0, s(+1) = 1, ds/du = 0 at boundaries.
    """
    u = np.clip((np.asarray(T, float) - T_melt) / half_width, -1.0, 1.0)
    return 0.5 + 0.75 * u - 0.25 * (u ** 3)


# ---------------------------------------------------------------------------
# Lithium (Li) Thermophysical Properties
# ---------------------------------------------------------------------------

def _li_k(T):
    T = np.maximum(T, 100.0)
    k_solid = 84.0 - 0.03 * (T - 300.0)
    k_liquid = 45.0 + 0.035 * np.maximum(T - 453.69, 0.0)
    s = _smooth_phase_fraction(T, 453.69, half_width=12.0)
    return (1.0 - s) * k_solid + s * k_liquid

def _li_cp(T):
    T = np.maximum(T, 100.0)
    cp_solid = 3500.0 + 3.0 * (T - 300.0)
    cp_liquid = 4180.0 - 0.4 * np.maximum(T - 453.69, 0.0)
    s = _smooth_phase_fraction(T, 453.69, half_width=12.0)
    return (1.0 - s) * cp_solid + s * cp_liquid

def _li_rho(T):
    T = np.maximum(T, 100.0)
    rho_solid = 534.0 - 0.10 * (T - 300.0)
    rho_liquid = 512.0 - 0.10 * (T - 453.69)
    s = _smooth_phase_fraction(T, 453.69, half_width=12.0)
    return (1.0 - s) * rho_solid + s * rho_liquid

def _li_vapor_pressure(T):
    """
    Saturated vapor pressure of Lithium [Pa].
    NIST TN 2273 Table 12, 730--1970 K, 5% expanded uncertainty.
    Outside this range the returned value is an extrapolation, not a
    validated sublimation correlation. https://doi.org/10.6028/NIST.TN.2273
    """
    T = np.maximum(T, 200.0)
    return 101325.0 * np.exp(12.976 - 18302.0 / T - .2239 * np.log(T))

def _li_surface_tension(T):
    """Liquid Lithium surface tension [N/m]."""
    T = np.maximum(T, 453.69)
    return np.maximum(0.398 - 1.0e-4 * (T - 453.69), 0.05)

def _li_viscosity(T):
    """Liquid Lithium dynamic viscosity [Pa*s] (Davison 1968 / Ohse 1985, 454--1600 K)."""
    T = np.maximum(T, 453.69)
    return np.exp(-4.164 - 0.6374 * np.log(T) + 292.1 / T)


Lithium = LiquidMetal(
    name="Lithium",
    density=_li_rho,
    thermal_conductivity=_li_k,
    specific_heat=_li_cp,
    emissivity=0.20,
    thermal_expansion=46.0e-6,
    melting_point=453.69,
    description="Pure Lithium (Li, Z=3) - Low-Z liquid metal",
    T_melt=453.69,
    T_boil=1617.2,
    latent_heat_fusion=4.3e5,   # ~3.0 kJ/mol
    latent_heat_vap=1.96e7,     # ~136 kJ/mol
    molar_mass=0.006941,        # 6.941 g/mol
    surface_tension=_li_surface_tension,
    viscosity=_li_viscosity,
    vapor_pressure=_li_vapor_pressure,
    melting_half_width=12.0,
    vapor_pressure_source="NIST TN 2273 Table 12, doi:10.6028/NIST.TN.2273",
    specific_heat_breakpoints=()
)


# ---------------------------------------------------------------------------
# Tin (Sn) Thermophysical Properties
# ---------------------------------------------------------------------------

def _sn_k(T):
    T = np.maximum(T, 100.0)
    k_solid = 66.0 - 0.04 * (T - 300.0)
    k_liquid = 30.0 + 0.015 * np.maximum(T - 505.08, 0.0)
    s = _smooth_phase_fraction(T, 505.08, half_width=15.0)
    return (1.0 - s) * k_solid + s * k_liquid

def _sn_cp(T):
    T = np.maximum(T, 100.0)
    cp_solid = 228.0 + 0.08 * (T - 300.0)
    cp_liquid = 250.0
    s = _smooth_phase_fraction(T, 505.08, half_width=15.0)
    return (1.0 - s) * cp_solid + s * cp_liquid

def _sn_rho(T):
    T = np.maximum(T, 100.0)
    rho_solid = 7280.0 - 0.5 * (T - 300.0)
    rho_liquid = 6980.0 - 0.74 * (T - 505.08)
    s = _smooth_phase_fraction(T, 505.08, half_width=15.0)
    return (1.0 - s) * rho_solid + s * rho_liquid

def _sn_vapor_pressure(T):
    """
    Saturated vapor pressure of Tin [Pa].
    NIST WebBook/Stull Antoine fit, valid 1765--2543 K.
    Outside this interval this is an extrapolation, including solid tin.
    https://webbook.nist.gov/cgi/cbook.cgi?ID=C7440315&Mask=4
    """
    T = np.maximum(T, 300.0)
    return 1e5 * 10.0**(6.59594 - 16866.811 / (T + 15.465))

def _sn_surface_tension(T):
    """Liquid Tin surface tension [N/m]."""
    T = np.maximum(T, 505.08)
    return np.maximum(0.544 - 7.0e-5 * (T - 505.08), 0.1)

def _sn_viscosity(T):
    """Liquid Tin dynamic viscosity [Pa*s] (Assael et al., JPCRD 39, 033105, 2010)."""
    T = np.maximum(T, 505.08)
    return 1.0e-3 * 10.0 ** (-0.408 + 343.4 / T)


Tin = LiquidMetal(
    name="Tin",
    density=_sn_rho,
    thermal_conductivity=_sn_k,
    specific_heat=_sn_cp,
    emissivity=0.20,
    thermal_expansion=22.0e-6,
    melting_point=505.08,
    description="Pure Tin (Sn, Z=50) - Low-vapor-pressure liquid metal",
    T_melt=505.08,
    T_boil=2875.0,
    latent_heat_fusion=6.0e4,   # ~7.1 kJ/mol
    latent_heat_vap=2.5e6,      # ~296 kJ/mol
    molar_mass=0.11871,         # 118.71 g/mol
    surface_tension=_sn_surface_tension,
    viscosity=_sn_viscosity,
    vapor_pressure=_sn_vapor_pressure,
    vapor_pressure_range=(1765.0, 2543.0),
    vapor_pressure_source="NIST WebBook, Stull (1947), doi:10.1021/ie50448a022",
    specific_heat_breakpoints=(505.08,)
)


# ---------------------------------------------------------------------------
# Capillary Porous System (CPS) Composite
# ---------------------------------------------------------------------------

class CPSComposite(Material):
    """
    Effective medium model for a porous refractory matrix infiltrated with a liquid metal.

    Parameters:
    -----------
    matrix : Solid base material (e.g. Tungsten, StainlessSteel316L, Molybdenum)
    liquid : LiquidMetal component (e.g. Lithium, Tin)
    porosity : Liquid volume fraction at reference_temperature (default 0.5)
    pore_radius_m : Effective pore radius for capillary action [m] (default 25 um)
    permeability_m2 : Darcy permeability [m^2]. If None, calculated via Blake-Kozeny.
    conductivity_model : Effective conductivity formula: 'maxwell', 'parallel', 'series', or 'bruggeman'
    reference_temperature : Temperature defining porosity and fixed component mass fractions [K]
    """

    def __init__(self,
                 matrix: Optional[Material] = None,
                 liquid: Optional[LiquidMetal] = None,
                 porosity: float = 0.5,
                 pore_radius_m: float = 25.0e-6,
                 permeability_m2: Optional[float] = None,
                 conductivity_model: Literal["maxwell", "parallel", "series", "bruggeman"] = "maxwell",
                 reference_temperature: float = 300.0):
        mat = matrix if matrix is not None else Tungsten
        liq = liquid if liquid is not None else Lithium
        eps = float(porosity)
        if not 0.0 < eps < 1.0:
            raise ValueError(f"CPS porosity must lie in (0, 1), got {eps}")
        if pore_radius_m <= 0:
            raise ValueError(f"Pore radius must be positive, got {pore_radius_m}")
        if permeability_m2 is None:
            # Blake-Kozeny formula for porous wire mesh / sintered sphere pack:
            permeability_m2 = float((eps**3 * pore_radius_m**2) / (37.5 * (1.0 - eps)**2))
        if not np.isfinite(permeability_m2) or permeability_m2 <= 0:
            raise ValueError("Permeability must be finite and positive")
        if conductivity_model not in ("maxwell", "parallel", "series", "bruggeman"):
            raise ValueError("Unknown conductivity model")
        if not np.isfinite(reference_temperature) or reference_temperature <= 0:
            raise ValueError("Reference temperature must be finite and positive")

        self.matrix = mat
        self.liquid = liq
        self.porosity = eps
        self.pore_radius_m = float(pore_radius_m)
        self.permeability_m2 = float(permeability_m2)
        self.conductivity_model = conductivity_model
        self.reference_temperature = float(reference_temperature)
        rho_ref = (1-eps)*mat.rho(reference_temperature) + eps*liq.rho(reference_temperature)
        self.liquid_mass_fraction = eps*liq.rho(reference_temperature)/rho_ref

        super().__init__(
            name=f"CPS_{mat.name}_{liq.name}",
            density=self._calc_rho,
            thermal_conductivity=self._calc_k,
            specific_heat=self._calc_cp,
            emissivity=liq.emissivity,
            thermal_expansion=self._calc_alpha_L,
            melting_point=liq.melting_point,
            description=(f"CPS composite: {100*(1-eps):.1f}% {mat.name} matrix + "
                         f"{100*eps:.1f}% {liq.name} (r_pore={pore_radius_m*1e6:.1f} um)"),
            specific_heat_breakpoints=tuple(sorted(set(
                (*mat.specific_heat_breakpoints, *liq.specific_heat_breakpoints))))
        )

    def _calc_rho(self, T: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        w = self.liquid_mass_fraction
        return 1.0 / ((1-w)/self.matrix.rho(T) + w/self.liquid.rho(T))

    def _calc_cp(self, T: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        w = self.liquid_mass_fraction
        return (1-w)*self.matrix.cp(T) + w*self.liquid.cp(T)

    def _calc_alpha_L(self, T: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        eps = self.porosity
        return (1.0 - eps) * self.matrix.alpha_L(T) + eps * self.liquid.alpha_L(T)

    def enthalpy_change(self, T, T_ref=300.0):
        w = self.liquid_mass_fraction
        return ((1-w)*self.matrix.enthalpy_change(T, T_ref)
                + w*self.liquid.enthalpy_change(T, T_ref))

    def _calc_k(self, T: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        eps = self.porosity
        km = self.matrix.k(T)
        kl = self.liquid.k(T)
        model = self.conductivity_model

        if model == "parallel":
            return (1.0 - eps) * km + eps * kl
        elif model == "series":
            return 1.0 / ((1.0 - eps) / km + eps / kl)
        elif model == "bruggeman":
            # Positive root of the symmetric spherical effective-medium equation.
            b = (2-3*eps)*km + (3*eps-1)*kl
            return (b + np.sqrt(b*b + 8*km*kl))/4
        else:  # 'maxwell' (matrix continuous with dispersed liquid pores)
            return km * (2.0 * km + kl - 2.0 * eps * (km - kl)) / (2.0 * km + kl + eps * (km - kl))


# Predefined standard CPS composites
CPS_W_Lithium = CPSComposite(matrix=Tungsten, liquid=Lithium, porosity=0.5, pore_radius_m=25.0e-6)
CPS_W_Tin = CPSComposite(matrix=Tungsten, liquid=Tin, porosity=0.5, pore_radius_m=25.0e-6)
CPS_SS_Lithium = CPSComposite(matrix=StainlessSteel316L, liquid=Lithium, porosity=0.5, pore_radius_m=25.0e-6)
