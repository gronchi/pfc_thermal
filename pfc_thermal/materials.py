"""
Material thermal properties database for fusion plasma-facing components (PFCs).

Includes temperature-dependent thermal conductivity k(T), specific heat cp(T),
density rho(T), emissivity eps(T), and melting/sublimation temperature Tm.
"""

from dataclasses import dataclass
from typing import Callable, Union
import numpy as np

_QUAD_X, _QUAD_W = np.polynomial.legendre.leggauss(24)


@dataclass
class Material:
    """
    Representation of a material with temperature-dependent thermophysical properties.

    Temperatures are in Kelvin (K).
    Thermal conductivity k in W/(m*K).
    Specific heat cp in J/(kg*K).
    Density rho in kg/m^3.
    Emissivity eps dimensionless [0, 1].
    Melting point Tm in Kelvin.
    """
    name: str
    density: Union[float, Callable[[Union[float, np.ndarray]], Union[float, np.ndarray]]]
    thermal_conductivity: Union[float, Callable[[Union[float, np.ndarray]], Union[float, np.ndarray]]]
    specific_heat: Union[float, Callable[[Union[float, np.ndarray]], Union[float, np.ndarray]]]
    emissivity: Union[float, Callable[[Union[float, np.ndarray]], Union[float, np.ndarray]]] = 0.3
    thermal_expansion: Union[float, Callable[[Union[float, np.ndarray]], Union[float, np.ndarray]]] = 4.5e-6  # [1/K]
    melting_point: float = 3000.0  # Kelvin
    description: str = ""
    specific_heat_breakpoints: tuple = ()

    @staticmethod
    def _evaluate(prop, T):
        """Allow both scalar-returning and array-returning property callables."""
        value = prop(T) if callable(prop) else prop
        result = np.broadcast_to(np.asarray(value, dtype=float), np.shape(T))
        return float(result) if result.ndim == 0 else result

    def k(self, T: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Thermal conductivity [W/(m*K)] at temperature T [K]."""
        return self._evaluate(self.thermal_conductivity, T)

    def cp(self, T: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Specific heat capacity [J/(kg*K)] at temperature T [K]."""
        return self._evaluate(self.specific_heat, T)

    def enthalpy_change(self, T, T_ref=300.0):
        """Sensible specific enthalpy integral cp(T) dT [J/kg], without latent heat.

        Built-in W/graphite fits use exact primitives; other callable fits use
        piecewise Gauss quadrature split at documented correlation boundaries.
        Custom discontinuous cp functions should supply specific_heat_breakpoints.
        """
        T, ref = np.asarray(T, float), np.asarray(T_ref, float)
        if not callable(self.specific_heat):
            return self.specific_heat * (T - ref)
        # Exact primitives for the built-in sensible-heat fits. Dispatch by the
        # actual cp function, so dataclasses.replace/custom fits retain general
        # quadrature. Subclasses with apparent/latent cp must integrate that cp.
        if type(self).cp is Material.cp and "cp" not in self.__dict__:
            if self.specific_heat is _w_cp:
                return _w_enthalpy(T)-_w_enthalpy(ref)
            if self.specific_heat is _graphite_cp:
                return _graphite_enthalpy(T)-_graphite_enthalpy(ref)
        T, ref = np.broadcast_arrays(T, ref)
        lo, hi = np.minimum(T, ref), np.maximum(T, ref)
        result = np.zeros_like(T)
        edges = [-np.inf, *sorted(self.specific_heat_breakpoints), np.inf]
        shape = (-1,) + (1,) * T.ndim
        for a, b in zip(edges[:-1], edges[1:]):
            left, right = np.maximum(lo, a), np.minimum(hi, b)
            half = np.maximum(right - left, 0.0) / 2
            if not np.any(half):
                continue
            mid = left + half
            nodes = mid + _QUAD_X.reshape(shape) * half
            result += half * np.sum(_QUAD_W.reshape(shape) * self.cp(nodes), axis=0)
        return np.sign(T - ref) * result

    def rho(self, T: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Density [kg/m^3] at temperature T [K]."""
        return self._evaluate(self.density, T)

    def eps(self, T: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Total hemispherical emissivity [-] at temperature T [K]."""
        return np.clip(self._evaluate(self.emissivity, T), 0.0, 1.0)

    def alpha_L(self, T: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Linear thermal expansion coefficient [1/K] at temperature T [K]."""
        return self._evaluate(self.thermal_expansion, T)

    def thermal_diffusivity(self, T: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Thermal diffusivity alpha = k / (rho * cp) [m^2/s]."""
        return self.k(T) / (self.rho(T) * self.cp(T))


# ---------------------------------------------------------------------------
# Standard Tokamak Divertor & DiMES Materials
# ---------------------------------------------------------------------------

def _w_k(T):
    # Tolias (2017), https://arxiv.org/pdf/1703.06302, solid W, 300--3695 K.
    # Hold endpoint values outside the solid correlation range; no liquid model.
    T = np.clip(T, 300.0, 3695.0)
    return 149.441 - .045466*T + 13.193e-6*T**2 - 1.484e-9*T**3 + 3.866e6/T**2

def _w_cp(T):
    T = np.clip(T, 300.0, 3695.0)
    # White--Minges / Wilthan fits recommended by Tolias, J/(mol K) -> J/(kg K).
    molar = np.where(T <= 3080.0,
                     21.868372 + 8.068661e-3*T - 3.756196e-6*T**2
                     + 1.075862e-9*T**3 + 1.406637e4/T**2,
                     2.022 + .01315*T)
    return molar / .18384


def _w_enthalpy(T):
    """Exact primitive of the piecewise, endpoint-held tungsten cp [J/kg]."""
    t = np.clip(T, 300., 3695.)
    def low(u):
        return (21.868372*u + 8.068661e-3*u**2/2 - 3.756196e-6*u**3/3
                +1.075862e-9*u**4/4 - 1.406637e4/u)/.18384
    def high(u):
        return (2.022*u+.01315*u**2/2)/.18384
    value = np.where(t <= 3080., low(t)-low(300.),
                      low(3080.)-low(300.)+high(t)-high(3080.))
    outside = np.where(np.asarray(T) < 300., _w_cp(300.)*(np.asarray(T)-300.),
                        np.where(np.asarray(T) > 3695., _w_cp(3695.)*(np.asarray(T)-3695.), 0.))
    return value+outside

def _w_eps(T):
    # Engineering fit for a roughened, plasma-exposed surface (0.20 at 300 K, 0.45 cap).
    # Clean polished W is lower: about 0.1 at 1000 K and about 0.25 at 2000 K.
    # Emissivity depends on surface condition; override with
    # PFCSimulation(sample_emissivity=...) or a custom Material when it matters,
    # for example for cool-down curves used in calibration.
    return np.clip(0.20 + 0.00008 * (T - 300.0), 0.15, 0.45)

Tungsten = Material(
    name="Tungsten",
    density=19300.0,
    thermal_conductivity=_w_k,
    specific_heat=_w_cp,
    emissivity=_w_eps,
    melting_point=3695.0,
    description="Pure solid tungsten (Tolias 2017; properties bounded to 300--3695 K)",
    specific_heat_breakpoints=(300., 3080., 3695.)
)


def _graphite_k(T):
    T = np.maximum(T, 100.0)
    # ATJ / fine-grain graphite: high at room temp, falls at elevated temps
    k = 120.0 * (300.0 / T)**0.65
    return np.maximum(k, 25.0)

def _graphite_cp(T):
    # Butland & Maddison (1973), NIST Chemistry WebBook, 250--3000 K.
    # Endpoint hold outside the fit range; cal/(g K) -> J/(kg K).
    T = np.clip(T, 250.0, 3000.0)
    return 4184.0 * (.538657 + 9.11129e-6*T - 90.2725/T
                    - 43449.3/T**2 + 1.59309e7/T**3 - 1.43688e9/T**4)


def _graphite_enthalpy(T):
    """Exact primitive of the endpoint-held graphite cp [J/kg]."""
    t = np.clip(T, 250., 3000.)
    def primitive(u):
        return 4184.*(.538657*u+9.11129e-6*u**2/2-90.2725*np.log(u)
                      +43449.3/u-1.59309e7/(2*u**2)+1.43688e9/(3*u**3))
    outside = np.where(np.asarray(T) < 250., _graphite_cp(250.)*(np.asarray(T)-250.),
                        np.where(np.asarray(T) > 3000., _graphite_cp(3000.)*(np.asarray(T)-3000.), 0.))
    return primitive(t)-primitive(300.)+outside

Graphite = Material(
    name="Graphite",
    density=1800.0,
    thermal_conductivity=_graphite_k,
    specific_heat=_graphite_cp,
    emissivity=0.85,
    thermal_expansion=3.0e-6,  # Fine-grain ATJ graphite [1/K]
    melting_point=3800.0,  # Sublimation ~3915 K
    description="Fine-grain graphite; cp bounded to its validated 250--3000 K range",
    specific_heat_breakpoints=(250., 3000.)
)


def _moly_k(T):
    T = np.maximum(T, 100.0)
    k = 138.0 - 0.032 * (T - 300.0)
    return np.maximum(k, 70.0)

def _moly_cp(T):
    T = np.maximum(T, 100.0)
    cp = 250.0 + 0.045 * (T - 300.0)
    return np.maximum(cp, 240.0)

Molybdenum = Material(
    name="Molybdenum",
    density=10220.0,
    thermal_conductivity=_moly_k,
    specific_heat=_moly_cp,
    emissivity=lambda T: np.clip(0.18 + 0.00007 * (T - 300.0), 0.15, 0.40),
    thermal_expansion=5.1e-6,
    melting_point=2896.0,
    description="Pure Molybdenum (Mo) - High-Z refractory metal"
)


Beryllium = Material(
    name="Beryllium",
    density=1850.0,
    thermal_conductivity=lambda T: np.maximum(210.0 - 0.08 * (np.maximum(T, 100.0) - 300.0), 70.0),
    specific_heat=lambda T: np.minimum(1825.0 + 1.1 * (np.maximum(T, 100.0) - 300.0), 2800.0),
    emissivity=0.35,
    thermal_expansion=12.0e-6,
    melting_point=1560.0,
    description="Beryllium (Be) - Low-Z first wall material (JET / ITER first wall)"
)


Copper_CuCrZr = Material(
    name="CuCrZr",
    density=8900.0,
    thermal_conductivity=lambda T: np.maximum(350.0 - 0.05 * (np.maximum(T, 100.0) - 300.0), 250.0),
    specific_heat=lambda T: 390.0 + 0.1 * (np.maximum(T, 100.0) - 300.0),
    emissivity=0.25,
    thermal_expansion=16.5e-6,
    melting_point=1356.0,
    description="Copper-Chromium-Zirconium alloy (heat sink substrate)"
)


StainlessSteel316L = Material(
    name="StainlessSteel316L",
    density=8000.0,
    thermal_conductivity=lambda T: 15.0 + 0.015 * (np.maximum(T, 100.0) - 300.0),
    specific_heat=lambda T: 500.0 + 0.15 * (np.maximum(T, 100.0) - 300.0),
    emissivity=0.30,
    thermal_expansion=16.0e-6,
    melting_point=1673.0,
    description="Austenitic Stainless Steel 316L"
)


MATERIAL_REGISTRY = {
    "tungsten": Tungsten,
    "w": Tungsten,
    "graphite": Graphite,
    "c": Graphite,
    "carbon": Graphite,
    "molybdenum": Molybdenum,
    "mo": Molybdenum,
    "beryllium": Beryllium,
    "be": Beryllium,
    "cucrzr": Copper_CuCrZr,
    "copper": Copper_CuCrZr,
    "cu": Copper_CuCrZr,
    "stainless_steel": StainlessSteel316L,
    "ss316l": StainlessSteel316L,
    "316l": StainlessSteel316L,
}


def _register_liquid_materials():
    """Lazily load and register liquid metals and CPS composites into MATERIAL_REGISTRY."""
    try:
        from .materials_liquid import Lithium, Tin, CPS_W_Lithium, CPS_W_Tin, CPS_SS_Lithium
        MATERIAL_REGISTRY.update({
            "lithium": Lithium,
            "li": Lithium,
            "tin": Tin,
            "sn": Tin,
            "cps_w_lithium": CPS_W_Lithium,
            "cps_w_li": CPS_W_Lithium,
            "cps_w_tin": CPS_W_Tin,
            "cps_w_sn": CPS_W_Tin,
            "cps_ss_lithium": CPS_SS_Lithium,
            "cps_ss_li": CPS_SS_Lithium,
        })
    except ImportError:
        pass


_register_liquid_materials()


def get_material(name_or_material: Union[str, Material]) -> Material:
    """Retrieve material by name or return the Material object directly."""
    if isinstance(name_or_material, Material):
        return name_or_material
    key = name_or_material.strip().lower().replace(" ", "_").replace("-", "_")
    if key in MATERIAL_REGISTRY:
        return MATERIAL_REGISTRY[key]
    raise ValueError(f"Unknown material '{name_or_material}'. Available: {list(MATERIAL_REGISTRY.keys())}")
