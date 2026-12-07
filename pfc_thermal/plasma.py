"""
Plasma heat flux and Langmuir probe model for tokamak divertor exposures.

Calculates:
- Sheath heat transmission and particle flux from Langmuir probe parameters (Te, Jsat)
- Parallel heat flux q_parallel
- Projection of parallel heat flux onto sample surface taking into account:
  * Tokamak magnetic field grazing angle (pitch angle alpha_B), constant or time-dependent
  * Sample toroidal tilt angle (alpha_tilt)
  * Shadowing / optical projection
- Time-dependent heat flux profiles (steady flattop, pulses, ELMs, experimental time series)
"""

from dataclasses import dataclass
from typing import Union, Optional
import numpy as np

# Physical constants
E_CHARGE = 1.602176634e-19  # Elementary charge [C]
M_DEUTERIUM = 2.014 * 1.660539066e-27  # Deuteron mass [kg]
M_ELECTRON = 9.1093837e-31  # Electron mass [kg]

# Area that a probe current density is normalized to.
# 'floor_normal': Jsat = Isat / physical (floor-plane) probe area.
# 'parallel':     Jsat = Isat / area projected perpendicular to B (field-aligned
#                 current density). DIII-D LANGMUIR tree JSAT uses this convention.
JSAT_CONVENTIONS = ("floor_normal", "parallel")
_JSAT_ALIASES = {"field_aligned": "parallel", "normal": "floor_normal"}
TIME_MODES = ("steady", "pulse", "trapezoid", "series")


def normalize_jsat_convention(convention: str) -> str:
    """Return the canonical Jsat convention name or raise ValueError."""
    key = str(convention).strip().lower()
    key = _JSAT_ALIASES.get(key, key)
    if key not in JSAT_CONVENTIONS:
        raise ValueError(f"jsat_convention must be one of {JSAT_CONVENTIONS}, got '{convention}'")
    return key


@dataclass
class LangmuirProbeData:
    """
    Langmuir probe measurements and sheath transmission parameters.

    Parameters:
    -----------
    Te_eV : Electron temperature [eV]
    Jsat : Ion saturation current density [A/m^2], normalized per jsat_convention
    jsat_convention : 'floor_normal' (Isat / physical probe area on the floor plane) or
                      'parallel' (field-aligned current density). DIII-D LANGMUIR tree
                      JSAT is 'parallel'.
    gamma : Sheath heat transmission factor [-] (typically ~7.0 for Ti ≈ Te with recombination)
    Ti_Te_ratio : Ion-to-electron temperature ratio (default 1.0)
    alpha_B_deg : Magnetic field grazing angle relative to horizontal divertor floor [degrees]
                  (typically 1.0° - 3.0° in DIII-D / ITER divertor)
    ion_mass_kg : Ion mass (default deuterium ~3.34e-27 kg)
    include_recombination : Whether to include 13.6 eV deuterium neutralization energy (default True)
    E_recombination_eV : Recombination potential energy [eV] (default 13.6 eV for D+ -> D)
    secondary_electron_emission : Secondary electron emission yield delta_e [-] (default 0.0)
    sheath_model : 'fixed' (uses gamma directly) or 'kinetic' (derives gamma from Stangeby sheath theory)
    """
    Te_eV: float = 15.0  # Illustrative divertor electron temperature [eV]
    Jsat: float = 2.0e4  # Illustrative floor-normal ion current density [A/m^2]
    gamma: float = 7.0
    Ti_Te_ratio: float = 1.0
    alpha_B_deg: float = 2.0
    ion_mass_kg: float = M_DEUTERIUM
    include_recombination: bool = True
    E_recombination_eV: float = 13.6  # [eV]
    secondary_electron_emission: float = 0.0  # delta_e
    sheath_model: str = "fixed"  # 'fixed' or 'kinetic'
    jsat_convention: str = "floor_normal"

    def __post_init__(self):
        self.jsat_convention = normalize_jsat_convention(self.jsat_convention)

    def compute_floating_potential(self, Te_eV: Optional[float] = None) -> float:
        """
        Normalized sheath potential drop e*Phi_sh / (k_B*Te) from Stangeby theory:
        e*Phi_sh/Te = -0.5 * ln [ 2*pi * (me/mi) * (1 + Ti/Te) * (1 - delta_e)^(-2) ]

        Returned as a positive drop (about 2.8 for deuterium with Ti = Te). The
        normalized value does not depend on Te; the argument is kept for API
        compatibility.
        """
        delta_e = np.clip(self.secondary_electron_emission, 0.0, 0.9)
        ratio = 2.0 * np.pi * (M_ELECTRON / self.ion_mass_kg) * (1.0 + self.Ti_Te_ratio) * ((1.0 - delta_e)**(-2))
        return float(-0.5 * np.log(max(ratio, 1e-12)))

    def compute_sheath_gamma(self, Te_eV: Optional[float] = None) -> float:
        """
        Full kinetic sheath heat transmission factor gamma from fundamental boundary physics:
        gamma = 2.5*(Ti/Te) + 2/(1 - delta_e) + (e*Phi_sh / Te) + (E_rec / Te)
        """
        te = max(self.Te_eV if Te_eV is None else Te_eV, 0.1)
        delta_e = np.clip(self.secondary_electron_emission, 0.0, 0.9)
        e_phi_sh = self.compute_floating_potential(te)
        e_rec = self.E_recombination_eV if self.include_recombination else 0.0

        # Kinetic components:
        # 1. Ion kinetic & thermal convection: 2.5 * (Ti/Te) + e*Phi_sh
        # 2. Electron thermal flux: 2.0 / (1 - delta_e)
        # 3. Surface recombination potential energy: E_rec / Te
        gamma_calc = 2.5 * self.Ti_Te_ratio + (2.0 / (1.0 - delta_e)) + e_phi_sh + (e_rec / te)
        return float(gamma_calc)

    def effective_gamma(self, Te_eV: Optional[float] = None) -> float:
        """Return active gamma based on sheath_model ('fixed' or 'kinetic')."""
        if self.sheath_model == "kinetic":
            return self.compute_sheath_gamma(Te_eV)
        return self.gamma

    def sound_speed(self, Te_eV: Optional[float] = None) -> float:
        """Bohm ion sound speed cs = sqrt(e * (Te + Ti) / mi) [m/s]."""
        te = self.Te_eV if Te_eV is None else Te_eV
        ti = te * self.Ti_Te_ratio
        return float(np.sqrt(E_CHARGE * (te + ti) / self.ion_mass_kg))

    def _projection(self, alpha_B_deg: Optional[float] = None) -> float:
        """Factor converting this Jsat to a field-aligned density: 1 or sin(alpha_B)."""
        if self.jsat_convention == "parallel":
            return 1.0
        alpha_deg = self.alpha_B_deg if alpha_B_deg is None else alpha_B_deg
        return float(np.sin(np.radians(max(alpha_deg, 0.05))))

    def electron_density(self, Jsat: Optional[float] = None, Te_eV: Optional[float] = None,
                         current_is_parallel: Optional[bool] = None) -> float:
        """Sheath-edge density from the optical Bohm-flux model [m^-3].

        The configured jsat_convention decides whether Jsat is divided by
        sin(alpha_B). current_is_parallel overrides it for a single call.
        This does not apply a presheath-to-upstream density correction.
        """
        j = self.Jsat if Jsat is None else Jsat
        cs = self.sound_speed(Te_eV)
        if current_is_parallel is None:
            projection = self._projection()
        else:
            projection = 1. if current_is_parallel else np.sin(np.radians(max(self.alpha_B_deg, .05)))
        return float(j / (E_CHARGE * cs * projection))

    def surface_sheath_heat_flux(self, Te_eV: Optional[float] = None, Jsat: Optional[float] = None) -> float:
        """
        Sheath heat flux gamma * Te[eV] * Jsat [W/m^2], per unit of the area Jsat is
        normalized to: the floor plane for 'floor_normal', the plane normal to B for 'parallel'.
        """
        te = self.Te_eV if Te_eV is None else Te_eV
        j = self.Jsat if Jsat is None else Jsat
        active_gamma = self.effective_gamma(te)
        return float(active_gamma * te * j)

    def parallel_heat_flux(self, Te_eV: Optional[float] = None, Jsat: Optional[float] = None,
                           alpha_B_deg: Optional[float] = None) -> float:
        """
        Parallel heat flux along the magnetic field line [W/m^2]:
        q_parallel = gamma*Te*Jsat for a field-aligned Jsat, or
        q_parallel = gamma*Te*Jsat / sin(alpha_B) for a floor-normal Jsat.
        """
        q_sheath = self.surface_sheath_heat_flux(Te_eV, Jsat)
        return float(q_sheath / self._projection(alpha_B_deg))


@dataclass
class PlasmaHeatSource:
    """
    Heat flux driver that computes parallel heat flux q_parallel(t) and its
    projection onto the sample surface with toroidal angle.

    Can be initialized either from:
    1. Langmuir probe parameters (Te, Jsat, gamma, alpha_B)
    2. Directly specified parallel heat flux q_parallel [W/m^2]
    3. Time-dependent signals / time-series data

    The applied flux is never limited: q_perp = q_parallel * max(0, sin(alpha_B + tilt)) * f(x, y).
    """
    # Direct parallel heat flux [W/m^2] (if given, overrides Langmuir probe calculation)
    q_parallel: Optional[float] = None

    # Langmuir probe parameters (used if q_parallel is None)
    probe_data: Optional[LangmuirProbeData] = None

    # Magnetic field grazing angle relative to flat floor [degrees].
    # None uses probe_data.alpha_B_deg, or 2.0 without probe data.
    alpha_B_deg: Optional[float] = None

    # Time-dependence:
    # 'steady': constant flux
    # 'pulse': flat top between t_start and t_end
    # 'trapezoid': linear ramp up, flattop, linear ramp down
    # 'series': custom interpolated time series (time_array, q_parallel_array)
    time_mode: str = "steady"
    t_start: float = 0.0
    t_end: float = 5.0
    t_ramp_up: float = 0.1
    t_ramp_down: float = 0.1

    # Optional experimental time-series
    time_array: Optional[np.ndarray] = None
    q_parallel_array: Optional[np.ndarray] = None
    # Optional grazing-angle history [degrees] on time_array; overrides alpha_B_deg in time
    alpha_B_array: Optional[np.ndarray] = None

    def __post_init__(self):
        if self.time_mode == "series" and (self.time_array is None or self.q_parallel_array is None):
            raise ValueError("time_mode='series' requires time_array and q_parallel_array")
        if self.time_mode == "series" or self.alpha_B_array is not None:
            self.time_array = np.asarray(self.time_array, float)
            if (self.time_array.ndim != 1 or self.time_array.size == 0
                    or np.any(~np.isfinite(self.time_array)) or np.any(np.diff(self.time_array) <= 0)):
                raise ValueError("time_array must be finite, nonempty and strictly increasing")
        if self.alpha_B_array is not None:
            self.alpha_B_array = np.asarray(self.alpha_B_array, float)
            if (self.alpha_B_array.shape != self.time_array.shape
                    or np.any(~np.isfinite(self.alpha_B_array))):
                raise ValueError("alpha_B_array must be finite and match time_array")
        if self.probe_data is not None:
            probe_alpha = self.probe_data.alpha_B_deg
            if self.alpha_B_deg is not None and not np.isclose(self.alpha_B_deg, probe_alpha):
                raise ValueError(f"alpha_B_deg={self.alpha_B_deg} conflicts with "
                                 f"probe_data.alpha_B_deg={probe_alpha}")
            self.alpha_B_deg = probe_alpha
        elif self.alpha_B_deg is None:
            # Static evaluations (t=None) of a measured angle series use its first value.
            self.alpha_B_deg = float(self.alpha_B_array[0]) if self.alpha_B_array is not None else 2.0
        if self.q_parallel is None and self.probe_data is None:
            # Default probe data if neither provided
            self.probe_data = LangmuirProbeData(alpha_B_deg=self.alpha_B_deg)

        if self.time_mode not in TIME_MODES:
            raise ValueError(f"time_mode must be one of {TIME_MODES}, got '{self.time_mode}'")
        if self.time_mode == "series":
            self.q_parallel_array = np.asarray(self.q_parallel_array, float)
            if self.time_array.shape != self.q_parallel_array.shape:
                raise ValueError("Series times must match q_parallel_array")
            if np.any(~np.isfinite(self.q_parallel_array)) or np.any(self.q_parallel_array < 0):
                raise ValueError("Parallel heat flux series must be finite and nonnegative")

    @property
    def alpha_is_time_dependent(self) -> bool:
        return self.alpha_B_array is not None

    def get_alpha_B(self, t: Optional[float] = None) -> float:
        """Grazing angle [degrees] at time t (edge values held outside the series)."""
        if self.alpha_B_array is None or t is None:
            return float(self.alpha_B_deg)
        return float(np.interp(t, self.time_array, self.alpha_B_array))

    def get_q_parallel(self, t: float) -> float:
        """Evaluate parallel heat flux q_parallel [W/m^2] at simulation time t [s]."""
        # Determine base magnitude
        if self.time_mode == "series":
            base_q = float(np.interp(t, self.time_array, self.q_parallel_array, left=0.0, right=0.0))
            return max(0.0, base_q)

        if self.q_parallel is not None:
            q_mag = self.q_parallel
        else:
            q_mag = self.probe_data.parallel_heat_flux(alpha_B_deg=self.get_alpha_B(t))

        # Apply time modulation
        if self.time_mode == "steady":
            return q_mag

        elif self.time_mode == "pulse":
            if self.t_start <= t <= self.t_end:
                return q_mag
            return 0.0

        # trapezoid
        if t < self.t_start or t > self.t_end:
            return 0.0
        dt_up = t - self.t_start
        dt_down = self.t_end - t
        factor = 1.0
        if dt_up < self.t_ramp_up and self.t_ramp_up > 0:
            factor = min(factor, dt_up / self.t_ramp_up)
        if dt_down < self.t_ramp_down and self.t_ramp_down > 0:
            factor = min(factor, dt_down / self.t_ramp_down)
        return q_mag * max(0.0, factor)

    def compute_sin_theta_inc(self, toroidal_tilt_deg: Union[float, np.ndarray],
                              bevel_type: str = "uniform",
                              Y_coord: Optional[np.ndarray] = None,
                              t: Optional[float] = None,
                              front_fraction: Optional[np.ndarray] = None) -> Union[float, np.ndarray]:
        """
        Calculate sin(theta_incidence) between magnetic field line and sample surface.

        Parameters:
        -----------
        toroidal_tilt_deg : Surface mechanical tilt angle along toroidal direction [degrees].
                            Positive tilts into incoming toroidal field line, increasing heat flux.
        bevel_type : 'uniform', 'rooftop', or 'flat'
        Y_coord : Toroidal coordinates [m] (needed if bevel_type='rooftop')
        t : Time [s] for a time-dependent grazing angle (None uses alpha_B_deg)
        front_fraction : For 'rooftop', the area fraction of each cell on the y<0
                         (positive-tilt) side. Overrides Y_coord so cells straddling
                         the ridge receive the area-weighted load.

        Returns:
        --------
        sin_theta : Effective sin(incidence angle), bounded >= 0 (shadowed if <= 0).
        """
        alpha_B_rad = np.radians(self.get_alpha_B(t))

        def incidence(tilt):
            # sin(theta_inc) = sin(alpha_B + tilt); negative values are optically shadowed.
            return np.maximum(np.sin(alpha_B_rad + np.radians(tilt)), 0.0)

        if bevel_type == "rooftop" and front_fraction is not None:
            f = np.asarray(front_fraction, float)
            sin_theta = f*incidence(toroidal_tilt_deg) + (1. - f)*incidence(-toroidal_tilt_deg)
        elif bevel_type == "rooftop" and Y_coord is not None:
            # Tilt is positive for Y < 0, negative for Y >= 0
            sin_theta = incidence(np.where(np.asarray(Y_coord) < 0, toroidal_tilt_deg, -toroidal_tilt_deg))
        elif bevel_type == "flat":
            sin_theta = incidence(0.0)
        else:
            sin_theta = incidence(toroidal_tilt_deg)

        if np.ndim(sin_theta) == 0:
            return float(sin_theta)
        return sin_theta

    def calculate_surface_heat_flux(self, t: float,
                                    toroidal_tilt_deg: Union[float, np.ndarray],
                                    bevel_type: str = "uniform",
                                    Y_coord: Optional[np.ndarray] = None,
                                    radial_profile_factor: Union[float, np.ndarray] = 1.0) -> Union[float, np.ndarray]:
        """
        Compute perpendicular heat flux incident on sample surface [W/m^2]:
        q_perp(x, y, t) = q_parallel(t) * sin(theta_inc(y, t)) * profile_factor(x)
        """
        q_par = self.get_q_parallel(t)
        sin_theta = self.compute_sin_theta_inc(toroidal_tilt_deg, bevel_type, Y_coord, t=t)
        return q_par * sin_theta * radial_profile_factor
