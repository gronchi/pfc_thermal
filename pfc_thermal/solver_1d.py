"""One-dimensional depth solver using conservative material enthalpy."""
from dataclasses import dataclass
from typing import Optional, Callable
import warnings
import numpy as np
from .materials import Material
from .plasma import PlasmaHeatSource
from .boundary import BoundaryConditions
from .thermal_system import ThermalSystem


@dataclass
class Result1D:
    """Results from 1D depth simulation."""
    time: np.ndarray  # [s]
    z: np.ndarray  # [m]
    T_surface: np.ndarray  # [K]
    T_bottom: np.ndarray  # [K]
    T_profile_final: np.ndarray  # [K] (nz,)
    T_history: np.ndarray  # [K] (n_times, nz)
    q_plasma_history: np.ndarray  # [W/m^2]
    peak_temperature: float
    material: Material
    boundary: BoundaryConditions
    energy_in: Optional[np.ndarray] = None  # J/m²
    energy_lost: Optional[np.ndarray] = None  # J/m²
    energy_internal_change: Optional[np.ndarray] = None  # J/m²
    m_dot_evap_history: Optional[np.ndarray] = None  # [kg/(m^2*s)]
    mass_loss_cumulative_history: Optional[np.ndarray] = None  # [kg/m^2]
    energy_evaporated_top: Optional[np.ndarray] = None  # J/m²
    energy_vapor_shielded: Optional[np.ndarray] = None  # J/m²
    vapor_shielding_history: Optional[np.ndarray] = None  # [-]
    divertlet_pressure_history: Optional[np.ndarray] = None  # [Pa]
    dryout_occurred: bool = False
    dryout_time: Optional[float] = None

    @property
    def max_energy_residual(self) -> float:
        if self.energy_in is None or self.energy_lost is None or self.energy_internal_change is None:
            return 0.0
        return float(np.max(np.abs(self.energy_in - self.energy_lost - self.energy_internal_change)))


class Solver1D:
    """A unit-area local column, with insulated sides and resolved face temperatures."""

    def __init__(self, thickness_mm: float, material: Material, plasma_source: PlasmaHeatSource,
                 toroidal_tilt_deg: float = 0., nz: int = 50,
                 boundary: Optional[BoundaryConditions] = None,
                 surface_flux: Optional[Callable[[float], float]] = None):
        if not np.isfinite(thickness_mm) or thickness_mm <= 0:
            raise ValueError("thickness_mm must be finite and positive")
        if not isinstance(nz, (int, np.integer)) or nz < 1:
            raise ValueError("nz must be a positive integer")
        self.thickness_mm = float(thickness_mm)
        self.thickness = self.thickness_mm * 1e-3  # SI meters for physics
        self.mat, self.plasma = material, plasma_source
        self.tilt_deg, self.nz = toroidal_tilt_deg, nz
        self.bc = boundary if boundary is not None else BoundaryConditions()
        if self.bc.h_contact_side or (self.bc.gap_model and self.bc.gap_model.enabled):
            warnings.warn("The 1D local column has insulated sides; side contact and gap "
                          "closure require the 3D solver.", UserWarning, stacklevel=2)
        self.surface_flux = surface_flux
        self.dz = self.thickness / nz
        self.z = (np.arange(nz)+.5)*self.dz
        edges = (np.arange(nz-1), np.arange(1, nz), np.ones(nz-1),
                 np.full(nz-1, self.dz/2), np.full(nz-1, self.dz/2))
        faces = (np.array([0, nz-1]), np.ones(2), np.full(2, self.dz/2), np.array([0, 1]))
        self.system = ThermalSystem(material, self.bc, np.full(nz, self.dz), edges, faces)

    def _incident(self, t):
        q = (self.surface_flux(t) if self.surface_flux is not None
             else self.plasma.calculate_surface_heat_flux(t, self.tilt_deg))
        if not np.isfinite(q) or q < 0:
            raise ValueError("Surface heat flux must be finite and nonnegative")
        return np.array([q, 0.])

    def solve(self, t_total=None, dt=.005, T_initial=300., method="implicit", *, duration=None):
        if t_total is not None and duration is not None and not np.isclose(t_total, duration):
            raise ValueError("Pass either duration or t_total, not conflicting values")
        t_total = 5.0 if (t_total is None and duration is None) else float(duration if duration is not None else t_total)
        if method not in ("implicit", "explicit"):
            raise ValueError("method must be 'implicit' or 'explicit'")
        if any(not np.isfinite(v) or v <= 0 for v in (t_total, dt, T_initial)):
            raise ValueError("t_total, dt and T_initial must be finite and positive")
        steps = max(1, int(np.ceil(t_total/dt)))
        time = np.linspace(0., t_total, steps+1)
        step_dt = t_total/steps
        history = np.empty((steps+1, self.nz))
        top, bottom, flux = (np.empty(steps+1) for _ in range(3))
        energy_in, energy_lost, energy_internal = (np.zeros(steps+1) for _ in range(3))
        T = np.full(self.nz, T_initial, float)
        peak = T_initial
        self.system.initialize(T_initial)

        # Liquid metal & divertlet diagnostics
        from .evaporation import NoEvaporation
        from .vapor_shielding import NoVaporShielding
        evap_model = getattr(self.bc, "evaporation_model", None)
        shield_model = getattr(self.bc, "vapor_shielding_model", None)
        has_evap = evap_model is not None and not isinstance(evap_model, NoEvaporation)
        has_shield = shield_model is not None and not isinstance(shield_model, NoVaporShielding)
        has_cavity = getattr(self.bc, "divertlet_cavity", None) is not None
        has_hydraulics = getattr(self.bc, "cps_hydraulics", None) is not None

        m_dot_hist = np.zeros(steps+1)
        mass_loss_hist = np.zeros(steps+1)
        Eevap = np.zeros(steps+1)
        Eshield = np.zeros(steps+1)
        eta_vs_hist = np.zeros(steps+1)
        P_cavity_hist = np.zeros(steps+1)
        dryout_flag = False
        dryout_time = None

        for step, t in enumerate(time):
            if step:
                if method == "implicit":
                    incident = self._incident((time[step-1]+t)/2)
                    self.system.set_time(t)
                    T, face, loss = self.system.implicit_step(T, step_dt, incident)
                    ein, eloss = step_dt*incident[0], step_dt*loss.sum()
                else:
                    T, ein, etop, ebot = self.system.explicit_step(
                        T, time[step-1], step_dt, self._incident)
                    peak = max(peak, self.system.last_step_peak_surface)
                    eloss = etop+ebot

                Eevap[step] = Eevap[step-1] + self.system.last_evap_energy
                Eshield[step] = Eshield[step-1] + self.system.last_shield_energy
                mass_loss_hist[step] = mass_loss_hist[step-1] + self.system.last_evap_mass
                if has_cavity:
                    P_cavity_hist[step] = self.bc.divertlet_cavity.P_vapor
                if has_hydraulics:
                    dryout_flag = self.bc.cps_hydraulics.dryout_occurred
                    dryout_time = self.bc.cps_hydraulics.dryout_time

                energy_in[step] = energy_in[step-1]+ein
                energy_lost[step] = energy_lost[step-1]+eloss
                energy_internal[step] = self.system.energy_change(T)

            incident = self._incident(t)
            self.system.set_time(t)
            face = self.system.state(T, incident)[3] if step else np.full(2, T_initial)
            history[step] = T
            top[step], bottom[step] = face
            peak = max(peak, top[step])
            flux[step] = incident[0]

            if has_evap or has_shield:
                q_r, q_e, q_s, m_d = self.system.decompose_face_loss(face, incident)
                m_dot_hist[step] = float(m_d[0])
                if incident[0] > 0:
                    eta_vs_hist[step] = float(q_s[0] / incident[0])

        return Result1D(time, self.z, top, bottom, T.copy(), history, flux,
                        float(peak), self.mat, self.bc,
                        energy_in, energy_lost, energy_internal,
                        m_dot_evap_history=m_dot_hist if has_evap else None,
                        mass_loss_cumulative_history=mass_loss_hist if has_evap else None,
                        energy_evaporated_top=Eevap if has_evap else None,
                        energy_vapor_shielded=Eshield if has_shield else None,
                        vapor_shielding_history=eta_vs_hist if has_shield else None,
                        divertlet_pressure_history=P_cavity_hist if has_cavity else None,
                        dryout_occurred=dryout_flag,
                        dryout_time=dryout_time)

