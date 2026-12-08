"""3D finite volumes with circular cut cells and conservative enthalpy stepping.

Tilt is an incidence-angle approximation on an extruded solid, not a bevel mesh.
Cell masses are fixed; liquid-metal materials include regularized fusion enthalpy.
"""
from dataclasses import dataclass
from typing import List, Optional
import numpy as np
from .geometry import SampleGeometry
from .materials import Material
from .plasma import PlasmaHeatSource
from .profiles import HeatFluxProfile
from .boundary import BoundaryConditions
from .thermal_system import ThermalSystem, VACUUM_FACE


@dataclass
class SimulationResult:
    """Stores full time evolution results, spatial distributions, and energy balance."""
    time: np.ndarray  # [s] (N_times,)
    T_max_surface: np.ndarray  # [K] Peak surface temperature vs time
    T_mean_surface: np.ndarray  # [K] Mean surface temperature vs time
    T_bottom_center: np.ndarray  # [K] Bottom center temperature vs time
    q_plasma_history: np.ndarray  # [W/m^2] Peak incident heat flux vs time

    # Snapshots at selected time intervals
    snapshot_times: List[float]
    snapshots_3d: List[np.ndarray]  # 3D temperature arrays (nx, ny, nz)
    snapshots_surface: List[np.ndarray]  # 2D surface temperature maps (nx, ny)

    # Geometry & material references
    geometry: SampleGeometry
    material: Material
    boundary: BoundaryConditions

    # Energy balance history [Joules]
    energy_in: np.ndarray
    energy_radiated_top: np.ndarray
    energy_lost_graphite: np.ndarray
    energy_internal_change: np.ndarray
    energy_balance_error_percent: np.ndarray

    # Final temperature state
    T_final: np.ndarray

    # Optional vacuum-rear radiation history [Joules] (nonzero when rear_bc == "vacuum")
    energy_radiated_vacuum: Optional[np.ndarray] = None

    # Peak temperatures and melting indicator
    peak_temperature: float = 0.0
    melted: bool = False
    melt_fraction: float = 0.0

    # Dynamic thermal expansion gap closure diagnostics
    gap_radial_history: Optional[np.ndarray] = None
    h_side_effective_history: Optional[np.ndarray] = None
    gap_closed: bool = False
    gap_closure_time: Optional[float] = None
    method: str = "implicit"

    # Liquid metal, evaporation, and shielding diagnostics
    m_dot_evap_history: Optional[np.ndarray] = None
    mass_loss_cumulative_history: Optional[np.ndarray] = None
    energy_evaporated_top: Optional[np.ndarray] = None
    energy_vapor_shielded: Optional[np.ndarray] = None
    vapor_shielding_history: Optional[np.ndarray] = None
    divertlet_pressure_history: Optional[np.ndarray] = None
    dryout_occurred: bool = False
    dryout_time: Optional[float] = None

    @property
    def volume_fraction_above_melting_point(self):
        """Threshold diagnostic only, not thermodynamic liquid fraction."""
        return self.melt_fraction

    @property
    def max_energy_residual(self) -> float:
        """Maximum absolute energy balance residual [J] over the simulation."""
        total_losses = self.energy_radiated_top + self.energy_lost_graphite
        if self.energy_radiated_vacuum is not None:
            total_losses = total_losses + self.energy_radiated_vacuum
        if self.energy_evaporated_top is not None:
            total_losses = total_losses + self.energy_evaporated_top
        if self.energy_vapor_shielded is not None:
            total_losses = total_losses + self.energy_vapor_shielded
        return float(np.max(np.abs(self.energy_in - total_losses - self.energy_internal_change)))


class Solver3D:
    """Conservative 3D finite volumes; nonlinear implicit or subcycled explicit."""

    def __init__(self, geometry: SampleGeometry, material: Material,
                 plasma_source: PlasmaHeatSource, profile: HeatFluxProfile,
                 boundary: Optional[BoundaryConditions] = None, surface_flux=None,
                 rear_bc: str = "graphite"):
        if rear_bc not in ("graphite", "vacuum"):
            raise ValueError("rear_bc must be 'graphite' or 'vacuum'")
        self.geo, self.mat = geometry, material
        self.plasma, self.profile = plasma_source, profile
        self.bc = boundary if boundary is not None else BoundaryConditions()
        self.rear_bc = rear_bc
        self._setup_indexing()
        self.surface_flux = surface_flux
        if surface_flux is None:
            self._precompute_plasma_spatial_map()

    def _setup_indexing(self):
        g = self.geo
        self.active_coords = np.argwhere(g.mask_3d)
        self.M = len(self.active_coords)
        self.grid_to_linear = np.full(g.mask_3d.shape, -1, dtype=int)
        self.grid_to_linear[tuple(self.active_coords.T)] = np.arange(self.M)
        self.top_cells = np.flatnonzero(self.active_coords[:, 2] == 0)
        self.bot_cells = np.flatnonzero(self.active_coords[:, 2] == g.nz-1)
        self.volumes = g.cell_volumes[tuple(self.active_coords.T)]
        self.dV = g.dV  # Nominal full-cell volume; use volumes for cut cells.
        self.Az = g.dx*g.dy  # Nominal area; top_areas contains physical areas.
        self.top_areas = g.cell_area[g.mask_2d]
        edges = []
        for lin, (i, j, z) in enumerate(self.active_coords):
            if i+1 < g.nx and g.mask_2d[i+1, j]:
                edges.append((lin, self.grid_to_linear[i+1, j, z],
                              g.x_face_length[i+1, j]*g.dz,
                              g.x_faces[i+1]-g.centroid_x[i, j],
                              g.centroid_x[i+1, j]-g.x_faces[i+1]))
            if j+1 < g.ny and g.mask_2d[i, j+1]:
                edges.append((lin, self.grid_to_linear[i, j+1, z],
                              g.y_face_length[i, j+1]*g.dz,
                              g.y_faces[j+1]-g.centroid_y[i, j],
                              g.centroid_y[i, j+1]-g.y_faces[j+1]))
            if z+1 < g.nz:
                edges.append((lin, self.grid_to_linear[i, j, z+1],
                              g.cell_area[i, j], g.dz/2, g.dz/2))
        edge_array = np.asarray(edges, float).reshape(-1, 5)
        edge_data = (edge_array[:, 0].astype(int), edge_array[:, 1].astype(int),
                     edge_array[:, 2], edge_array[:, 3], edge_array[:, 4])
        self.conn_c1, self.conn_c2 = edge_data[:2]
        rear_kind = VACUUM_FACE if self.rear_bc == "vacuum" else 1
        faces = [(c, area, g.dz/2, 0) for c, area in zip(self.top_cells, self.top_areas)]
        faces.extend((c, area, g.dz/2, rear_kind) for c, area in zip(self.bot_cells, self.top_areas))
        for i, j, length, distance in g.side_segments:
            for z in range(g.nz):
                faces.append((self.grid_to_linear[i, j, z], length*g.dz, distance, 2))
        face_array = np.asarray(faces, float)
        face_data = (face_array[:, 0].astype(int), face_array[:, 1],
                     face_array[:, 2], face_array[:, 3].astype(int))
        side = face_data[3] == 2
        self.side_cells, self.side_areas = face_data[0][side], face_data[1][side]
        self.side_boundaries = list(zip(self.side_cells, self.side_areas))
        self.system = ThermalSystem(self.mat, self.bc, self.volumes, edge_data,
                                    face_data, side_contact=lambda T: self._gap_state(T)[1])
        self.top_face_mask = self.system.kinds == 0
        self.bot_face_mask = self.system.kinds == rear_kind

    def _profile_factors(self, t):
        g = self.geo
        factors = np.broadcast_to(
            self.profile.evaluate_at(g.centroid_x, g.centroid_y, t), g.X.shape)[g.mask_2d]
        if np.any(~np.isfinite(factors)) or np.any(factors < 0):
            raise ValueError("Heat-flux profile must be finite and nonnegative")
        return factors

    def _incidence(self, t):
        g = self.geo
        incidence = self.plasma.compute_sin_theta_inc(
            g.toroidal_tilt_deg, g.bevel_type, g.centroid_y, t=t,
            front_fraction=g.rooftop_front_fraction)
        return np.broadcast_to(incidence, g.X.shape)[g.mask_2d]

    def _precompute_plasma_spatial_map(self):
        """Cache time-independent profile and incidence factors on top faces."""
        g = self.geo
        self.static_profile = self._profile_factors(0.) if not self.profile.time_dependent else None
        self.static_incidence = self._incidence(None) if not self.plasma.alpha_is_time_dependent else None
        factors = self.static_profile if self.static_profile is not None else self._profile_factors(0.)
        incidence = self.static_incidence if self.static_incidence is not None else self._incidence(0.)
        self.spatial_factor_2d = np.zeros(g.X.shape)
        self.spatial_factor_2d[g.mask_2d] = factors*incidence
        self.top_spatial_factor = self.spatial_factor_2d[g.mask_2d]

    def top_flux(self, t):
        """Applied perpendicular heat flux on top faces [W/m^2] at time t."""
        if self.surface_flux is not None:
            value = self.surface_flux(t) if callable(self.surface_flux) else self.surface_flux
            grid = np.asarray(value, dtype=float)
            if grid.shape != self.geo.mask_2d.shape:
                raise ValueError("surface_flux must provide a top-face array of shape (nx, ny)")
            top = grid[self.geo.mask_2d]
        else:
            profile = self.static_profile if self.static_profile is not None else self._profile_factors(t)
            incidence = self.static_incidence if self.static_incidence is not None else self._incidence(t)
            top = self.plasma.get_q_parallel(t)*profile*incidence
        if np.any(~np.isfinite(top)) or np.any(top < 0):
            raise ValueError("Applied heat flux must be finite and nonnegative")
        return top

    def _incident(self, t):
        result = np.zeros(len(self.system.cells))
        result[self.top_face_mask] = self.top_flux(t)
        return result

    def _gap_state(self, T):
        gap = self.bc.gap_model
        if gap is None or not gap.enabled:
            return np.nan, self.bc.h_contact_side
        mean = float(np.average(T, weights=self.volumes))
        radius = self.geo.diameter/2 if self.geo.cross_section == "circular" else self.geo.width/2
        clearance = gap.calculate_gap(mean, radius, float(self.mat.alpha_L(mean)))
        return clearance, self.bc.h_contact_side+gap.effective_h_contact(clearance)

    def solve(self, t_total=None, dt=.01, T_initial=300., method="implicit",
              snapshot_interval=None, *, duration=None):
        """Run with endpoint flux/face diagnostics and integrated energy histories.

        Implicit forcing is sampled at each step midpoint. Explicit forcing is
        sampled at substep starts. Resolve short plasma events in the input dt.
        """
        if t_total is not None and duration is not None and not np.isclose(t_total, duration):
            raise ValueError("Pass either duration or t_total, not conflicting values")
        t_total = 5.0 if (t_total is None and duration is None) else float(duration if duration is not None else t_total)
        if method not in ("implicit", "explicit"):
            raise ValueError("method must be 'implicit' or 'explicit'")
        if any(not np.isfinite(v) or v <= 0 for v in (t_total, dt, T_initial)):
            raise ValueError("t_total, dt and T_initial must be finite and positive")
        if snapshot_interval is None:
            snapshot_interval = t_total/10
        if not np.isfinite(snapshot_interval) or snapshot_interval <= 0:
            raise ValueError("snapshot_interval must be finite and positive")
        n = max(1, int(np.ceil(t_total/dt)))
        times = np.linspace(0., t_total, n+1)
        step_dt = t_total/n
        T = np.full(self.M, T_initial, float)
        self.system.initialize(T_initial)
        Tmax, Tmean, Tbottom, qpeak = (np.empty(n+1) for _ in range(4))
        Ein, Erad, Evac, Egraph, Eint, Eerror = (np.zeros(n+1) for _ in range(6))
        graphite_face_mask = (self.system.kinds == 1) | (self.system.kinds == 2)
        vacuum_face_mask = self.system.kinds == VACUUM_FACE
        gap_hist, h_hist = np.empty(n+1), np.empty(n+1)
        snap_times, snaps, surfaces = [], [], []
        bot_center = int(np.argmin(
            self.geo.centroid_x[self.geo.mask_2d]**2 + self.geo.centroid_y[self.geo.mask_2d]**2))
        gap_enabled = self.bc.gap_model is not None and self.bc.gap_model.enabled
        melted = T_initial >= self.mat.melting_point
        peak_surface_overall = T_initial
        gap_closure_time = None
        next_snapshot = 0.

        # Liquid metal & divertlet diagnostics
        from .evaporation import NoEvaporation
        from .vapor_shielding import NoVaporShielding
        evap_model = getattr(self.bc, "evaporation_model", None)
        shield_model = getattr(self.bc, "vapor_shielding_model", None)
        has_evap = evap_model is not None and not isinstance(evap_model, NoEvaporation)
        has_shield = shield_model is not None and not isinstance(shield_model, NoVaporShielding)
        has_cavity = getattr(self.bc, "divertlet_cavity", None) is not None
        has_hydraulics = getattr(self.bc, "cps_hydraulics", None) is not None

        m_dot_hist = np.zeros(n+1)
        mass_loss_hist = np.zeros(n+1)
        Eevap = np.zeros(n+1)
        Eshield = np.zeros(n+1)
        eta_vs_hist = np.zeros(n+1)
        P_cavity_hist = np.zeros(n+1)
        dryout_flag = False
        dryout_time = None

        for step, t in enumerate(times):
            if step:
                if method == "implicit":
                    incident = self._incident((times[step-1]+t)/2)
                    self.system.set_time(t)
                    T, face, loss = self.system.implicit_step(T, step_dt, incident)
                    dEin = step_dt*float(np.sum(self.system.areas*incident))
                    dErad = step_dt*float(np.sum(self.top_areas*loss[self.top_face_mask]))
                    dEvac = step_dt*float(np.sum(
                        self.system.areas[vacuum_face_mask]*loss[vacuum_face_mask]))
                    dEgraph = step_dt*float(np.sum(
                        self.system.areas[graphite_face_mask]*loss[graphite_face_mask]))
                else:
                    T, dEin, dErad, dEgraph = self.system.explicit_step(
                        T, times[step-1], step_dt, self._incident)
                    dEvac = self.system.last_vacuum_energy
                    peak_surface_overall = max(peak_surface_overall, self.system.last_step_peak_surface)
                    melted = melted or self.system.last_step_peak_any >= self.mat.melting_point

                Eevap[step] = Eevap[step-1] + self.system.last_evap_energy
                Eshield[step] = Eshield[step-1] + self.system.last_shield_energy
                mass_loss_hist[step] = mass_loss_hist[step-1] + self.system.last_evap_mass
                if has_cavity:
                    P_cavity_hist[step] = self.bc.divertlet_cavity.P_vapor
                if has_hydraulics:
                    dryout_flag = self.bc.cps_hydraulics.dryout_occurred
                    dryout_time = self.bc.cps_hydraulics.dryout_time

                Ein[step] = Ein[step-1]+dEin
                Erad[step] = (Erad[step-1]+dErad
                              - self.system.last_evap_energy - self.system.last_shield_energy)
                Evac[step] = Evac[step-1]+dEvac
                Egraph[step] = Egraph[step-1]+dEgraph
                Eint[step] = self.system.energy_change(T)
                top_losses = Erad[step]+Eevap[step]+Eshield[step]
                total_losses = top_losses+Evac[step]+Egraph[step]
                denominator = max(abs(Ein[step]), abs(total_losses),
                                  abs(Eint[step]), 1e-12)
                Eerror[step] = 100*(Ein[step]-total_losses-Eint[step])/denominator

            incident = self._incident(t)
            self.system.set_time(t)
            face = self.system.state(T, incident)[3] if step else T[self.system.cells]
            top = face[self.top_face_mask]
            Tmax[step] = top.max()
            peak_surface_overall = max(peak_surface_overall, Tmax[step])
            Tmean[step] = np.average(top, weights=self.top_areas)
            Tbottom[step] = face[self.bot_face_mask][bot_center]
            qpeak[step] = incident[self.top_face_mask].max()
            melted = melted or max(T.max(), face.max()) >= self.mat.melting_point
            gap_hist[step], h_hist[step] = self._gap_state(T)
            if gap_enabled and gap_hist[step] <= 0 and gap_closure_time is None:
                gap_closure_time = float(t)

            if has_evap or has_shield:
                q_r, q_e, q_s, m_d = self.system.decompose_face_loss(face, incident)
                m_dot_hist[step] = float(np.max(m_d))
                top_inc = incident[self.top_face_mask]
                if np.any(top_inc > 0):
                    eta_vs_hist[step] = float(np.max(np.divide(
                        q_s, top_inc, out=np.zeros_like(q_s), where=top_inc > 0)))

            if t >= next_snapshot-1e-12 or step == n:
                snaps.append(self._vec_to_3d(T))
                surface = np.full(self.geo.mask_2d.shape, np.nan)
                surface[self.geo.mask_2d] = top
                surfaces.append(surface)
                snap_times.append(float(t))
                next_snapshot = (np.floor((t+1e-12)/snapshot_interval)+1)*snapshot_interval

        fraction = float(np.sum(self.volumes[T >= self.mat.melting_point])/np.sum(self.volumes))
        return SimulationResult(
            time=times, T_max_surface=Tmax, T_mean_surface=Tmean,
            T_bottom_center=Tbottom, q_plasma_history=qpeak,
            snapshot_times=snap_times, snapshots_3d=snaps, snapshots_surface=surfaces,
            geometry=self.geo, material=self.mat, boundary=self.bc,
            energy_in=Ein, energy_radiated_top=Erad, energy_lost_graphite=Egraph,
            energy_internal_change=Eint, energy_balance_error_percent=Eerror,
            T_final=self._vec_to_3d(T),
            energy_radiated_vacuum=Evac if self.rear_bc == "vacuum" else None, peak_temperature=float(peak_surface_overall),
            melted=bool(melted), melt_fraction=fraction,
            gap_radial_history=gap_hist if gap_enabled else None,
            h_side_effective_history=h_hist if gap_enabled else None,
            gap_closed=gap_closure_time is not None, gap_closure_time=gap_closure_time,
            method=method,
            m_dot_evap_history=m_dot_hist if has_evap else None,
            mass_loss_cumulative_history=mass_loss_hist if has_evap else None,
            energy_evaporated_top=Eevap if has_evap else None,
            energy_vapor_shielded=Eshield if has_shield else None,
            vapor_shielding_history=eta_vs_hist if has_shield else None,
            divertlet_pressure_history=P_cavity_hist if has_cavity else None,
            dryout_occurred=dryout_flag,
            dryout_time=dryout_time)

    def _vec_to_3d(self, vec):
        arr = np.full(self.geo.mask_3d.shape, np.nan)
        arr[tuple(self.active_coords.T)] = vec
        return arr

