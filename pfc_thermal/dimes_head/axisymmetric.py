"""Axisymmetric r-depth finite-volume solver for stepped circular buttons.

Models a stepped circular insert (narrow exposed neck above a wider buried
body) with graphite side contact and vacuum radiation on the rear face and
annular shoulder. Reuses :class:`~pfc_thermal.thermal_system.ThermalSystem`
with native ``VACUUM_FACE`` boundary handling.
"""
from dataclasses import dataclass
import numpy as np

from ..boundary import BoundaryConditions
from ..materials import Tungsten
from ..thermal_system import ThermalSystem, VACUUM_FACE


@dataclass
class ButtonResult:
    """Time-resolved axisymmetric temperature and energy balance for a stepped button."""
    time: np.ndarray
    temperatures: np.ndarray
    surface_temperature: np.ndarray
    energy_in: np.ndarray
    energy_side_exchange: np.ndarray
    energy_vacuum_radiated: np.ndarray
    energy_top_radiated: np.ndarray
    energy_internal_change: np.ndarray
    energy_balance_error: np.ndarray
    solver: object

    @property
    def peak_surface(self):
        return float(self.surface_temperature.max())

    @property
    def peak_temperature(self) -> float:
        return float(self.temperatures.max())

    @property
    def max_energy_residual(self) -> float:
        return float(np.max(np.abs(self.energy_balance_error)))

    def save(self, path):
        np.savez_compressed(
            path,
            time=self.time,
            temperature=self.temperatures,
            surface_temperature=self.surface_temperature,
            r_faces_m=self.solver.r_faces,
            depth_faces_m=self.solver.z_faces,
            cell_indices=self.solver.coords,
            energy_in=self.energy_in,
            energy_side_exchange=self.energy_side_exchange,
            energy_vacuum_radiated=self.energy_vacuum_radiated,
            energy_top_radiated=self.energy_top_radiated,
            energy_internal_change=self.energy_internal_change,
            energy_balance_error_J=self.energy_balance_error,
        )


class SteppedButtonSolver:
    """Full-annulus control volumes: side contact only, free rear and shoulder.

    ``r`` and ``depth`` are SI meters, with ``depth`` positive into the insert.
    No latent heat or moving geometry. Graphite is prescribed as a reservoir,
    not a solved coupled holder.
    """

    def __init__(self, geometry, h_side=750.0, T_graphite=300.0, T_vessel=300.0,
                 dr_mm=0.25, dz_mm=0.25, material=Tungsten):
        if min(dr_mm, dz_mm) <= 0:
            raise ValueError("Button mesh spacing must be positive")
        g = self.geometry = geometry
        if g.feature_diameter_mm <= 0:
            raise ValueError("Enable a positive-diameter button before constructing its solver")
        rn = g.feature_diameter_mm * 0.0005
        rb = g.button_body_diameter_mm * 0.0005
        neck = g.button_neck_depth_mm * 0.001
        depth = g.button_depth_mm * 0.001

        def _faces(a, b, spacing):
            if a == b:
                return np.array([a])
            return np.linspace(a, b, max(1, int(np.ceil((b - a) / spacing))) + 1)

        self.r_faces = np.r_[_faces(0.0, rn, dr_mm * 0.001), _faces(rn, rb, dr_mm * 0.001)[1:]]
        self.z_faces = np.r_[_faces(0.0, neck, dz_mm * 0.001), _faces(neck, depth, dz_mm * 0.001)[1:]]
        r = (self.r_faces[:-1] + self.r_faces[1:]) / 2.0
        z = (self.z_faces[:-1] + self.z_faces[1:]) / 2.0
        self.mask = (r[:, None] < rn) | (z[None, :] > neck)
        self.coords = np.argwhere(self.mask)
        index = np.full(self.mask.shape, -1, int)
        index[tuple(self.coords.T)] = np.arange(len(self.coords))
        self.volumes, edges, boundary, self.face_locations = [], [], [], []
        for cell, (i, k) in enumerate(self.coords):
            r0, r1 = self.r_faces[i:i + 2]
            z0, z1 = self.z_faces[k:k + 2]
            area = np.pi * (r1 * r1 - r0 * r0)
            self.volumes.append(area * (z1 - z0))
            for di, dk in ((1, 0), (0, 1)):
                ii, kk = i + di, k + dk
                if ii < len(r) and kk < len(z) and self.mask[ii, kk]:
                    face_area = 2.0 * np.pi * r1 * (z1 - z0) if di else area
                    d1 = (r1 - r[i]) if di else (z1 - z[k])
                    d2 = (r[ii] - r1) if di else (z[kk] - z1)
                    edges.append((cell, index[ii, kk], face_area, d1, d2))
            # Top = loaded neck; annular shoulder = vacuum, never graphite contact.
            if k == 0 or not self.mask[i, k - 1]:
                kind = 0 if k == 0 else VACUUM_FACE
                boundary.append((cell, area, (z1 - z0) / 2.0, kind))
                self.face_locations.append((r[i], z0))
            if k == len(z) - 1:
                boundary.append((cell, area, (z1 - z0) / 2.0, VACUUM_FACE))
                self.face_locations.append((r[i], z1))
            if i == len(r) - 1 or not self.mask[i + 1, k]:
                boundary.append((cell, 2.0 * np.pi * r1 * (z1 - z0), (r1 - r0) / 2.0, 2))
                self.face_locations.append((r1, z[k]))
        self.volumes = np.asarray(self.volumes)
        edges = np.asarray(edges).reshape(-1, 5)
        boundary = np.asarray(boundary)
        self.face_locations = np.asarray(self.face_locations)
        self.boundary = BoundaryConditions(
            T_graphite=T_graphite,
            T_vessel=T_vessel,
            h_contact_side=h_side,
            h_contact_bottom=0.0,
        )
        self.system = ThermalSystem(
            material,
            self.boundary,
            self.volumes,
            (edges[:, 0].astype(int), edges[:, 1].astype(int), edges[:, 2], edges[:, 3], edges[:, 4]),
            (boundary[:, 0].astype(int), boundary[:, 1], boundary[:, 2], boundary[:, 3].astype(int)),
        )
        self.top = self.system.kinds == 0
        self.side = self.system.kinds == 2
        self.vacuum = self.system.kinds == VACUUM_FACE
        self.r_centers = r[:np.sum(self.top)]

    def solve(self, q_perp, duration=None, dt=0.01, T_initial=300.0, *, t_total=None):
        if duration is not None and t_total is not None and not np.isclose(duration, t_total):
            raise ValueError("Pass either duration or t_total, not conflicting values")
        duration = 0.2 if (duration is None and t_total is None) else float(duration if duration is not None else t_total)
        flux = q_perp if callable(q_perp) else lambda t: q_perp
        if (not all(np.isfinite(v) for v in (duration, dt, T_initial))
                or min(duration, dt, T_initial) <= 0):
            raise ValueError("Flux must be nonnegative; time and temperature must be positive")

        def checked_flux(t):
            q = float(flux(t))
            if not np.isfinite(q) or q < 0:
                raise ValueError("Incident flux must be finite and nonnegative")
            return q

        checked_flux(0.0)
        g = self.geometry
        # Axisymmetry is exact for the assumed uniform load only when the entire
        # neck is on the same side of the surrounding-tile shadow boundary.
        points = np.array([
            [g.feature_x_mm - g.feature_diameter_mm / 2.0, g.feature_y_mm, 0.0],
            [g.feature_x_mm + g.feature_diameter_mm / 2.0, g.feature_y_mm, 0.0],
        ])
        exposed = g.above_surrounding_tiles(g.to_world(points))
        if exposed[0] != exposed[1]:
            raise ValueError(
                "Partially shadowed button requires a 3D solver; axisymmetric loading would not be valid"
            )
        incident = np.zeros(len(self.system.cells))
        n = int(np.ceil(duration / dt))
        time = np.linspace(0.0, duration, n + 1)
        step = duration / n
        T = np.full(len(self.volumes), T_initial)
        self.system.initialize(T_initial)
        history, surface = [T.copy()], [np.full(np.sum(self.top), T_initial)]
        ein, eside, evac, etop, eint = ([0.0] for _ in range(5))
        for t in time[1:]:
            incident[self.top] = checked_flux(t - step / 2.0) if np.all(exposed) else 0.0
            self.system.set_time(t)
            T, face, loss = self.system.implicit_step(T, step, incident)
            power = self.system.areas * loss
            ein.append(ein[-1] + step * np.sum(self.system.areas * incident))
            eside.append(eside[-1] + step * power[self.side].sum())
            evac.append(evac[-1] + step * power[self.vacuum].sum())
            etop.append(etop[-1] + step * power[self.top].sum())
            eint.append(self.system.energy_change(T))
            history.append(T.copy())
            surface.append(face[self.top].copy())
        arrays = [np.asarray(a) for a in (ein, eside, evac, etop, eint)]
        error = arrays[0] - arrays[1] - arrays[2] - arrays[3] - arrays[4]
        return ButtonResult(time, np.asarray(history), np.asarray(surface), *arrays, error, self)
