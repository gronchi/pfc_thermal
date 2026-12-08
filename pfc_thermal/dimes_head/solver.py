"""Coupled graphite/button finite volumes on clipped Cartesian columns.

The cylinder boundary uses cell-center inclusion (staircase in plan view).
Top cells are clipped to the physical ramp/cap height. Horizontal conduction
uses face overlaps and a two-point approximation; refine dx and dz together.
Optional local x/y and upper-layer refinement retain coarse outer graphite.
Rear supports are independent lumped paths to prescribed reservoirs, not solids.
"""
from dataclasses import dataclass
from typing import Callable, Union, Optional
from importlib.util import find_spec
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import cg
from threadpoolctl import threadpool_limits
from .geometry import DiMESHeadGeometry
from ..materials import Tungsten, Graphite
from ..boundary import STEFAN_BOLTZMANN, _reservoir_temperature
from .mesh import graded_faces
from .linear import GraphLaplacian


@dataclass(frozen=True)
class RearSupport:
    """Effective total conductance [W/K], including interfaces and contact area."""
    name: str
    conductance: float
    temperature: Union[float, Callable[[float], float]] = 300.

    def __post_init__(self):
        if not np.isfinite(self.conductance) or self.conductance < 0:
            raise ValueError("Support conductance must be finite and nonnegative")
        _reservoir_temperature(self.temperature, 0., self.name)


@dataclass
class HeadResult:
    time: np.ndarray
    temperatures: np.ndarray  # snapshots, active cells; cell centers [K]
    energy_in: np.ndarray
    energy_lost: np.ndarray
    energy_internal_change: np.ndarray
    energy_balance_error: np.ndarray  # signed residual [J]
    solver: object
    snapshot_times: Optional[np.ndarray] = None
    sample_peak_history: Optional[np.ndarray] = None
    holder_peak_history: Optional[np.ndarray] = None

    def __post_init__(self):
        if self.snapshot_times is None:
            self.snapshot_times = self.time

    @property
    def sample_peak(self):
        if self.sample_peak_history is not None:
            return self.sample_peak_history
        return self.temperatures[:, self.solver.is_sample].max(axis=1)

    @property
    def holder_peak(self):
        if self.holder_peak_history is not None:
            return self.holder_peak_history
        return self.temperatures[:, ~self.solver.is_sample].max(axis=1)

    @property
    def sample_peak_temperature(self) -> float:
        return float(np.max(self.sample_peak))

    @property
    def peak_temperature(self) -> float:
        """Maximum temperature [K] across all solved regions (sample and holder)."""
        return float(max(np.max(self.sample_peak), np.max(self.holder_peak)))

    @property
    def max_energy_residual(self) -> float:
        return float(np.max(np.abs(self.energy_balance_error)))

    @property
    def part_max(self) -> dict:
        return {
            "sample": np.asarray(self.sample_peak, dtype=float),
            "holder": np.asarray(self.holder_peak, dtype=float),
        }

    def save_snapshot(self, path, snapshot=-1):
        """Save a single 3D clipped-cell FV temperature snapshot to NPZ."""
        s = self.solver
        np.savez_compressed(
            path,
            temperature_K=self.temperatures[snapshot],
            coords=s.coords,
            x_faces=s.x_faces,
            y_faces=s.y_faces,
            lower_z=s.lo,
            upper_z=s.hi,
            is_tungsten=s.is_sample,
            time_s=float(self.snapshot_times[snapshot]),
        )


class DiMESHeadSolver:
    """One W button and a thermally evolving graphite head.

    No rear contact with graphite. Side contact acts only below height zero;
    the annular shoulder contacts the retaining lip via h_lip (defaults to h_side).
    Supports distribute total G over the button rear face. Exposed surfaces
    radiate to the vessel; internal cavity faces radiate to a prescribed rear
    reservoir. No phase change, melt motion, sheath spreading or curved B lines.
    """
    def __init__(self, geometry=None, spacing_mm=1.0, dz_mm=0.5,
                 h_side=750., supports=(), T_vessel=300., T_rear=300.,
                 background_flux=0., h_lip=None, sample_spacing_mm=None, surface_dz_mm=None,
                 sample_material=None, holder_material=None, materials=None):
        self.geometry = geometry or DiMESHeadGeometry()
        if materials is not None:
            from ..materials import get_material
            mat_map = {str(k).lower(): get_material(v) for k, v in materials.items()}
            unknown = set(mat_map) - {"sample", "holder", "head"}
            if unknown:
                raise ValueError(
                    f"Unknown DiMESHeadSolver material keys {sorted(unknown)}; expected 'sample' and 'holder'/'head'"
                )
            if sample_material is None and "sample" in mat_map:
                sample_material = mat_map["sample"]
            if holder_material is None:
                holder_material = mat_map.get("holder", mat_map.get("head"))
        self.sample_material = sample_material if sample_material is not None else Tungsten
        self.holder_material = holder_material if holder_material is not None else Graphite
        if any(not np.isfinite(v) or v <= 0 for v in (spacing_mm, dz_mm)):
            raise ValueError("Mesh spacings must be positive")
        if any(not np.isfinite(v) or v < 0 for v in (h_side, background_flux)):
            raise ValueError("Conductance and background flux must be nonnegative")
        self.h_side, self.supports = h_side, tuple(supports)
        self.h_lip = h_side if h_lip is None else float(h_lip)
        if not np.isfinite(self.h_lip) or self.h_lip < 0:
            raise ValueError("Lip conductance must be finite and nonnegative")
        self.T_vessel, self.T_rear = T_vessel, T_rear
        self.background_flux = background_flux
        for name, value in (("sample_spacing_mm", sample_spacing_mm), ("surface_dz_mm", surface_dz_mm)):
            if value is not None and (not np.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive")
        self._mesh(
            float(spacing_mm) * 1e-3,
            float(dz_mm) * 1e-3,
            None if sample_spacing_mm is None else float(sample_spacing_mm) * 1e-3,
            None if surface_dz_mm is None else float(surface_dz_mm) * 1e-3,
        )

    def _mesh(self, spacing, dz, sample_spacing=None, surface_dz=None):
        g = self.geometry
        spacing = min(spacing, g.head_diameter/3)
        radius = g.sample_body_diameter/2+2*(sample_spacing or spacing)
        self.x_faces = graded_faces(g.head_diameter/2, g.sample_x, radius, spacing, sample_spacing)
        self.y_faces = graded_faces(g.head_diameter/2, g.sample_y, radius, spacing, sample_spacing)
        self.x_widths, self.y_widths = np.diff(self.x_faces), np.diff(self.y_faces)
        self.x = (self.x_faces[:-1]+self.x_faces[1:])/2
        self.y = (self.y_faces[:-1]+self.y_faces[1:])/2
        nx, ny = len(self.x), len(self.y)
        self.dx = float(max(self.x_widths.max(), self.y_widths.max()))
        self.cell_area = self.x_widths[:, None]*self.y_widths[None, :]
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="ij")
        self.top_height, self.top_slope = g.height_and_slope(self.X, self.Y)
        self.plan_mask = self.X**2+self.Y**2 < (g.head_diameter/2)**2
        self.button_mask = g.sample_mask(self.X, self.Y) & self.plan_mask
        self.body_mask = g.body_mask(self.X, self.Y) & self.plan_mask
        if self.button_mask.sum() < 4:
            raise ValueError("Resolve the sample with at least four columns; reduce spacing")
        zf = np.arange(-g.head_depth, max(g.protrusion, 0.)+dz, dz)
        if zf[-1] < g.protrusion:
            zf = np.append(zf, zf[-1]+dz)
        if surface_dz is not None:
            # Fine layers cover the inclined face and the complete retaining lip.
            fine = min(surface_dz, dz)
            upper = max(g.protrusion, 0.)
            fine_faces = np.linspace(-g.lip_depth, upper,
                                     int(np.ceil((upper+g.lip_depth)/fine))+1)
            zf = np.r_[zf[zf < -g.lip_depth], fine_faces]
        # Align material transitions exactly even when dz does not divide the
        # lip depth. Merge round-off duplicates to avoid sliver cells.
        zf = np.unique(np.round(np.r_[zf, -g.sample_depth, -g.lip_depth, 0.], 14))
        self.lower = np.maximum(zf[:-1][None, None, :],
                                np.where(self.body_mask, -g.sample_depth, -g.head_depth)[..., None])
        self.upper = np.minimum(zf[1:][None, None, :], self.top_height[..., None])
        mask = self.plan_mask[..., None] & (self.upper-self.lower > 1e-12)
        self.mask = mask
        coords = np.argwhere(mask)
        self.coords = coords
        self.index = np.full(mask.shape, -1, int)
        self.index[mask] = np.arange(len(coords))
        ijk = tuple(coords.T)
        self.lo, self.hi = self.lower[ijk], self.upper[ijk]
        self.z = (self.lo+self.hi)/2
        self.volumes = self.cell_area[coords[:, 0], coords[:, 1]]*(self.hi-self.lo)
        self.is_sample = g.sample_solid_mask(self.X[coords[:, 0], coords[:, 1]],
                                             self.Y[coords[:, 0], coords[:, 1]], self.z)
        self.top_ids = np.full(self.X.shape, -1, int)
        self.bottom_ids = self.top_ids.copy()
        for i, j in np.argwhere(self.plan_mask):
            ids = self.index[i, j][mask[i, j]]
            self.bottom_ids[i, j], self.top_ids[i, j] = ids[0], ids[-1]
        edges, faces = [], []
        # face: cell, area, kind (0 exposed, 1 cavity), x, y, height, normal xyz
        for c, (i, j, k) in enumerate(coords):
            x, y = self.X[i, j], self.Y[i, j]
            wx, wy = self.x_widths[i], self.y_widths[j]
            if c == self.top_ids[i, j]:
                slope = self.top_slope[i, j]
                norm = np.sqrt(1+slope*slope)
                faces.append((c, wx*wy*norm, 0, x, y, self.hi[c], 0, -slope/norm, 1/norm))
            if c == self.bottom_ids[i, j]:
                faces.append((c, wx*wy, 1, x, y, self.lo[c], 0, 0, -1))
            if k+1 < mask.shape[2] and mask[i, j, k+1]:
                b = self.index[i, j, k+1]
                lip_contact = self.is_sample[c] != self.is_sample[b]
                resistance = (1/self.h_lip if self.h_lip else np.inf) if lip_contact else 0.
                edges.append((c, b, wx*wy, (self.hi[c]-self.lo[c])/2,
                              (self.hi[b]-self.lo[b])/2, resistance))
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ii, jj = i+di, j+dj
                b = self.index[ii, jj, k] if 0 <= ii < nx and 0 <= jj < ny else -1
                overlap = max(0., min(self.hi[c], self.hi[b])-max(self.lo[c], self.lo[b])) if b >= 0 else 0.
                if b > c and overlap:
                    contact = self.is_sample[c] != self.is_sample[b]
                    width, distance, other_distance = ((wy, wx/2, self.x_widths[ii]/2) if di else
                                                       (wx, wy/2, self.y_widths[jj]/2))
                    edges.append((c, b, width*overlap, distance, other_distance,
                                  1/self.h_side if contact and self.h_side else (np.inf if contact else 0.)))
                # Uncovered parts of a vertical face; split at graphite level.
                intervals = [(self.lo[c], self.hi[c])] if b < 0 else [
                    (self.lo[c], min(self.hi[c], self.lo[b])),
                    (max(self.lo[c], self.hi[b]), self.hi[c])]
                for low, high in intervals:
                    # The inclined top face already represents the ramp area.
                    # A column-height difference inside the same button is a
                    # mesh artifact, not an additional physical vertical wall.
                    if (self.is_sample[c] and 0 <= ii < nx and 0 <= jj < ny
                            and self.button_mask[ii, jj]
                            and low >= self.top_height[ii, jj]-1e-12):
                        continue
                    for a, z, kind in ((low, min(high, 0.), 1), (max(low, 0.), high, 0)):
                        if z-a > 1e-12:
                            faces.append((c, (wy if di else wx)*(z-a), kind, x+di*wx/2,
                                          y+dj*wy/2, (a+z)/2, di, dj, 0))
        self.edges = np.asarray(edges)
        self.faces = np.asarray(faces)
        self.fc = self.faces[:, 0].astype(int)
        self.e1, self.e2 = self.edges[:, 0].astype(int), self.edges[:, 1].astype(int)
        self.bottom_sample = self.bottom_ids[self.body_mask]
        self.rear_area_weights = self.cell_area[self.body_mask]/self.cell_area[self.body_mask].sum()

    def _property(self, name, T):
        value = np.empty_like(T)
        for flag, mat in ((True, self.sample_material), (False, self.holder_material)):
            m = self.is_sample == flag
            value[m] = getattr(mat, name)(T[m])
        return value

    def incident(self, q_parallel, alpha_deg):
        """Flux on physical exposed faces; includes protruding vertical edges."""
        g, f = self.geometry, self.faces
        exposed = f[:, 2] == 0
        walls = exposed & self.is_sample[self.fc] & (f[:,8] == 0)
        visible = g.incident_visibility(f[:,3:6], alpha_deg, walls)
        a = np.radians(alpha_deg)
        projection = np.maximum(-f[:, 7]*np.cos(a)+f[:, 8]*np.sin(a), 0.)
        return np.where(exposed, self.background_flux+q_parallel*projection*visible, 0.)

    def solve(self, t_total=None, dt=.02, q_parallel=40e6, alpha_deg=1.5, T_initial=300.,
              preconditioner="jacobi", blas_threads=1, snapshot_interval=None, face_flux=None,
              *, duration=None):
        """Backward Euler with conservative sensible enthalpy and nonlinear radiation.

        q_parallel and alpha_deg can be scalars or callables of time [s].
        face_flux(t) optionally supplies incident W/m² for each mesh face at the step midpoint.
        All steps retain scalar diagnostics; snapshot_interval optionally limits
        stored 3D fields to selected step endpoints. Temperatures are cell centers.
        Jacobi is the default; auto uses PyAMG when installed, otherwise Jacobi.
        A single BLAS thread avoids oversubscription on sparse/vector operations.
        """
        if t_total is not None and duration is not None and not np.isclose(t_total, duration):
            raise ValueError("Pass either duration or t_total, not conflicting values")
        t_total = 1.0 if (t_total is None and duration is None) else float(duration if duration is not None else t_total)
        if preconditioner not in ("auto", "jacobi", "amg"):
            raise ValueError("preconditioner must be auto, jacobi or amg")
        if preconditioner == "auto":
            preconditioner = "amg" if find_spec("pyamg") is not None else "jacobi"
        if preconditioner == "amg" and find_spec("pyamg") is None:
            raise ImportError('Multigrid acceleration requires: pip install -e ".[accelerate]"')
        if not isinstance(blas_threads, int) or blas_threads < 1:
            raise ValueError("blas_threads must be a positive integer")
        with threadpool_limits(limits=blas_threads, user_api="blas"):
            return self._solve(t_total, dt, q_parallel, alpha_deg, T_initial, preconditioner, snapshot_interval, face_flux)

    def _solve(self, t_total, dt, q_parallel, alpha_deg, T_initial, preconditioner, snapshot_interval, face_flux):
        if any(not np.isfinite(v) or v <= 0 for v in (t_total, dt, T_initial)):
            raise ValueError("Time, timestep and initial temperature must be positive")
        if snapshot_interval is not None and (not np.isfinite(snapshot_interval) or snapshot_interval <= 0):
            raise ValueError("snapshot_interval must be finite and positive")
        times = np.linspace(0, t_total, int(np.ceil(t_total/dt))+1)
        T = np.full(len(self.volumes), T_initial)
        mass = self.volumes*self._property("rho", T)
        initial_enthalpy = self._property("enthalpy_change", T)
        current_enthalpy = initial_enthalpy
        history = [T.copy()]
        snapshot_times, peak_history, holder_peak_history = [0.], [T_initial], [T_initial]
        next_snapshot = snapshot_interval
        ein, eloss, eint = [0.], [0.], [0.]
        size = len(T)
        laplacian = GraphLaplacian(size, self.e1, self.e2)
        multigrid = None
        if preconditioner == "amg":
            from pyamg import ruge_stuben_solver
        for t0, t in zip(times[:-1], times[1:]):
            step = t-t0
            q = float(q_parallel((t+t0)/2) if callable(q_parallel) else q_parallel)
            alpha = float(alpha_deg((t+t0)/2) if callable(alpha_deg) else alpha_deg)
            if not np.isfinite(q) or q < 0:
                raise ValueError("Parallel flux must be finite and nonnegative")
            flux = self.incident(q, alpha) if face_flux is None else np.asarray(face_flux((t+t0)/2))
            if flux.shape != self.fc.shape or not np.all(np.isfinite(flux)) or np.any(flux < 0):
                raise ValueError("Expected finite nonnegative incident flux on each mesh face")
            pin = np.bincount(self.fc, self.faces[:, 1]*flux, minlength=size)
            env = np.where(self.faces[:, 2] == 0,
                           _reservoir_temperature(self.T_vessel, t, "T_vessel"),
                           _reservoir_temperature(self.T_rear, t, "T_rear"))
            h_old = current_enthalpy
            for iteration in range(60):
                k = self._property("k", T)
                edge = self.edges[:, 2]/(self.edges[:, 3]/k[self.e1]+self.edges[:, 4]/k[self.e2]+self.edges[:, 5])
                L = laplacian.update(edge)
                eps = self._property("eps", T)[self.fc]
                rad = self.faces[:, 1]*eps*STEFAN_BOLTZMANN*(T[self.fc]**4-env**4)
                drad = self.faces[:, 1]*eps*STEFAN_BOLTZMANN*4*T[self.fc]**3
                loss = np.bincount(self.fc, rad, minlength=size)
                slope = np.bincount(self.fc, drad, minlength=size)
                for support in self.supports:
                    G = support.conductance*self.rear_area_weights
                    temp = _reservoir_temperature(support.temperature, t, support.name)
                    loss[self.bottom_sample] += G*(T[self.bottom_sample]-temp)
                    slope[self.bottom_sample] += G
                current_enthalpy = self._property("enthalpy_change", T)
                stored = mass*(current_enthalpy-h_old)
                residual = stored/step+L@T+loss-pin
                residual_norm = np.max(np.abs(residual))
                if residual_norm < 1e-7:
                    break
                J = laplacian.update(edge, mass*self._property("cp", T)/step+slope)
                # Inexact Newton: loose early corrections, progressively tight
                # solves near convergence. The nonlinear conservation residual
                # still has the same absolute acceptance criterion.
                linear_rtol = min(.05, max(1e-10, .1*np.sqrt(residual_norm)))
                if preconditioner == "amg":
                    if multigrid is None:
                        # The mesh connectivity stays fixed. Reusing the first
                        # hierarchy is a preconditioner choice only: every Krylov
                        # solve still uses the current nonlinear Jacobian.
                        multigrid = ruge_stuben_solver(J.copy(), max_coarse=50)
                    M = multigrid.aspreconditioner(cycle="V")
                else:
                    M = diags(1/J.diagonal())
                delta, info = cg(J, -residual, M=M,
                                 rtol=linear_rtol, atol=1e-12, maxiter=3000)
                if info != 0 or np.any(~np.isfinite(delta)):
                    raise RuntimeError("Head linear solve failed; reduce dt or refine the mesh")
                damping = min(1., .8*np.min(T[delta < 0]/-delta[delta < 0])) if np.any(delta < 0) else 1.
                T += damping*delta
            else:
                raise RuntimeError("Head solver failed to converge; reduce dt")
            peak_history.append(float(T[self.is_sample].max()))
            holder_peak_history.append(float(T[~self.is_sample].max()))
            if snapshot_interval is None or t >= next_snapshot-1e-12 or t == times[-1]:
                history.append(T.copy())
                snapshot_times.append(float(t))
                if snapshot_interval is not None:
                    next_snapshot = (np.floor((t+1e-12)/snapshot_interval)+1)*snapshot_interval
            ein.append(ein[-1]+step*pin.sum())
            eloss.append(eloss[-1]+step*loss.sum())
            eint.append(float(np.sum(mass*(current_enthalpy-initial_enthalpy))))
        ein, eloss, eint = map(np.asarray, (ein, eloss, eint))
        return HeadResult(times, np.asarray(history), ein, eloss, eint, ein-eloss-eint, self,
                           np.asarray(snapshot_times), np.asarray(peak_history),
                           np.asarray(holder_peak_history))


# Compatibility with earlier scripts and saved Python objects.
PFCHeadSolver = DiMESHeadSolver
