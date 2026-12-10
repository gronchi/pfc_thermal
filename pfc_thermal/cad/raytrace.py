"""General 3D CAD ray tracing (Level 1) and curved 3D tokamak field-line tracing (Level 2).

Level 1 (:class:`SurfaceOccluder`) casts straight upstream rays against any
arbitrary 3D triangle mesh (imported STEP assemblies, tilted heads, slots, or
surrounding divertor tiles) using Intel Embree (``embreex``) when installed,
falling back automatically to ``trimesh`` + ``rtree`` BVH or VTK's ``vtkOBBTree``.

Level 2 (:func:`trace_efit_field_lines`) integrates curved 3D helical magnetic
field lines ``dX/ds = b_upstream(R, Z)`` in tokamak Cartesian coordinates using
vectorized 4th-order Runge-Kutta (RK4), testing each chord segment against the
3D CAD occluder (sample + optional surrounding divertor wall mesh) and returning
per-face visibility, local pitch projection, normalized flux ``psi_N``, and
``|B|`` for flux-expansion scaling.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable, Optional, Sequence, Tuple, Union

import numpy as np


@dataclass(frozen=True)
class TokamakFrame:
    """Rigid-body placement of a local sample CAD frame ``(x, y, z)`` in a 3D tokamak.

    Local coordinates are in meters:
    - ``+x``: radial outward (``+e_R`` at ``phi_anchor``)
    - ``+y``: toroidal (``+e_phi`` at ``phi_anchor``)
    - ``+z``: vertical upward (``+e_Z``)

    Default anchor matches the DIII-D DiMES lower-divertor shelf position.
    """

    R_anchor_m: float = 1.486
    Z_anchor_m: float = -1.249
    phi_anchor_rad: float = 0.0

    def local_to_tokamak_points(self, xyz_local_m: np.ndarray) -> np.ndarray:
        """Transform local ``(N, 3)`` points [m] into 3D tokamak Cartesian ``(X, Y, Z)`` [m]."""
        pts = np.atleast_2d(np.asarray(xyz_local_m, dtype=float))
        c = float(np.cos(self.phi_anchor_rad))
        s = float(np.sin(self.phi_anchor_rad))
        r_local = self.R_anchor_m + pts[:, 0]
        y_local = pts[:, 1]
        X = r_local * c - y_local * s
        Y = r_local * s + y_local * c
        Z = self.Z_anchor_m + pts[:, 2]
        return np.column_stack((X, Y, Z))

    def local_to_tokamak_vectors(self, vecs_local: np.ndarray) -> np.ndarray:
        """Rotate local ``(N, 3)`` vectors into 3D tokamak Cartesian ``(Vx, Vy, Vz)``."""
        v = np.atleast_2d(np.asarray(vecs_local, dtype=float))
        c = float(np.cos(self.phi_anchor_rad))
        s = float(np.sin(self.phi_anchor_rad))
        vx = v[:, 0] * c - v[:, 1] * s
        vy = v[:, 0] * s + v[:, 1] * c
        vz = v[:, 2]
        return np.column_stack((vx, vy, vz))

    @staticmethod
    def tokamak_points_to_cylindrical(XYZ: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert 3D tokamak Cartesian ``(X, Y, Z)`` to cylindrical ``(R, phi, Z)``."""
        pts = np.atleast_2d(np.asarray(XYZ, dtype=float))
        R = np.hypot(pts[:, 0], pts[:, 1])
        phi = np.arctan2(pts[:, 1], pts[:, 0])
        return R, phi, pts[:, 2]

    @staticmethod
    def cylindrical_to_tokamak_vectors(
        b_r: np.ndarray, b_phi: np.ndarray, b_z: np.ndarray, phi: np.ndarray
    ) -> np.ndarray:
        """Convert cylindrical field components ``(BR, Bphi, BZ)`` at azimuth ``phi`` to Cartesian ``(Bx, By, Bz)``."""
        c = np.cos(phi)
        s = np.sin(phi)
        bx = b_r * c - b_phi * s
        by = b_r * s + b_phi * c
        return np.column_stack((bx, by, b_z))


@dataclass
class RayTraceResult:
    """Output of 3D straight-ray or curved tokamak field-line tracing."""

    visible: np.ndarray          # (N,) bool: True if wetted (unshadowed)
    projection: np.ndarray       # (N,) float: max(0, -n . b_down)
    hit_distance_m: np.ndarray   # (N,) float: distance to obstacle [m], np.inf if wetted
    b_mag_T: np.ndarray          # (N,) float: |B| at surface [T] (1.0 for straight-ray unit dir)
    psi_n: Optional[np.ndarray]  # (N,) float or None: normalized poloidal flux at surface
    backend: str                 # "embree", "rtree", or "vtk"
    elapsed_s: float
    sample_traces_m: Optional[np.ndarray] = None  # optional (M, K, 3) trajectories in tokamak Cartesian


class SurfaceOccluder:
    """Accelerated 3D triangle-mesh occluder for straight and curved ray tracing.

    Automatically selects the fastest available BVH backend:
    1. Intel Embree (``trimesh`` + ``embreex``) — fastest, C++ SIMD BVH.
    2. ``trimesh`` + ``rtree`` — pure Python/C spatial index BVH.
    3. VTK ``vtkOBBTree`` (via ``pyvista``/``vtk``) — zero extra dependencies.
    """

    def __init__(self, vertices_m: np.ndarray, triangles: np.ndarray, *, backend: str = "auto"):
        self.vertices_m = np.ascontiguousarray(vertices_m, dtype=np.float64)
        self.triangles = np.ascontiguousarray(triangles, dtype=np.int64)
        if self.vertices_m.ndim != 2 or self.vertices_m.shape[1] != 3:
            raise ValueError("vertices_m must have shape (N, 3)")
        if self.triangles.ndim != 2 or self.triangles.shape[1] != 3 or len(self.triangles) == 0:
            raise ValueError("triangles must be a non-empty (M, 3) integer array")
        if backend not in ("auto", "embree", "rtree", "vtk"):
            raise ValueError("backend must be 'auto', 'embree', 'rtree', or 'vtk'")

        self._intersector = None
        self._obb_tree = None
        self.backend = self._init_backend(backend)

    def _init_backend(self, requested: str) -> str:
        if requested in ("auto", "embree", "rtree"):
            try:
                import trimesh

                mesh = trimesh.Trimesh(vertices=self.vertices_m, faces=self.triangles, process=False)
                if requested in ("auto", "embree"):
                    try:
                        from trimesh.ray.ray_pyembree import RayMeshIntersector as EmbreeIntersector

                        self._intersector = EmbreeIntersector(mesh)
                        return "embree"
                    except Exception:
                        if requested == "embree":
                            raise ImportError(
                                'Embree ray tracing requires embreex: pip install -e ".[accelerate,raytrace]"'
                            )
                from trimesh.ray.ray_triangle import RayMeshIntersector as TriangleIntersector

                self._intersector = TriangleIntersector(mesh)
                return "rtree"
            except ImportError:
                if requested in ("embree", "rtree"):
                    raise

        # Fallback: VTK vtkOBBTree (ships with pyvista / vtk)
        import pyvista as pv
        import vtk

        n = len(self.triangles)
        faces = np.column_stack((np.full(n, 3, dtype=np.int64), self.triangles)).ravel()
        poly = pv.PolyData(self.vertices_m, faces)
        obb = vtk.vtkOBBTree()
        obb.SetDataSet(poly)
        obb.BuildLocator()
        self._obb_tree = obb
        return "vtk"

    @classmethod
    def from_cad_mesh(cls, mesh, *, extra_meshes: Sequence[Tuple[np.ndarray, np.ndarray]] = (), backend: str = "auto") -> "SurfaceOccluder":
        """Build a 3D occluder from all boundary triangles of a :class:`CADMesh` (converted mm -> m)."""
        verts_list = [np.asarray(mesh.points_mm, dtype=np.float64) * 1e-3]
        tris_list = []
        if mesh.triangles:
            tris_list.append(np.vstack([np.asarray(f, dtype=np.int64) for f in mesh.triangles.values()]))
        else:
            raise ValueError("CADMesh contains no boundary triangles")
        offset = len(verts_list[0])
        for ex_v, ex_f in extra_meshes:
            ex_v_arr = np.asarray(ex_v, dtype=np.float64)
            ex_f_arr = np.asarray(ex_f, dtype=np.int64) + offset
            verts_list.append(ex_v_arr)
            tris_list.append(ex_f_arr)
            offset += len(ex_v_arr)
        return cls(np.vstack(verts_list), np.vstack(tris_list), backend=backend)

    @classmethod
    def from_file(cls, path: Union[str, Path], *, scale: float = 1.0, backend: str = "auto") -> "SurfaceOccluder":
        """Load an external 3D CAD surface mesh (``.stl``, ``.obj``, ``.ply``, ``.vtu``) as an occluder."""
        src = Path(path)
        if not src.exists():
            raise FileNotFoundError(f"Occluder mesh not found: {src}")
        import pyvista as pv

        raw = pv.read(str(src))
        if isinstance(raw, pv.MultiBlock):
            raw = raw.combine()
        surf = raw.extract_surface().triangulate()
        if surf.n_cells == 0 or not surf.is_all_triangles:
            raise ValueError(f"Occluder mesh contains no valid surface triangles: {src}")
        verts = np.asarray(surf.points, dtype=np.float64) * float(scale)
        tris = surf.faces.reshape(-1, 4)[:, 1:4].astype(np.int64)
        return cls(verts, tris, backend=backend)

    def combine(self, other: "SurfaceOccluder", *, backend: str = "auto") -> "SurfaceOccluder":
        """Merge two occluders (e.g., local sample + surrounding tokamak divertor tiles)."""
        verts = np.vstack((self.vertices_m, other.vertices_m))
        tris = np.vstack((self.triangles, other.triangles + len(self.vertices_m)))
        return SurfaceOccluder(verts, tris, backend=backend)

    def segment_hits(self, starts_m: np.ndarray, ends_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Test ``N`` finite 3D line segments ``[starts_m[i], ends_m[i]]`` against the occluder.

        Returns ``(hit_mask, hit_distance_m)`` where ``hit_distance_m[i]`` is the
        distance from ``starts_m[i]`` to the closest intersection (``np.inf`` if no hit).
        """
        p0 = np.atleast_2d(np.asarray(starts_m, dtype=np.float64))
        p1 = np.atleast_2d(np.asarray(ends_m, dtype=np.float64))
        n = len(p0)
        hit = np.zeros(n, dtype=bool)
        dist = np.full(n, np.inf, dtype=np.float64)
        if n == 0:
            return hit, dist

        vec = p1 - p0
        seg_len = np.linalg.norm(vec, axis=1)
        valid = seg_len > 1e-15
        if not np.any(valid):
            return hit, dist

        if self._intersector is not None:
            v_idx = np.flatnonzero(valid)
            origins = p0[v_idx]
            dirs = vec[v_idx] / seg_len[v_idx, None]
            locs, ray_ids, _ = self._intersector.intersects_location(
                origins, dirs, multiple_hits=False
            )
            if len(ray_ids):
                d_hit = np.linalg.norm(locs - origins[ray_ids], axis=1)
                within = d_hit <= seg_len[v_idx[ray_ids]]
                if np.any(within):
                    matched = v_idx[ray_ids[within]]
                    hit[matched] = True
                    dist[matched] = d_hit[within]
            return hit, dist

        # VTK vtkOBBTree fallback
        import vtk

        pts_out = vtk.vtkPoints()
        for i in np.flatnonzero(valid):
            pts_out.Reset()
            code = self._obb_tree.IntersectWithLine(p0[i].tolist(), p1[i].tolist(), pts_out, None)
            if code != 0 and pts_out.GetNumberOfPoints() > 0:
                best = np.inf
                for k in range(pts_out.GetNumberOfPoints()):
                    d_k = float(np.linalg.norm(np.array(pts_out.GetPoint(k)) - p0[i]))
                    if d_k < best:
                        best = d_k
                if best <= seg_len[i]:
                    hit[i] = True
                    dist[i] = best
        return hit, dist

    def ray_hits(
        self,
        origins_m: np.ndarray,
        directions: np.ndarray,
        max_distance_m: float = 10.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Cast ``N`` rays from ``origins_m`` along unit ``directions`` up to ``max_distance_m``."""
        o = np.atleast_2d(np.asarray(origins_m, dtype=np.float64))
        d = np.atleast_2d(np.asarray(directions, dtype=np.float64))
        if len(d) == 1 and len(o) > 1:
            d = np.broadcast_to(d, o.shape)
        norms = np.linalg.norm(d, axis=1, keepdims=True)
        d_unit = np.divide(d, norms, out=np.zeros_like(d), where=norms > 1e-15)
        return self.segment_hits(o, o + d_unit * float(max_distance_m))

    def trace_straight(
        self,
        centers_m: np.ndarray,
        normals: np.ndarray,
        incoming_direction: Sequence[float],
        *,
        offset_m: float = 1e-5,
        max_distance_m: float = 5.0,
    ) -> RayTraceResult:
        """Level 1: Exact straight-ray optical shadowing on an arbitrary 3D CAD mesh."""
        t0 = perf_counter()
        c = np.atleast_2d(np.asarray(centers_m, dtype=np.float64))
        n = np.atleast_2d(np.asarray(normals, dtype=np.float64))
        d = np.asarray(incoming_direction, dtype=np.float64)
        d_norm = float(np.linalg.norm(d))
        if d.shape != (3,) or not np.all(np.isfinite(d)) or d_norm == 0.0:
            raise ValueError("incoming_direction must be a finite nonzero 3-vector")
        d_unit = d / d_norm

        proj = np.maximum(0.0, -(n @ d_unit))
        visible = np.zeros(len(c), dtype=bool)
        hit_dist = np.full(len(c), np.inf, dtype=np.float64)
        active = proj > 0.0
        if np.any(active):
            origins = c[active] + n[active] * float(offset_m)
            upstream = -d_unit[None, :]
            hit, dist = self.ray_hits(origins, upstream, max_distance_m=max_distance_m)
            visible[active] = ~hit
            hit_dist[active] = dist

        return RayTraceResult(
            visible=visible,
            projection=proj,
            hit_distance_m=hit_dist,
            b_mag_T=np.ones(len(c), dtype=np.float64),
            psi_n=None,
            backend=self.backend,
            elapsed_s=perf_counter() - t0,
        )


# ---------------------------------------------------------------------------
# Level 2: Curved 3D Tokamak Magnetic Field-Line Tracing (RK4 + BVH)
# ---------------------------------------------------------------------------
class AnalyticTokamakField:
    """Axisymmetric analytic tokamak equilibrium ``(BR, Bphi, BZ, psi_N)`` for offline/synthetic 3D tracing.

    Models a toroidal field ``B_phi = B0 * R0 / R`` plus a simple poloidal field
    derived from a circular/diverted flux function around ``(R_axis, Z_axis)`` or
    a prescribed local grazing angle ``alpha_B_deg`` at the anchor.
    """

    def __init__(
        self,
        R0_m: float = 1.6955,
        B0_T: float = -2.0,
        *,
        alpha_B_deg: float = 2.0,
        br_ratio: float = 0.015,
        R_sep_m: float = 1.47,
        Z_sep_m: float = -1.249,
        psi_scale_m: float = 0.05,
    ):
        self.R0_m = float(R0_m)
        self.B0_T = float(B0_T)
        self.alpha_B_deg = float(alpha_B_deg)
        self.br_ratio = float(br_ratio)
        self.R_sep_m = float(R_sep_m)
        self.Z_sep_m = float(Z_sep_m)
        self.psi_scale_m = float(psi_scale_m)

    def __call__(self, R: np.ndarray, Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        R_arr = np.asarray(R, dtype=float)
        Z_arr = np.asarray(Z, dtype=float)
        b_phi = self.B0_T * self.R0_m / np.maximum(R_arr, 1e-3)
        b_z = -np.abs(b_phi) * np.tan(np.radians(self.alpha_B_deg))
        b_r = np.abs(b_phi) * self.br_ratio
        psi_n = 1.0 + (R_arr - self.R_sep_m) / self.psi_scale_m
        return b_r, b_phi, b_z, psi_n


class EFITFieldAdapter:
    """Vectorized ``(R, Z) -> (BR, Bphi, BZ, psi_N)`` evaluator backed by :class:`EFITFetcher`."""

    def __init__(self, efit_fetcher, time_ms: float):
        from scipy.interpolate import RegularGridInterpolator

        efit_fetcher._ensure_loaded()
        t_idx = efit_fetcher.get_time_index(time_ms)
        psi_slice = efit_fetcher.psirz[t_idx]
        dpsi_dZ, dpsi_dR = np.gradient(psi_slice, efit_fetcher.Z, efit_fetcher.R)

        poloidal_sign = 1.0
        if len(efit_fetcher.cpasma) > t_idx and len(efit_fetcher.ssibry) > t_idx and len(efit_fetcher.ssimag) > t_idx:
            ip = float(efit_fetcher.cpasma[t_idx])
            dpsi_sep = float(efit_fetcher.ssibry[t_idx]) - float(efit_fetcher.ssimag[t_idx])
            if np.isfinite(ip) and ip != 0.0 and np.isfinite(dpsi_sep) and dpsi_sep != 0.0:
                poloidal_sign = float(-np.sign(ip) * np.sign(dpsi_sep))

        self._poloidal_sign = poloidal_sign
        self._f_edge = float(efit_fetcher.edge_f(t_idx))
        self._psi_mag = float(efit_fetcher.ssimag[t_idx]) if len(efit_fetcher.ssimag) > t_idx else 0.0
        self._psi_bry = float(efit_fetcher.ssibry[t_idx]) if len(efit_fetcher.ssibry) > t_idx else 1.0
        self._interp_psi = RegularGridInterpolator((efit_fetcher.Z, efit_fetcher.R), psi_slice, bounds_error=False, fill_value=np.nan)
        self._interp_dr = RegularGridInterpolator((efit_fetcher.Z, efit_fetcher.R), dpsi_dR, bounds_error=False, fill_value=np.nan)
        self._interp_dz = RegularGridInterpolator((efit_fetcher.Z, efit_fetcher.R), dpsi_dZ, bounds_error=False, fill_value=np.nan)

    def __call__(self, R: np.ndarray, Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        R_arr = np.asarray(R, dtype=float)
        Z_arr = np.asarray(Z, dtype=float)
        pts = np.column_stack((Z_arr, R_arr))
        br = self._poloidal_sign * (-self._interp_dz(pts) / np.maximum(R_arr, 1e-6))
        bz = self._poloidal_sign * (self._interp_dr(pts) / np.maximum(R_arr, 1e-6))
        bphi = self._f_edge / np.maximum(R_arr, 1e-6)
        denom = self._psi_bry - self._psi_mag
        psi_val = self._interp_psi(pts)
        psi_n = (psi_val - self._psi_mag) / denom if abs(denom) > 1e-12 else np.full_like(R_arr, np.nan)
        return br, bphi, bz, psi_n


def trace_efit_field_lines(
    occluder_tokamak: SurfaceOccluder,
    centers_local_m: np.ndarray,
    normals_local: np.ndarray,
    field_fn: Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    frame: TokamakFrame = TokamakFrame(),
    step_m: float = 0.005,
    max_length_m: float = 0.5,
    offset_m: float = 1e-5,
    vessel_z_clear_m: Optional[float] = None,
    record_traces: int = 0,
) -> RayTraceResult:
    """Level 2: Vectorized 3D RK4 curved magnetic field-line tracing against a tokamak CAD occluder.

    Parameters
    ----------
    occluder_tokamak : SurfaceOccluder
        3D triangle occluder whose vertices are in **tokamak Cartesian** ``(X, Y, Z)`` [m]
        (sample CAD transformed via ``frame.local_to_tokamak_points`` plus any optional
        surrounding divertor/wall tiles).
    centers_local_m, normals_local : ndarray, shape (N, 3)
        Heated face centroids [m] and outward unit normals in the local sample CAD frame.
    field_fn : callable
        Maps ``(R, Z) -> (BR, Bphi, BZ, psi_N)`` in tesla and normalized poloidal flux.
    frame : TokamakFrame
        Placement of the local sample CAD in the 3D tokamak.
    step_m : float
        RK4 integration step size along the field line [m] (default 5 mm).
    max_length_m : float
        Maximum upstream field-line trace distance [m] before declaring a face wetted.
    offset_m : float
        Small normal offset [m] to prevent false self-intersection at launch.
    vessel_z_clear_m : float, optional
        If set, rays rising above this tokamak ``Z`` [m] are declared wetted early.
    record_traces : int
        If > 0, record up to ``record_traces`` sample 3D field-line trajectories for plotting.
    """
    if step_m <= 0 or max_length_m <= 0:
        raise ValueError("step_m and max_length_m must be positive")
    t0 = perf_counter()

    pts_tok = frame.local_to_tokamak_points(centers_local_m)
    n_tok = frame.local_to_tokamak_vectors(normals_local)
    n_tok /= np.maximum(np.linalg.norm(n_tok, axis=1, keepdims=True), 1e-15)

    R0, phi0, Z0 = frame.tokamak_points_to_cylindrical(pts_tok)
    br0, bphi0, bz0, psi0 = field_fn(R0, Z0)
    b_mag0 = np.sqrt(br0**2 + bphi0**2 + bz0**2)

    # Power flows downward along the field line (BZ < 0 -> b_down = -sign(BZ)*B; upstream = -b_down).
    down_sign = np.where(bz0 > 0.0, -1.0, 1.0)
    b_down_tok = frame.cylindrical_to_tokamak_vectors(
        down_sign * br0, down_sign * bphi0, down_sign * bz0, phi0
    )
    b_down_unit = np.divide(b_down_tok, b_mag0[:, None], out=np.zeros_like(b_down_tok), where=b_mag0[:, None] > 1e-15)

    proj = np.maximum(0.0, -np.einsum("ij,ij->i", n_tok, b_down_unit))
    valid_field = np.isfinite(b_mag0) & (b_mag0 > 0.0) & np.isfinite(bz0) & (bz0 != 0.0)
    active_idx = np.flatnonzero((proj > 0.0) & valid_field)

    n_faces = len(pts_tok)
    visible = np.zeros(n_faces, dtype=bool)
    hit_dist = np.full(n_faces, np.inf, dtype=np.float64)

    def _upstream_unit(xyz: np.ndarray, sign_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        r_c, phi_c, z_c = frame.tokamak_points_to_cylindrical(xyz)
        br, bphi, bz, _ = field_fn(r_c, z_c)
        bm = np.sqrt(br**2 + bphi**2 + bz**2)
        ok = np.isfinite(bm) & (bm > 1e-12)
        # Upstream direction is opposite to downward power flow: -sign_arr * B / |B|
        s_up = -sign_arr
        vec = frame.cylindrical_to_tokamak_vectors(s_up * br, s_up * bphi, s_up * bz, phi_c)
        unit = np.divide(vec, bm[:, None], out=np.zeros_like(vec), where=ok[:, None])
        return unit, ok

    n_steps = max(1, int(np.ceil(max_length_m / step_m)))
    ds = float(max_length_m) / n_steps

    traces_out = None
    trace_map = {}
    if record_traces > 0 and len(active_idx) > 0:
        pick = active_idx[:: max(1, len(active_idx) // int(record_traces))][: int(record_traces)]
        traces_out = np.full((len(pick), n_steps + 1, 3), np.nan, dtype=np.float64)
        for ti, fi in enumerate(pick):
            trace_map[int(fi)] = ti
            traces_out[ti, 0] = pts_tok[fi]

    if len(active_idx):
        alive = active_idx.copy()
        pos = pts_tok[alive] + n_tok[alive] * float(offset_m)
        signs = down_sign[alive].copy()
        traveled = np.zeros(len(alive), dtype=np.float64)

        for step_k in range(1, n_steps + 1):
            if not len(alive):
                break
            k1, ok1 = _upstream_unit(pos, signs)
            k2, ok2 = _upstream_unit(pos + 0.5 * ds * k1, signs)
            k3, ok3 = _upstream_unit(pos + 0.5 * ds * k2, signs)
            k4, ok4 = _upstream_unit(pos + ds * k3, signs)
            ok = ok1 & ok2 & ok3 & ok4

            # Rays leaving the EFIT grid are treated as having cleared the divertor (wetted).
            if not np.all(ok):
                visible[alive[~ok]] = True
                alive = alive[ok]
                pos = pos[ok]
                signs = signs[ok]
                traveled = traveled[ok]
                k1, k2, k3, k4 = k1[ok], k2[ok], k3[ok], k4[ok]
                if not len(alive):
                    break

            next_pos = pos + (ds / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            seg_hit, seg_d = occluder_tokamak.segment_hits(pos, next_pos)

            if np.any(seg_hit):
                hit_faces = alive[seg_hit]
                visible[hit_faces] = False
                hit_dist[hit_faces] = traveled[seg_hit] + seg_d[seg_hit]

            keep = ~seg_hit
            alive = alive[keep]
            pos = next_pos[keep]
            signs = signs[keep]
            traveled = traveled[keep] + ds

            if traces_out is not None and len(alive):
                for fi, p_cur in zip(alive, pos):
                    ti = trace_map.get(int(fi))
                    if ti is not None:
                        traces_out[ti, step_k] = p_cur

            if vessel_z_clear_m is not None and len(alive):
                cleared = pos[:, 2] >= float(vessel_z_clear_m)
                if np.any(cleared):
                    visible[alive[cleared]] = True
                    alive = alive[~cleared]
                    pos = pos[~cleared]
                    signs = signs[~cleared]
                    traveled = traveled[~cleared]

        # Any surviving ray reached max_length_m without hitting an obstacle -> wetted!
        if len(alive):
            visible[alive] = True

    return RayTraceResult(
        visible=visible,
        projection=proj,
        hit_distance_m=hit_dist,
        b_mag_T=b_mag0,
        psi_n=psi0,
        backend=occluder_tokamak.backend,
        elapsed_s=perf_counter() - t0,
        sample_traces_m=traces_out,
    )
