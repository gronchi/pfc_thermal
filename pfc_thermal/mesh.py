"""Physical sample specification and structured 3D finite-volume mesh.

Separates pure physical sample dimensions (:class:`SampleSpec`, in millimeters)
from finite-volume discretization (:class:`StructuredMesh`, in SI meters).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
from scipy.integrate import quad


@dataclass
class SampleSpec:
    """Pure physical geometry of a single plasma-facing sample (millimeters).

    Unlike :class:`~pfc_thermal.geometry.SampleGeometry`, ``SampleSpec`` carries
    no discretization counts (``nx``, ``ny``, ``nz``) so the same physical sample
    can be meshed at multiple resolutions or passed to different solver backends.
    """

    cross_section: Literal["circular", "square"] = "circular"
    thickness_mm: float = 5.0
    diameter_mm: float = 25.4
    width_mm: Optional[float] = None
    length_mm: Optional[float] = None
    toroidal_tilt_deg: float = 0.0
    bevel_type: Literal["uniform", "rooftop", "flat"] = "uniform"

    def __post_init__(self):
        self.cross_section = self.cross_section.lower().strip()
        if self.cross_section in ("rectangular", "rectangle"):
            self.cross_section = "square"
        if self.cross_section not in ("circular", "square"):
            raise ValueError(
                f"cross_section must be 'circular' or 'square'/'rectangular', got '{self.cross_section}'"
            )

        if self.cross_section == "square":
            if self.width_mm is None:
                self.width_mm = self.diameter_mm
            if self.length_mm is None:
                self.length_mm = self.width_mm
        else:
            self.width_mm = self.diameter_mm
            self.length_mm = self.diameter_mm

        if self.bevel_type == "flat":
            self.toroidal_tilt_deg = 0.0
        if self.bevel_type not in ("flat", "uniform", "rooftop"):
            raise ValueError("bevel_type must be flat, uniform, or rooftop")
        if any(
            not np.isfinite(v) or v <= 0
            for v in (self.width_mm, self.length_mm, self.thickness_mm)
        ):
            raise ValueError("Sample dimensions must be finite and positive")

        self.thickness = float(self.thickness_mm) * 1e-3
        self.diameter = float(self.diameter_mm) * 1e-3
        self.width = float(self.width_mm) * 1e-3
        self.length = float(self.length_mm) * 1e-3

    def mesh(self, nx: int = 41, ny: int = 41, nz: int = 30) -> "StructuredMesh":
        """Build a :class:`StructuredMesh` discretizing this sample specification."""
        return StructuredMesh.from_sample(self, nx=nx, ny=ny, nz=nz)


class StructuredMesh:
    """Structured 3D finite-volume mesh for a :class:`SampleSpec` (SI meters internally).

    Provides exact circular cut-cell areas, centroids, face apertures, boundary
    arc lengths, and top-surface tilt/normal fields consumed by
    :class:`~pfc_thermal.solver_3d.Solver3D` and :class:`~pfc_thermal.solver_1d.Solver1D`.
    """

    def __init__(self, spec: SampleSpec, nx: int = 41, ny: int = 41, nz: int = 30):
        if not isinstance(spec, SampleSpec):
            raise TypeError(f"spec must be a SampleSpec, got {type(spec).__name__}")
        if any(not isinstance(n, (int, np.integer)) or n < 1 for n in (nx, ny, nz)):
            raise ValueError("Grid counts must be positive integers")

        self.spec = spec
        self.nx = int(nx)
        self.ny = int(ny)
        self.nz = int(nz)

        # Mirror physical dimensions for direct compatibility with solvers & plotting.
        self.cross_section = spec.cross_section
        self.thickness_mm = spec.thickness_mm
        self.diameter_mm = spec.diameter_mm
        self.width_mm = spec.width_mm
        self.length_mm = spec.length_mm
        self.toroidal_tilt_deg = spec.toroidal_tilt_deg
        self.bevel_type = spec.bevel_type
        self.thickness = spec.thickness
        self.diameter = spec.diameter
        self.width = spec.width
        self.length = spec.length

        self._build_grid()

    @classmethod
    def from_sample(
        cls, spec: SampleSpec, nx: int = 41, ny: int = 41, nz: int = 30
    ) -> "StructuredMesh":
        """Construct a structured finite-volume mesh from a :class:`SampleSpec`."""
        return cls(spec=spec, nx=nx, ny=ny, nz=nz)

    def _build_grid(self):
        """Construct cell centers, cell faces, spacing, and active cell mask."""
        self.x_min, self.x_max = -self.width / 2.0, self.width / 2.0
        self.y_min, self.y_max = -self.length / 2.0, self.length / 2.0
        self.z_min, self.z_max = 0.0, self.thickness

        self.dx = self.width / self.nx
        self.dy = self.length / self.ny
        self.dz = self.thickness / self.nz

        self.x = np.linspace(self.x_min + self.dx / 2.0, self.x_max - self.dx / 2.0, self.nx)
        self.y = np.linspace(self.y_min + self.dy / 2.0, self.y_max - self.dy / 2.0, self.ny)
        self.z = np.linspace(self.z_min + self.dz / 2.0, self.z_max - self.dz / 2.0, self.nz)

        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="ij")

        self.x_faces = np.linspace(self.x_min, self.x_max, self.nx + 1)
        self.y_faces = np.linspace(self.y_min, self.y_max, self.ny + 1)
        self.cell_area = np.full((self.nx, self.ny), self.dx * self.dy)
        self.centroid_x, self.centroid_y = self.X.copy(), self.Y.copy()
        self.x_face_length = np.full((self.nx + 1, self.ny), self.dy)
        self.y_face_length = np.full((self.nx, self.ny + 1), self.dx)
        self.side_segments = []
        if self.cross_section == "circular":
            self._circle_metrics()
        else:
            for i in range(self.nx):
                self.side_segments.extend([(i, 0, self.dx, self.dy / 2),
                                           (i, self.ny - 1, self.dx, self.dy / 2)])
            for j in range(self.ny):
                self.side_segments.extend([(0, j, self.dy, self.dx / 2),
                                           (self.nx - 1, j, self.dy, self.dx / 2)])
        self.mask_2d = self.cell_area > 0
        self.volume_fraction = self.cell_area / (self.dx * self.dy)

        self.mask_3d = np.repeat(self.mask_2d[:, :, np.newaxis], self.nz, axis=2)

        self.dV = self.dx * self.dy * self.dz
        self.active_cell_count = int(np.sum(self.mask_3d))
        self.cell_volumes = np.repeat((self.cell_area * self.dz)[..., None], self.nz, axis=2)
        self.top_area = float(np.sum(self.cell_area))
        self.total_volume = self.top_area * self.thickness

        self._compute_surface_normals()

    def _circle_metrics(self):
        """Circle/rectangle intersection areas, centroids, apertures and true arcs."""
        r = self.diameter / 2
        xf, yf = self.x_faces / r, self.y_faces / r
        for i, (a, b) in enumerate(zip(xf[:-1], xf[1:])):
            for j, (c, d) in enumerate(zip(yf[:-1], yf[1:])):
                near_x = 0.0 if a <= 0 <= b else min(abs(a), abs(b))
                near_y = 0.0 if c <= 0 <= d else min(abs(c), abs(d))
                if near_x**2 + near_y**2 >= 1.0:
                    self.cell_area[i, j] = 0.0
                    continue
                if max(a * a, b * b) + max(c * c, d * d) <= 1.0:
                    continue
                points = []
                for y in (c, d):
                    if abs(y) < 1:
                        root = np.sqrt(1 - y * y)
                        points.extend(x for x in (-root, root) if a < x < b)

                def bounds(x):
                    root = np.sqrt(max(0.0, 1 - x * x))
                    low, high = max(c, -root), min(d, root)
                    return low, max(low, high)

                def integrate(f):
                    return quad(f, a, b, points=sorted(set(points)),
                                epsabs=1e-13, epsrel=1e-11)[0]

                area = integrate(lambda x: bounds(x)[1] - bounds(x)[0])
                self.cell_area[i, j] = area * r * r
                self.centroid_x[i, j] = r * integrate(
                    lambda x: x * (bounds(x)[1] - bounds(x)[0])) / area
                self.centroid_y[i, j] = r * integrate(
                    lambda x: (bounds(x)[1]**2 - bounds(x)[0]**2) / 2) / area

        for i, x in enumerate(xf):
            root = np.sqrt(max(0.0, 1 - x * x))
            self.x_face_length[i, :] = r * np.maximum(
                0.0, np.minimum(yf[1:], root) - np.maximum(yf[:-1], -root))
        for j, y in enumerate(yf):
            root = np.sqrt(max(0.0, 1 - y * y))
            self.y_face_length[:, j] = r * np.maximum(
                0.0, np.minimum(xf[1:], root) - np.maximum(xf[:-1], -root))

        angles = [0.0, 2 * np.pi]
        for x in xf[1:-1]:
            angle = np.arccos(np.clip(x, -1, 1))
            angles.extend([angle, 2 * np.pi - angle])
        for y in yf[1:-1]:
            angle = np.arcsin(np.clip(y, -1, 1))
            angles.extend([angle % (2 * np.pi), (np.pi - angle) % (2 * np.pi)])
        angles = np.unique(angles)
        for a, b in zip(angles[:-1], angles[1:]):
            if b - a < 1e-13:
                continue
            theta = (a + b) / 2
            x, y = r * np.cos(theta), r * np.sin(theta)
            i = int(np.clip(np.searchsorted(self.x_faces, x) - 1, 0, self.nx - 1))
            j = int(np.clip(np.searchsorted(self.y_faces, y) - 1, 0, self.ny - 1))
            distance = r - self.centroid_x[i, j] * np.cos(theta) - self.centroid_y[i, j] * np.sin(theta)
            self.side_segments.append((i, j, r * (b - a), distance))

    def _compute_surface_normals(self):
        """Compute local tilt angle and surface unit normal vectors on the top surface."""
        self.local_tilt_deg = np.zeros_like(self.X)
        y_low, y_high = self.y_faces[:-1], self.y_faces[1:]
        front = np.clip(-y_low / (y_high - y_low), 0.0, 1.0)
        self.rooftop_front_fraction = np.broadcast_to(front, self.X.shape).copy()

        if self.bevel_type == "rooftop":
            self.local_tilt_deg[:] = self.toroidal_tilt_deg * (2 * self.rooftop_front_fraction - 1)
        elif self.bevel_type == "flat":
            self.local_tilt_deg[:] = 0.0
        else:
            self.local_tilt_deg[:] = self.toroidal_tilt_deg

        tilt_rad = np.radians(self.local_tilt_deg)
        self.normal_x = np.zeros_like(self.X)
        self.normal_y = -np.sin(tilt_rad)
        self.normal_z = -np.cos(tilt_rad)

    def summary(self) -> str:
        """Formatted summary of the sample geometry and structured mesh."""
        shape_info = (
            f"Circular (Diameter: {self.diameter*1e3:.2f} mm)"
            if self.cross_section == "circular"
            else f"Square (Width: {self.width*1e3:.2f} mm, Length: {self.length*1e3:.2f} mm)"
        )
        return (
            f"Sample Geometry:\n"
            f"  Cross-section: {shape_info}\n"
            f"  Thickness (depth): {self.thickness*1e3:.2f} mm\n"
            f"  Toroidal tilt: {self.toroidal_tilt_deg:.2f}° (Bevel: {self.bevel_type})\n"
            f"  Grid resolution: {self.nx} x {self.ny} x {self.nz} (dx={self.dx*1e3:.2f} mm, dy={self.dy*1e3:.2f} mm, dz={self.dz*1e3:.2f} mm)\n"
            f"  Active cells: {self.active_cell_count} ({np.sum(self.mask_2d)} top surface cells)\n"
            f"  Top surface area: {self.top_area*1e4:.2f} cm²\n"
            f"  Total volume: {self.total_volume*1e6:.2f} cm³"
        )
