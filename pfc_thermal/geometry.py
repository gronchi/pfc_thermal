"""
Sample geometry module for tokamak divertor materials (DiMES).

Supports:
- Square and circular cross-sections
- Always centered at (x, y) = (0, 0)
- Toroidal tilt angles (uniform or rooftop bevel)
- Structured 3D finite-volume discretization with active cell masking
"""

from dataclasses import dataclass
from typing import Literal, Optional
import numpy as np
from scipy.integrate import quad


@dataclass
class SampleGeometry:
    """
    3D geometric representation and discretization of a DiMES material sample.

    User-facing geometry dimensions are in millimeters (``*_mm``). Internal
    finite-volume grid coordinates (``x``, ``y``, ``z``, ``dx``, ``dy``, ``dz``,
    ``cell_area``, ``cell_volumes``) are stored in SI meters for the physics
    solvers.
    """
    cross_section: Literal["circular", "square"] = "circular"
    thickness_mm: float = 5.0   # 5 mm
    diameter_mm: float = 25.4   # 25.4 mm (1 inch standard DiMES button)
    width_mm: Optional[float] = None   # Radial dimension [mm] (for square)
    length_mm: Optional[float] = None  # Toroidal dimension [mm] (for square)
    toroidal_tilt_deg: float = 0.0     # Toroidal tilt angle [degrees]
    bevel_type: Literal["uniform", "rooftop", "flat"] = "uniform"
    nx: int = 41
    ny: int = 41
    nz: int = 30

    def __post_init__(self):
        self.cross_section = self.cross_section.lower().strip()
        if self.cross_section in ("rectangular", "rectangle"):
            self.cross_section = "square"
        if self.cross_section not in ("circular", "square"):
            raise ValueError(f"cross_section must be 'circular' or 'square'/'rectangular', got '{self.cross_section}'")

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
        if any(not np.isfinite(v) or v <= 0 for v in
               (self.width_mm, self.length_mm, self.thickness_mm)):
            raise ValueError("Sample dimensions must be finite and positive")
        if any(not isinstance(n, (int, np.integer)) or n < 1
               for n in (self.nx, self.ny, self.nz)):
            raise ValueError("Grid counts must be positive integers")

        # SI-meter equivalents for internal physics & finite-volume discretization
        self.thickness = float(self.thickness_mm) * 1e-3
        self.diameter = float(self.diameter_mm) * 1e-3
        self.width = float(self.width_mm) * 1e-3
        self.length = float(self.length_mm) * 1e-3

        # Build coordinate grids (SI meters)
        self._build_grid()

    def _build_grid(self):
        """Construct cell centers, cell faces, spacing, and active cell mask."""
        # Domain bounds centered at (0, 0)
        self.x_min, self.x_max = -self.width / 2.0, self.width / 2.0
        self.y_min, self.y_max = -self.length / 2.0, self.length / 2.0
        self.z_min, self.z_max = 0.0, self.thickness

        # Cell spacings
        self.dx = self.width / self.nx
        self.dy = self.length / self.ny
        self.dz = self.thickness / self.nz

        # 1D cell centers
        self.x = np.linspace(self.x_min + self.dx / 2.0, self.x_max - self.dx / 2.0, self.nx)
        self.y = np.linspace(self.y_min + self.dy / 2.0, self.y_max - self.dy / 2.0, self.ny)
        self.z = np.linspace(self.z_min + self.dz / 2.0, self.z_max - self.dz / 2.0, self.nz)

        # 2D Meshgrids
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="ij")

        self.x_faces = np.linspace(self.x_min, self.x_max, self.nx + 1)
        self.y_faces = np.linspace(self.y_min, self.y_max, self.ny + 1)
        self.cell_area = np.full((self.nx, self.ny), self.dx * self.dy)
        self.centroid_x, self.centroid_y = self.X.copy(), self.Y.copy()
        self.x_face_length = np.full((self.nx + 1, self.ny), self.dy)
        self.y_face_length = np.full((self.nx, self.ny + 1), self.dx)
        # (i, j, boundary length, center-to-boundary normal distance)
        self.side_segments = []
        if self.cross_section == "circular":
            self._circle_metrics()
        else:
            for i in range(self.nx):
                self.side_segments.extend([(i, 0, self.dx, self.dy/2),
                                           (i, self.ny-1, self.dx, self.dy/2)])
            for j in range(self.ny):
                self.side_segments.extend([(0, j, self.dy, self.dx/2),
                                           (self.nx-1, j, self.dy, self.dx/2)])
        self.mask_2d = self.cell_area > 0
        self.volume_fraction = self.cell_area / (self.dx*self.dy)

        # 3D active mask
        self.mask_3d = np.repeat(self.mask_2d[:, :, np.newaxis], self.nz, axis=2)

        # Compute cell areas and volumes
        self.dV = self.dx * self.dy * self.dz
        self.active_cell_count = int(np.sum(self.mask_3d))
        self.cell_volumes = np.repeat((self.cell_area*self.dz)[..., None], self.nz, axis=2)
        self.top_area = float(np.sum(self.cell_area))
        self.total_volume = self.top_area * self.thickness

        # Compute local surface normal and tilt angle map on top surface
        self._compute_surface_normals()

    def _circle_metrics(self):
        """Circle/rectangle intersection areas, centroids, apertures and true arcs.

        Integration uses radius-normalized coordinates and splits at circle/grid
        crossings. Conductance uses a two-point centroid approximation on cut cells.
        """
        r = self.diameter / 2
        xf, yf = self.x_faces/r, self.y_faces/r
        for i, (a, b) in enumerate(zip(xf[:-1], xf[1:])):
            for j, (c, d) in enumerate(zip(yf[:-1], yf[1:])):
                near_x = 0. if a <= 0 <= b else min(abs(a), abs(b))
                near_y = 0. if c <= 0 <= d else min(abs(c), abs(d))
                if near_x**2 + near_y**2 >= 1.:
                    self.cell_area[i, j] = 0.
                    continue
                if max(a*a, b*b) + max(c*c, d*d) <= 1.:
                    continue
                points = []
                for y in (c, d):
                    if abs(y) < 1:
                        root = np.sqrt(1-y*y)
                        points.extend(x for x in (-root, root) if a < x < b)

                def bounds(x):
                    root = np.sqrt(max(0., 1-x*x))
                    low, high = max(c, -root), min(d, root)
                    return low, max(low, high)

                def integrate(f):
                    return quad(f, a, b, points=sorted(set(points)),
                                epsabs=1e-13, epsrel=1e-11)[0]

                area = integrate(lambda x: bounds(x)[1]-bounds(x)[0])
                self.cell_area[i, j] = area*r*r
                self.centroid_x[i, j] = r*integrate(
                    lambda x: x*(bounds(x)[1]-bounds(x)[0]))/area
                self.centroid_y[i, j] = r*integrate(
                    lambda x: (bounds(x)[1]**2-bounds(x)[0]**2)/2)/area

        for i, x in enumerate(xf):
            root = np.sqrt(max(0., 1-x*x))
            self.x_face_length[i, :] = r*np.maximum(
                0., np.minimum(yf[1:], root)-np.maximum(yf[:-1], -root))
        for j, y in enumerate(yf):
            root = np.sqrt(max(0., 1-y*y))
            self.y_face_length[:, j] = r*np.maximum(
                0., np.minimum(xf[1:], root)-np.maximum(xf[:-1], -root))

        angles = [0., 2*np.pi]
        for x in xf[1:-1]:
            angle = np.arccos(np.clip(x, -1, 1))
            angles.extend([angle, 2*np.pi-angle])
        for y in yf[1:-1]:
            angle = np.arcsin(np.clip(y, -1, 1))
            angles.extend([angle % (2*np.pi), (np.pi-angle) % (2*np.pi)])
        angles = np.unique(angles)
        for a, b in zip(angles[:-1], angles[1:]):
            if b-a < 1e-13:
                continue
            theta = (a+b)/2
            x, y = r*np.cos(theta), r*np.sin(theta)
            i = int(np.clip(np.searchsorted(self.x_faces, x)-1, 0, self.nx-1))
            j = int(np.clip(np.searchsorted(self.y_faces, y)-1, 0, self.ny-1))
            distance = r-self.centroid_x[i, j]*np.cos(theta)-self.centroid_y[i, j]*np.sin(theta)
            self.side_segments.append((i, j, r*(b-a), distance))

    def _compute_surface_normals(self):
        """
        Compute local tilt angle and surface unit normal vectors n = (nx, ny, nz) on the top surface.
        For a flat horizontal surface, n = (0, 0, -1) pointing into the plasma / toward -z.

        For a rooftop, rooftop_front_fraction is the area fraction of each cell on the
        y<0 (positive-tilt) side of the ridge. It is 0 or 1 except in a row straddling
        y=0 (odd ny), where cut and full cells are symmetric about y=0. Loads use this
        fraction; local_tilt_deg reports the area-mean tilt.
        """
        self.local_tilt_deg = np.zeros_like(self.X)
        y_low, y_high = self.y_faces[:-1], self.y_faces[1:]
        front = np.clip(-y_low/(y_high-y_low), 0., 1.)
        self.rooftop_front_fraction = np.broadcast_to(front, self.X.shape).copy()

        if self.bevel_type == "rooftop":
            # Rooftop: positive tilt for y < 0, negative tilt for y > 0
            self.local_tilt_deg[:] = self.toroidal_tilt_deg*(2*self.rooftop_front_fraction-1)
        elif self.bevel_type == "flat":
            self.local_tilt_deg[:] = 0.0
        else:  # uniform
            self.local_tilt_deg[:] = self.toroidal_tilt_deg

        # Surface unit normal vector components n(x, y) pointing outward from top surface (toward plasma)
        # Tilting around x-axis (radial): normal tilts in y-z plane
        tilt_rad = np.radians(self.local_tilt_deg)
        # Outward unit normal: z component is -cos(tilt) (pointing upward in -z direction),
        # y component is -sin(tilt)
        self.normal_x = np.zeros_like(self.X)
        self.normal_y = -np.sin(tilt_rad)
        self.normal_z = -np.cos(tilt_rad)

    def summary(self) -> str:
        """Formatted summary of the sample geometry."""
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
