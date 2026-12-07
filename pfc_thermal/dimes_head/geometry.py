"""One-button DiMES geometry and straight-field optical shadowing (SI units).

Height is positive out of the holder, unlike the legacy depth coordinate.
The inclined face rises along +y; incoming power travels along +y and down.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class DiMESHeadGeometry:
    """One-button DiMES head geometry.

    All user-facing geometry dimensions are in millimeters (``*_mm``).
    Read-only SI-meter properties (``head_diameter``, ``sample_diameter``, ...)
    are exposed for physics and solver calculations.
    """
    head_diameter_mm: float = 50.0
    head_depth_mm: float = 10.0
    sample_diameter_mm: float = 6.0
    sample_depth_mm: float = 6.0  # below the graphite surface, excluding protrusion
    tilt_deg: float = 15.0
    protrusion_mm: float = 1.19
    sample_x_mm: float = 0.0
    sample_y_mm: float = 0.0
    sample_body_diameter_mm: float = 8.0
    lip_depth_mm: float = 1.5
    ramp_sign: int = 1  # +1 rises along +y (faces -y); -1 rises along -y (faces +y)

    def __post_init__(self):
        values = tuple(vars(self).values())
        if not all(np.isfinite(v) for v in values):
            raise ValueError("Geometry values must be finite")
        if self.ramp_sign not in (-1, 1):
            raise ValueError("ramp_sign must be +1 or -1")
        if min(self.head_diameter_mm, self.head_depth_mm, self.sample_diameter_mm,
               self.sample_depth_mm) <= 0 or self.protrusion_mm < 0:
            raise ValueError("Dimensions must be positive; protrusion nonnegative")
        if not 0 <= self.tilt_deg < 80:
            raise ValueError("tilt_deg must lie in [0, 80)")
        if self.sample_depth_mm > self.head_depth_mm:
            raise ValueError("Sample depth cannot exceed head depth")
        if self.sample_body_diameter_mm < self.sample_diameter_mm:
            raise ValueError("Sample body diameter must be at least the exposed diameter")
        if not 0 < self.lip_depth_mm < self.sample_depth_mm:
            raise ValueError("Lip depth must be positive and less than sample depth")
        if np.hypot(self.sample_x_mm, self.sample_y_mm) + self.sample_body_diameter_mm / 2 >= self.head_diameter_mm / 2:
            raise ValueError("Sample must fit strictly inside the head")

    # SI-meter properties for physics & solver kernels
    @property
    def head_diameter(self) -> float:
        return self.head_diameter_mm * 1e-3

    @property
    def head_depth(self) -> float:
        return self.head_depth_mm * 1e-3

    @property
    def sample_diameter(self) -> float:
        return self.sample_diameter_mm * 1e-3

    @property
    def sample_depth(self) -> float:
        return self.sample_depth_mm * 1e-3

    @property
    def protrusion(self) -> float:
        return self.protrusion_mm * 1e-3

    @property
    def sample_x(self) -> float:
        return self.sample_x_mm * 1e-3

    @property
    def sample_y(self) -> float:
        return self.sample_y_mm * 1e-3

    @property
    def sample_body_diameter(self) -> float:
        return self.sample_body_diameter_mm * 1e-3

    @property
    def lip_depth(self) -> float:
        return self.lip_depth_mm * 1e-3

    def sample_mask(self, x, y):
        return (np.asarray(x)-self.sample_x)**2 + (np.asarray(y)-self.sample_y)**2 < (self.sample_diameter/2)**2

    def body_mask(self, x, y):
        """Footprint of the wider buried body and rear face."""
        return (np.asarray(x)-self.sample_x)**2 + (np.asarray(y)-self.sample_y)**2 < (self.sample_body_diameter/2)**2

    @property
    def sample_body_depth(self):
        """Depth below the retaining lip; 4.5 mm for the default 6 mm sample."""
        return self.sample_depth-self.lip_depth

    @property
    def lip_contact_area(self):
        """Analytic annular shoulder area [m²], excluding mesh approximations."""
        return np.pi*(self.sample_body_diameter**2-self.sample_diameter**2)/4

    @property
    def sample_volume(self):
        """Analytic stepped-body volume plus circular capped-ramp integral [m³]."""
        from scipy.integrate import quad
        r = self.sample_diameter/2
        slope = np.tan(np.radians(self.tilt_deg))
        split = -r+self.protrusion/slope if slope else r
        points = [split] if -r < split < r else None
        ramp = quad(lambda y: 2*np.sqrt(max(0., r*r-y*y))*min((y+r)*slope, self.protrusion),
                     -r, r, points=points, epsabs=1e-18)[0]
        return (np.pi*r*r*self.lip_depth
                +np.pi*(self.sample_body_diameter/2)**2*self.sample_body_depth+ramp)

    def sample_solid_mask(self, x, y, height):
        """Stepped solid: neck through the lip, wider body beneath it."""
        height = np.asarray(height)
        top, _ = self.height_and_slope(x, y)
        radius_mask = np.where(height < -self.lip_depth,
                               self.body_mask(x, y), self.sample_mask(x, y))
        return radius_mask & (height >= -self.sample_depth) & (height <= top)

    def height_and_slope(self, x, y):
        x, y = np.broadcast_arrays(x, y)
        tan_t = np.tan(np.radians(self.tilt_deg))
        ramp = (self.ramp_sign * (y - self.sample_y) + self.sample_diameter / 2) * tan_t
        inside = self.sample_mask(x, y)
        height = np.where(inside, np.clip(ramp, 0, self.protrusion), 0.)
        slope = np.where(inside & (ramp > 0) & (ramp < self.protrusion),
                         self.ramp_sign * tan_t, 0.)
        return height, slope

    def visible(self, x, y, z, alpha_deg):
        """Exact ray/height-field visibility, including the cylindrical leading edge.

        Trace upstream (-y, +height). A piecewise planar capped ramp can only
        obstruct at its footprint endpoints or at the ramp/cap junction.
        The graphite plane extends beyond the plotted head.
        """
        if not np.isfinite(alpha_deg) or not 0 < alpha_deg < 90:
            raise ValueError("alpha_deg must lie strictly between 0 and 90")
        x, y, z = np.broadcast_arrays(x, y, z)
        dx = x-self.sample_x
        half_chord = np.sqrt(np.maximum((self.sample_diameter/2)**2-dx**2, 0))
        lo, hi = self.sample_y-half_chord, np.minimum(y, self.sample_y+half_chord)
        valid = (np.abs(dx) < self.sample_diameter/2) & (lo <= hi)
        slope = np.tan(np.radians(self.tilt_deg))
        if slope:
            junction = self.sample_y + self.ramp_sign * (self.protrusion / slope - self.sample_diameter / 2)
        else:
            junction = self.sample_y - self.ramp_sign * self.sample_diameter / 2
        blocked = z < -1e-12
        for yy in (lo, hi, np.clip(junction, lo, np.maximum(lo, hi))):
            obstruction = np.clip(
                (self.ramp_sign * (yy - self.sample_y) + self.sample_diameter / 2) * slope,
                0.0,
                self.protrusion,
            )
            ray_height = z+(y-yy)*np.tan(np.radians(alpha_deg))
            blocked = blocked | (valid & (obstruction > ray_height+1e-12))
        return ~blocked

    @staticmethod
    def incoming_direction(direction):
        """Normalize a straight power-travel direction in (radial, toroidal, up)."""
        d = np.asarray(direction, dtype=float)
        if d.shape != (3,) or not np.all(np.isfinite(d)) or np.linalg.norm(d) == 0:
            raise ValueError("field_direction must be a finite nonzero 3-vector")
        d = d/np.linalg.norm(d)
        if d[2] >= 0:
            raise ValueError("field_direction must point toward the head (negative height)")
        return d

    def visible_along(self, x, y, z, direction):
        """Exact capped-ramp shadow for a general downward straight ray.

        Test the cylinder chord endpoints and ramp/cap junction upstream.
        On each intervening segment both the ray and top are linear.
        """
        d = self.incoming_direction(direction)
        x, y, z = np.broadcast_arrays(x, y, z)
        ox, oy = x-self.sample_x, y-self.sample_y
        a = d[0]**2+d[1]**2
        if a < 1e-24:
            h, _ = self.height_and_slope(x, y)
            return z >= h-1e-12
        b = ox*d[0]+oy*d[1]
        disc = b*b-a*(ox*ox+oy*oy-(self.sample_diameter/2)**2)
        root = np.sqrt(np.maximum(disc, 0))
        lo, hi = np.maximum((b-root)/a, 0), (b+root)/a
        valid = (disc >= 0) & (hi >= lo)
        hi = np.maximum(hi, lo)
        tan_t = np.tan(np.radians(self.tilt_deg))
        junction = (self.sample_y + self.ramp_sign * (self.protrusion / tan_t - self.sample_diameter / 2)
                    if tan_t else self.sample_y)
        tj = np.clip((y-junction)/d[1], lo, hi) if abs(d[1]) > 1e-15 else lo
        blocked = z < -1e-12
        for t in (lo, hi, tj):
            yy = y-t*d[1]
            top = np.clip((self.ramp_sign * (yy - self.sample_y) + self.sample_diameter / 2) * tan_t,
                          0, self.protrusion)
            blocked = blocked | (valid & (top > z-t*d[2]+1e-12))
        return ~blocked

    def heat_flux(self, x, y, q_parallel, alpha_deg=1.5, background_flux=0.,
                  field_direction=None):
        """Top-surface W/m² of actual area, with additive isotropic background.

        The background is independent of optical visibility; zero is the default.
        Use it only with a justified estimate of non-field-aligned heating.
        field_direction overrides alpha_deg with a downward power-travel vector
        in (radial, toroidal, height); its norm is ignored. It may oppose B.
        """
        if any(not np.isfinite(v) or v < 0 for v in (q_parallel, background_flux)):
            raise ValueError("Heat fluxes must be finite and nonnegative")
        h, slope = self.height_and_slope(x, y)
        if field_direction is None:
            a = np.radians(alpha_deg)
            projection = np.maximum((np.sin(a)+slope*np.cos(a))/np.sqrt(1+slope*slope), 0)
            visible = self.visible(x, y, h, alpha_deg)
        else:
            d = self.incoming_direction(field_direction)
            projection = np.maximum((slope*d[1]-d[2])/np.sqrt(1+slope*slope), 0)
            visible = self.visible_along(x, y, h, d)
        return background_flux + q_parallel*projection*visible

    def incident_visibility(self, centers, alpha_deg, cylindrical_wall=None):
        """Ray origins on the physical exposed surface, without self-occlusion.

        Planar chords/staircase walls can lie inside the analytic cylinder.
        Project exposed wall origins to its radius, then step upstream by a
        numerical epsilon. Face normals/areas remain those of the thermal mesh.
        """
        target = np.array(centers, dtype=float, copy=True)
        if cylindrical_wall is not None and np.any(cylindrical_wall):
            mask = np.asarray(cylindrical_wall, dtype=bool)
            radial = target[mask,:2]-[self.sample_x, self.sample_y]
            radial *= (self.sample_diameter/2*(1+1e-10)/np.linalg.norm(radial, axis=1))[:,None]
            target[mask,:2] = radial+[self.sample_x, self.sample_y]
        alpha = np.radians(alpha_deg)
        return self.visible(target[:,0],target[:,1]-1e-9*np.cos(alpha),
                             target[:,2]+1e-9*np.sin(alpha),alpha_deg)


def hexagonal_button_layout(pitch_mm=10.92, tilted=(1, 2, 3, 4), flow_sign=-1,
                            tilt_deg=15.0, **button_kwargs):
    """Build a 7-button hexagonal DiMES head layout (1 center + 6 ring buttons).

    Parameters
    ----------
    pitch_mm : float
        Center-to-center hexagonal ring radius [mm].
    tilted : sequence of int
        Indices (0..6) of buttons that carry a ``tilt_deg`` ramp; all others
        are flat (``tilt_deg=0.0``, ``protrusion=0.0``).
    flow_sign : int
        Direction of incoming toroidal plasma flow: ``-1`` for flow traveling
        along ``-y`` (ramps rise along ``-y`` to face ``+y``), ``+1`` for flow
        traveling along ``+y`` (ramps rise along ``+y`` to face ``-y``).
    tilt_deg : float
        Ramp inclination angle [deg] for tilted buttons.
    **button_kwargs
        Optional keyword arguments forwarded to :class:`DiMESHeadGeometry`.
    """
    if flow_sign not in (-1, 1):
        raise ValueError("flow_sign must be +1 or -1")
    pitch_mm = float(pitch_mm)
    angles = np.radians(flow_sign * np.arange(6) * 60.0)
    centers_mm = [(0.0, 0.0)] + [
        (float(pitch_mm * np.cos(a)), float(pitch_mm * np.sin(a))) for a in angles
    ]
    tilted_set = set(tilted)
    buttons = []
    for idx, (x_mm, y_mm) in enumerate(centers_mm):
        kwargs = dict(button_kwargs)
        kwargs.setdefault("sample_x_mm", x_mm)
        kwargs.setdefault("sample_y_mm", y_mm)
        kwargs["ramp_sign"] = int(flow_sign)
        kwargs["tilt_deg"] = float(tilt_deg) if idx in tilted_set else 0.0
        buttons.append(DiMESHeadGeometry(**kwargs))
    return buttons


class DiMESMultiButtonGeometry:
    """Multi-button DiMES head adapter for :class:`DiMESHeadSolver`.

    Combines a sequence of non-overlapping :class:`DiMESHeadGeometry` buttons
    into a single head geometry interface. ``sample_indices`` controls which
    buttons are modeled as sample material (e.g., tungsten) versus holder
    material (graphite); by default all buttons are assigned sample material.
    """

    def __init__(self, buttons, sample_indices=None):
        self.buttons = tuple(buttons)
        if not self.buttons:
            raise ValueError("buttons must be a non-empty sequence")
        first = self.buttons[0]
        self.head_diameter = first.head_diameter
        self.head_depth = first.head_depth
        self.sample_body_diameter = max(b.sample_body_diameter for b in self.buttons)
        self.sample_depth = max(b.sample_depth for b in self.buttons)
        self.sample_diameter = max(b.sample_diameter for b in self.buttons)
        self.lip_depth = first.lip_depth
        self.protrusion = max(b.protrusion for b in self.buttons)
        self.sample_x = 0.0
        self.sample_y = 0.0
        if sample_indices is None:
            self.sample_indices = tuple(range(len(self.buttons)))
        else:
            self.sample_indices = tuple(int(i) for i in sample_indices)
            for idx in self.sample_indices:
                if not 0 <= idx < len(self.buttons):
                    raise ValueError(f"sample index {idx} out of range for {len(self.buttons)} buttons")

    def sample_mask(self, x, y):
        return np.logical_or.reduce([b.sample_mask(x, y) for b in self.buttons])

    def body_mask(self, x, y):
        return np.logical_or.reduce([b.body_mask(x, y) for b in self.buttons])

    def height_and_slope(self, x, y):
        surfaces = [b.height_and_slope(x, y) for b in self.buttons]
        height = np.max([s[0] for s in surfaces], axis=0)
        # Disjoint buttons: sum preserves negative slopes when ramp_sign == -1.
        slope = np.sum([s[1] for s in surfaces], axis=0)
        return height, slope

    def sample_solid_mask(self, x, y, z):
        if not self.sample_indices:
            x_arr, y_arr, z_arr = np.broadcast_arrays(x, y, z)
            return np.zeros(x_arr.shape, dtype=bool)
        return np.logical_or.reduce(
            [self.buttons[i].sample_solid_mask(x, y, z) for i in self.sample_indices]
        )


# Compatibility with earlier scripts and saved Python objects.
PFCHeadGeometry = DiMESHeadGeometry
