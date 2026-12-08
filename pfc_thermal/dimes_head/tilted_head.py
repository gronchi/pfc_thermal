"""Parametric rigidly tilted DiMES head geometry (rectangular + stepped circular button inserts), surface meshes, and reference shot load.

Dimensions are in millimeters; ``head_tilt_deg`` is in degrees.
Square dimensions and outer diameter are supplied dimensions. Center diameter
and insert positions are photo-based estimates. Stepped round button dimensions
are user supplied.
"""
from dataclasses import asdict, dataclass
import numpy as np


@dataclass(frozen=True)
class TiltedInsertHeadGeometry:
    sample_width_mm: float = 11.8
    sample_length_mm: float = 11.8
    sample_depth_mm: float = 5.0
    center_diameter_mm: float = 31.1
    outer_diameter_mm: float = 47.75
    sample_x_mm: float = -6.1
    sample_y_mm: float = 0.5
    holder_depth_mm: float = 8.0
    feature_diameter_mm: float = 6.0
    button_neck_depth_mm: float = 1.5
    button_body_diameter_mm: float = 8.0
    button_body_depth_mm: float = 4.0
    feature_x_mm: float = 10.2
    feature_y_mm: float = 0.3
    head_tilt_deg: float = -5.0
    outer_edge_radius_mm: float = 0.0

    def __post_init__(self):
        if not all(np.isfinite(v) for v in asdict(self).values()):
            raise ValueError("All geometry parameters must be finite")
        if abs(self.head_tilt_deg) >= 80:
            raise ValueError("Head tilt must lie strictly between -80 and 80 degrees")
        if min(self.sample_width_mm, self.sample_length_mm, self.sample_depth_mm,
               self.center_diameter_mm, self.outer_diameter_mm, self.holder_depth_mm) <= 0:
            raise ValueError("Sample and holder dimensions must be positive")
        if self.feature_diameter_mm < 0:
            raise ValueError("Feature diameter must be nonnegative; zero hides the feature")
        if (self.button_body_diameter_mm < self.feature_diameter_mm
                or min(self.button_neck_depth_mm, self.button_body_depth_mm) <= 0):
            raise ValueError("Button needs a positive neck/body depth and body diameter >= neck diameter")
        if self.button_depth_mm > self.holder_depth_mm:
            raise ValueError("The assumed holder depth must accommodate the stepped button")
        if self.center_diameter_mm >= self.outer_diameter_mm:
            raise ValueError("The center cylinder must fit inside the outer cylinder")
        if not 0 <= self.outer_edge_radius_mm < min(self.holder_depth_mm / 2,
                                                     (self.outer_diameter_mm - self.center_diameter_mm) / 2):
            raise ValueError("Outer edge radius must fit the holder depth and annular width")
        if self.sample_depth_mm > self.holder_depth_mm:
            raise ValueError("The assumed holder depth must accommodate the sample")
        if self.corner_clearance_mm <= 0:
            raise ValueError("All square corners must fit strictly inside the center cylinder")
        if self.feature_diameter_mm:
            if np.hypot(self.feature_x_mm, self.feature_y_mm) + self.button_body_diameter_mm / 2 >= self.center_diameter_mm / 2:
                raise ValueError("Round feature must fit inside the center cylinder")
            dx = max(abs(self.feature_x_mm - self.sample_x_mm) - self.sample_width_mm / 2, 0)
            dy = max(abs(self.feature_y_mm - self.sample_y_mm) - self.sample_length_mm / 2, 0)
            if np.hypot(dx, dy) <= self.button_body_diameter_mm / 2:
                raise ValueError("Round feature and sample must not overlap")

    def square_outline(self):
        return np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]) * [
            self.sample_width_mm / 2, self.sample_length_mm / 2
        ] + [self.sample_x_mm, self.sample_y_mm]

    @property
    def button_depth_mm(self):
        return self.button_neck_depth_mm + self.button_body_depth_mm

    @property
    def rotation_matrix(self):
        """Photo axes: +y is radial up, -x is toroidal left, +z is vertical.

        Positive tilt rises toward +x, the incident -B direction in shot 207739.
        The assembly rotates about its radial (+y) axis.
        """
        a = np.radians(self.head_tilt_deg)
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])

    @staticmethod
    def physical_to_world(vectors):
        """Convert EFIT (+R, +phi, +Z) components to photo (+x, +y, +z)."""
        return np.asarray(vectors) @ np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

    @property
    def floor_lift_mm(self):
        """Place the lowest theoretical sharp upper-rim corner on floor z=0."""
        return self.outer_diameter_mm / 2 * abs(np.sin(np.radians(self.head_tilt_deg)))

    def to_world(self, points):
        return np.asarray(points) @ self.rotation_matrix.T + [0.0, 0.0, self.floor_lift_mm]

    @staticmethod
    def above_surrounding_tiles(world_points):
        """Direct illumination only above the surrounding tile plane z=0 mm."""
        return np.asarray(world_points)[..., 2] > 0.0

    def sample_top_visibility(self, x_m, y_m):
        """Thermal-profile mask: SI sample-local coordinates to world floor datum."""
        x, y = np.broadcast_arrays(x_m, y_m)
        local = np.stack((x * 1e3 + self.sample_x_mm, y * 1e3 + self.sample_y_mm,
                          np.zeros_like(x)), axis=-1)
        return self.above_surrounding_tiles(self.to_world(local)).astype(float)

    def top_height(self, x, y):
        """Local height of the plane/rounded upper rim, over the outer footprint."""
        radial = np.hypot(x, y)
        f = self.outer_edge_radius_mm
        if not f:
            return np.zeros_like(radial)
        delta = np.clip(radial - (self.outer_diameter_mm / 2 - f), 0.0, f)
        return -f + np.sqrt(np.maximum(f * f - delta * delta, 0.0))

    @property
    def top_normal(self):
        return self.rotation_matrix[:, 2]

    @property
    def corner_clearance_mm(self):
        return float(self.center_diameter_mm / 2 - np.linalg.norm(self.square_outline(), axis=1).max())

    def summary(self):
        parameters = asdict(self)
        tilt = parameters.pop("head_tilt_deg")
        return dict(
            parameters_mm=parameters,
            head_tilt_deg=tilt,
            head_rotation_matrix=self.rotation_matrix.tolist(),
            world_origin_height_mm=self.floor_lift_mm,
            floor_height_mm=0.0,
            floor_datum="Lowest unrounded upper-rim corner; bottom extends below floor",
            direct_shadow_rule="World z <= 0 mm is shadowed by surrounding tiles; applied only to incident load",
            axes="Photo +y = radial up; -x = toroidal left; +z = vertical",
            top_normal_world=self.top_normal.tolist(),
            sample_top_area_mm2=self.sample_width_mm * self.sample_length_mm,
            sample_volume_mm3=self.sample_width_mm * self.sample_length_mm * self.sample_depth_mm,
            round_button=dict(
                material="pure tungsten",
                material_model="Tungsten",
                material_basis="User specified",
                depth_mm=self.button_depth_mm,
                neck_diameter_mm=self.feature_diameter_mm,
                neck_depth_mm=self.button_neck_depth_mm,
                body_diameter_mm=self.button_body_diameter_mm,
                body_depth_mm=self.button_body_depth_mm,
                volume_mm3=np.pi / 4 * (
                    self.feature_diameter_mm**2 * self.button_neck_depth_mm
                    + self.button_body_diameter_mm**2 * self.button_body_depth_mm
                ),
                graphite_contact="Cylindrical sides only; rear and shoulder are vacuum",
            ),
            square_contact="Graphite sides only; open vacuum rear",
            sample_corner_clearance_mm=self.corner_clearance_mm,
            annulus_radial_width_mm=(self.outer_diameter_mm - self.center_diameter_mm) / 2,
            surface=(
                f"Flush central tops; R{self.outer_edge_radius_mm:g} outer edges; "
                "lowest unrounded upper rim at floor"
                if self.outer_edge_radius_mm
                else "Flush top plane; sharp outer edges; lowest upper rim at floor"
            ),
            assumptions=[
                "Center diameter estimated from photo using outer diameter 47.75 mm",
                "Sample offset estimated from photo: x=-6.1 mm, y=+0.5 mm defaults",
                "Round button position photo-estimated; stepped dimensions user specified",
                "Holder depth 8 mm is illustrative, not measured",
                "Graphite temperature and side contact conductance remain prescribed inputs",
                "No bevel, retaining lip, rear supports or mounting details inferred",
            ],
        )


def _circle(radius, x=0.0, y=0.0, n=240):
    angle = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack((x + radius * np.cos(angle), y + radius * np.sin(angle)))


def _top(outer, holes=(), z=0.0):
    import pyvista as pv
    points, lines, offset = [], [], 0
    for loop in (outer, *[h[::-1] for h in holes]):
        points.extend(np.column_stack((loop, np.full(len(loop), z))))
        ids = np.arange(len(loop)) + offset
        lines.extend(np.column_stack((np.full(len(loop), 2), ids, np.roll(ids, -1))).ravel())
        offset += len(loop)
    return pv.PolyData(np.asarray(points), lines=np.asarray(lines)).triangulate_contours()


def _wall(outline, low, high):
    import pyvista as pv
    n = len(outline)
    points = np.vstack((np.column_stack((outline, np.full(n, low))),
                        np.column_stack((outline, np.full(n, high)))))
    ids = np.arange(n)
    faces = np.column_stack((np.full(n, 4), ids, (ids + 1) % n, (ids + 1) % n + n, ids + n))
    return pv.PolyData(points, faces=faces.ravel())


def _lathe(profile, n=240):
    """Revolve a top-to-bottom (radius, height) profile with outward quads."""
    import pyvista as pv
    profile = np.asarray(profile)
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    radius, z = profile[:, 0, None], profile[:, 1, None]
    points = np.stack(
        (radius * np.cos(theta), radius * np.sin(theta), np.broadcast_to(z, (len(profile), n))),
        axis=-1,
    ).reshape(-1, 3)
    rings, j = np.meshgrid(np.arange(len(profile) - 1), np.arange(n), indexing="ij")
    a = rings * n + j
    b = (rings + 1) * n + j
    c = (rings + 1) * n + (j + 1) % n
    d = rings * n + (j + 1) % n
    faces = np.stack((np.full_like(a, 4), a, b, c, d), axis=-1).reshape(-1, 5)
    return pv.PolyData(points, faces=faces.ravel())


def fillet_profiles(g):
    f, r, h = g.outer_edge_radius_mm, g.outer_diameter_mm / 2, g.holder_depth_mm
    theta = np.unique(np.r_[np.linspace(0, np.pi / 2, 25), np.pi / 2 - abs(np.radians(g.head_tilt_deg))])
    upper = np.column_stack((r - f + f * np.sin(theta), -f + f * np.cos(theta)))
    lower = np.column_stack((r - f + f * np.cos(theta), -h + f - f * np.sin(theta)))
    return upper, lower


def outer_profile(g):
    """Top-to-bottom outer meridian for the dimensioned section."""
    if not g.outer_edge_radius_mm:
        return np.array([[g.outer_diameter_mm / 2, 0.0], [g.outer_diameter_mm / 2, -g.holder_depth_mm]])
    upper, lower = fillet_profiles(g)
    return np.vstack((upper, lower))


def strike_segments(g, radial_offset_mm):
    """Straight dashed constant-R reference in the nominal tilted top plane."""
    if not np.isfinite(radial_offset_mm):
        raise ValueError("Strike radius offset must be finite")
    radius = g.outer_diameter_mm / 2
    if abs(radial_offset_mm) >= radius:
        return []
    half = np.sqrt(radius * radius - radial_offset_mm**2)
    edges = np.linspace(-half, half, 39)
    segments = []
    for lo, hi in zip(edges[::2], edges[1::2]):
        x = np.linspace(lo, hi, 15)
        y = np.full_like(x, radial_offset_mm)
        z = np.zeros_like(x)
        segments.append(g.to_world(np.column_stack((x, y, z))) + 0.08 * g.top_normal)
    return segments


def surface_meshes(g, world=True):
    """Display surfaces in mm; world=True rotates and lifts the assembly to the floor."""
    center = _circle(g.center_diameter_mm / 2)
    outer = _circle(g.outer_diameter_mm / 2)
    flat = _circle(g.outer_diameter_mm / 2 - g.outer_edge_radius_mm)
    sample = g.square_outline()
    holes = [sample]
    feature = None
    back_holes = [sample]
    if g.feature_diameter_mm:
        feature = _circle(g.feature_diameter_mm / 2, g.feature_x_mm, g.feature_y_mm)
        holes.append(feature)
        body = _circle(g.button_body_diameter_mm / 2, g.feature_x_mm, g.feature_y_mm)
        back_holes.append(body)
    meshes = dict(
        outer_top=_top(flat, [center]),
        center_top=_top(center, holes),
        outer_wall=_wall(outer, -g.holder_depth_mm + g.outer_edge_radius_mm, -g.outer_edge_radius_mm),
        outer_bottom=_top(flat, [center], z=-g.holder_depth_mm),
        center_bottom=_top(center, back_holes, z=-g.holder_depth_mm),
        center_wall=_wall(center, -g.holder_depth_mm, 0.0),
        sample_top=_top(sample),
        sample_wall=_wall(sample, -g.sample_depth_mm, 0.0),
        sample_rear=_top(sample, z=-g.sample_depth_mm),
        square_vacuum_cavity_wall=_wall(sample, -g.holder_depth_mm, -g.sample_depth_mm),
    )
    if feature is not None:
        meshes["unidentified_round_feature"] = _top(feature)
        meshes["unidentified_round_feature"].field_data["material_name"] = ["pure tungsten"]
        meshes["button_neck_wall"] = _wall(feature, -g.button_neck_depth_mm, 0.0)
        meshes["button_body_wall"] = _wall(body, -g.button_depth_mm, -g.button_neck_depth_mm)
        meshes["button_rear"] = _top(body, z=-g.button_depth_mm)
        meshes["button_shoulder"] = _top(body, [feature], z=-g.button_neck_depth_mm)
        meshes["button_vacuum_cavity_wall"] = _wall(body, -g.holder_depth_mm, -g.button_depth_mm)
    f = g.outer_edge_radius_mm
    if f:
        upper, lower = fillet_profiles(g)
        meshes["outer_upper_fillet"] = _lathe(upper)
        meshes["outer_lower_fillet"] = _lathe(lower)
    if world:
        for mesh in meshes.values():
            mesh.points = g.to_world(mesh.points)
    return meshes


def project_tilted_head_load(geometry, snapshot, field_polarity=1, toroidal_sign=1):
    """Project a saved DIII-D reference load onto the rigidly tilted WEST layout."""
    if snapshot["load"]["extrapolated"]:
        raise ValueError("WEST reference example requires bracketing/nearby probe coverage, not a distant proxy")
    q_parallel = float(snapshot["load"]["q_parallel_W_m2"])
    if toroidal_sign not in (-1, 1):
        raise ValueError("Toroidal sign must be -1 (reversed) or +1 (as stored)")
    if field_polarity not in (-1, 1):
        raise ValueError("Field polarity must be -1 or +1")
    saved_field = np.asarray(snapshot["field"]["B_R_phi_Z_T"], dtype=float)
    if (not np.isfinite(q_parallel) or q_parallel < 0 or saved_field.shape != (3,)
            or not np.all(np.isfinite(saved_field)) or np.linalg.norm(saved_field) == 0):
        raise ValueError("Invalid saved heat flux or field direction")
    from ..tools import normalize_downward_bfield
    downward_field = normalize_downward_bfield(saved_field)[0] if saved_field[2] != 0.0 else saved_field.copy()
    assumed_field = downward_field * field_polarity
    assumed_field[1] *= toroidal_sign
    calculation_field = geometry.physical_to_world(assumed_field)
    incoming = calculation_field / np.linalg.norm(calculation_field)
    magnetic = calculation_field
    signed_projection = float(-incoming @ geometry.top_normal)
    projection = max(0.0, signed_projection)
    return dict(
        q_parallel_W_m2=q_parallel,
        q_perp_W_m2=q_parallel * projection,
        effective_incidence_deg=float(np.degrees(np.arcsin(np.clip(projection, 0, 1)))),
        signed_incidence_deg=float(np.degrees(np.arcsin(np.clip(signed_projection, -1, 1)))),
        incoming_direction=incoming.tolist(),
        magnetic_direction=magnetic.tolist(),
        load_toroidal_sign=toroidal_sign,
        field_polarity=field_polarity,
        flow_convention="Along the magnetic field used for calculation: d=B_used/|B_used|",
        assumed_load_magnetic_direction=calculation_field.tolist(),
        arrow_convention="Arrow and incident flow use the same calculation magnetic field",
        saved_reference_magnetic_direction=geometry.physical_to_world(saved_field).tolist(),
        radial_direction=[0.0, 1.0, 0.0],
        toroidal_direction=[-1.0, 0.0, 0.0],
        strike_radial_offset_mm=snapshot["outer_strike_point"]["radius_offset_m"] * 1e3,
        source_grazing_angle_deg=snapshot["field"]["alpha_B_deg"],
        snapshot=snapshot,
        label=f"DIII-D {snapshot['shot']} @ {snapshot['target_time_ms'] / 1000:g} s reference",
        assumption=(
            f"DiMES reference; photo +y radial, -x toroidal; "
            f"tilt rises toward {'+x' if geometry.head_tilt_deg >= 0 else '-x'}; no WEST equilibrium inferred"
        ),
    )


def build_tilted_head_solids(geometry):
    """Build world-placed CadQuery solids in millimeters for the WEST sample head."""
    try:
        import cadquery as cq
    except ImportError as exc:
        raise ImportError("WEST CAD generation requires CadQuery (optional cad dependencies)") from exc

    def cylinder(radius, z, height, x=0.0, y=0.0):
        return cq.Solid.makeCylinder(radius, height, cq.Vector(x, y, z))

    g = geometry
    depth = g.holder_depth_mm
    rn, rb = g.feature_diameter_mm / 2, g.button_body_diameter_mm / 2
    neck, button_depth = g.button_neck_depth_mm, g.button_depth_mm
    sx, sy, bx, by = g.sample_x_mm, g.sample_y_mm, g.feature_x_mm, g.feature_y_mm
    width, length, sample_depth = g.sample_width_mm, g.sample_length_mm, g.sample_depth_mm
    outer = cylinder(g.outer_diameter_mm / 2, -depth, depth).cut(
        cylinder(g.center_diameter_mm / 2, -depth, depth)
    )
    center = cylinder(g.center_diameter_mm / 2, -depth, depth).cut(
        cq.Solid.makeBox(width, length, depth, cq.Vector(sx - width / 2, sy - length / 2, -depth)),
        cylinder(rn, -neck, neck, bx, by),
        cylinder(rb, -depth, depth - neck, bx, by),
    )
    square = cq.Solid.makeBox(
        width, length, sample_depth, cq.Vector(sx - width / 2, sy - length / 2, -sample_depth)
    )
    button = cylinder(rn, -neck, neck, bx, by).fuse(
        cylinder(rb, -button_depth, button_depth - neck, bx, by)
    ).clean()
    solids = dict(outer_head=outer, center_head=center, square_sample=square, button=button)
    return {
        name: solid.rotate((0, 0, 0), (0, 1, 0), -g.head_tilt_deg).translate((0, 0, g.floor_lift_mm))
        for name, solid in solids.items()
    }


def _build_tilted_head_step_gmsh(geometry, step_path, assembly_name="west_head"):
    """Build and export a WEST sample head STEP assembly using ``gmsh.model.occ``."""
    from ..cad.builders import _write_gmsh_step_with_names
    from ..cad.model import CADAssembly, gmsh_session

    g = geometry
    depth = g.holder_depth_mm
    rn, rb = g.feature_diameter_mm / 2, g.button_body_diameter_mm / 2
    neck, button_depth = g.button_neck_depth_mm, g.button_depth_mm
    sx, sy, bx, by = g.sample_x_mm, g.sample_y_mm, g.feature_x_mm, g.feature_y_mm
    width, length, sample_depth = g.sample_width_mm, g.sample_length_mm, g.sample_depth_mm

    with gmsh_session() as gmsh:
        occ = gmsh.model.occ
        gmsh.model.add(assembly_name)

        outer_full = occ.addCylinder(0.0, 0.0, -depth, 0.0, 0.0, depth, g.outer_diameter_mm / 2)
        outer_cut = occ.addCylinder(0.0, 0.0, -depth, 0.0, 0.0, depth, g.center_diameter_mm / 2)
        outer_res, _ = occ.cut([(3, outer_full)], [(3, outer_cut)], removeObject=True, removeTool=True)
        outer_tag = outer_res[0][1]

        center_full = occ.addCylinder(0.0, 0.0, -depth, 0.0, 0.0, depth, g.center_diameter_mm / 2)
        sq_cut = occ.addBox(sx - width / 2, sy - length / 2, -depth, width, length, depth)
        neck_cut = occ.addCylinder(bx, by, -neck, 0.0, 0.0, neck, rn)
        body_cut = occ.addCylinder(bx, by, -depth, 0.0, 0.0, depth - neck, rb)
        center_res, _ = occ.cut(
            [(3, center_full)],
            [(3, sq_cut), (3, neck_cut), (3, body_cut)],
            removeObject=True,
            removeTool=True,
        )
        center_tag = center_res[0][1]

        square_tag = occ.addBox(sx - width / 2, sy - length / 2, -sample_depth, width, length, sample_depth)

        btn_neck = occ.addCylinder(bx, by, -neck, 0.0, 0.0, neck, rn)
        btn_body = occ.addCylinder(bx, by, -button_depth, 0.0, 0.0, button_depth - neck, rb)
        btn_res, _ = occ.fuse([(3, btn_neck)], [(3, btn_body)], removeObject=True, removeTool=True)
        button_tag = btn_res[0][1]

        named_tags = [
            ("outer_head", outer_tag),
            ("center_head", center_tag),
            ("square_sample", square_tag),
            ("button", button_tag),
        ]
        dimtags = [(3, tag) for _, tag in named_tags]
        if g.head_tilt_deg:
            occ.rotate(dimtags, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, float(np.radians(-g.head_tilt_deg)))
        if g.floor_lift_mm:
            occ.translate(dimtags, 0.0, 0.0, float(g.floor_lift_mm))

        path = _write_gmsh_step_with_names(gmsh, named_tags, step_path, assembly_name=assembly_name)

    assembly = CADAssembly.from_step(path, manifest=False)
    if set(assembly.parts) != {name for name, _ in named_tags}:
        raise ValueError("STEP part names did not round-trip")
    return assembly


def build_tilted_head_cad(step_path, geometry=None):
    """Build, export, classify, and save a WEST sample CAD assembly."""
    from ..cad.builders import _has_cadquery, export_step_assembly
    from ..cad.model import CADAssembly

    g = geometry or TiltedInsertHeadGeometry()
    if g.outer_edge_radius_mm != 0:
        raise ValueError("The first CAD generator supports the current sharp-edged head only")
    if not g.feature_diameter_mm:
        raise ValueError("This validation assembly requires the square and button")

    colors = dict(
        outer_head=(0.43, 0.51, 0.57),
        center_head=(0.26, 0.33, 0.38),
        square_sample=(0.89, 0.77, 0.36),
        button=(0.21, 0.78, 0.81),
    )
    inserts = ("square_sample", "button")
    if _has_cadquery():
        assembly = export_step_assembly(build_tilted_head_solids(g), step_path, colors=colors, assembly_name="west_head")
    else:
        assembly = _build_tilted_head_step_gmsh(g, step_path, assembly_name="west_head")
    rotation, lift = g.rotation_matrix, np.array([0.0, 0.0, g.floor_lift_mm])

    def local_z(surface):
        return ((np.asarray(surface.center_mm) - lift) @ rotation)[2]

    sample_depth, depth = g.sample_depth_mm, g.holder_depth_mm
    for name in inserts:
        for surface in assembly.parts[name].surfaces:
            z = local_z(surface)
            if abs(z) < 1e-6:
                surface.kind = "heated"
            elif name == "square_sample":
                surface.kind = "vacuum" if abs(z + sample_depth) < 1e-6 else "side_contact"
            else:
                surface.kind = "side_contact" if surface.geometry_type == "Cylinder" else "vacuum"

    for name, part in assembly.parts.items():
        part.assign_material("tungsten" if name in inserts else "graphite")
        if name not in inserts:
            for surface in part.surfaces:
                if any(n in inserts for n in surface.neighbors):
                    continue
                if surface.neighbors:
                    surface.kind = "bonded"
                elif abs(local_z(surface)) < 1e-6:
                    surface.kind = "heated"
                else:
                    surface.kind = "fixed_temperature" if abs(local_z(surface) + depth) < 1e-6 else "vacuum"
            assembly.mirror_interface_laws(name, inserts)

    assembly.auto_name_surfaces()
    assembly.metadata = dict(
        geometry=asdict(g),
        world_rotation=rotation.tolist(),
        world_translation_mm=lift.tolist(),
        shoulder_model="Coincident faces with no contact conduction: zero-clearance idealization, radiation to prescribed enclosure",
        source="Parametric WEST example; insert dimensions supplied, center/positions photo-estimated",
    )
    assembly.save_manifest()
    return CADAssembly.from_step(step_path)


def split_at_tile_plane(mesh):
    """Split a PyVista surface mesh along z = 0 mm so tile shadowing has a crisp edge."""
    if "tile_shadow_split" in mesh.field_data:
        return mesh
    z = mesh.points[:, 2]
    if z.min() < 0.0 < z.max():
        visible = mesh.clip(normal=(0, 0, 1), origin=(0, 0, 0), invert=False)
        shadow = mesh.clip(normal=(0, 0, 1), origin=(0, 0, 0), invert=True)
        visible.points[:, 2] = np.maximum(visible.points[:, 2], 0.0)
        shadow.points[:, 2] = np.minimum(shadow.points[:, 2], 0.0)
        mesh = visible.merge(shadow, merge_points=False)
    mesh.field_data["tile_shadow_split"] = [1]
    return mesh


def attach_tilted_head_flux(g, meshes, q_perp, load=None):
    """Attach perpendicular heat flux [MW/m²] to exposed planar tops and rounded upper rim."""
    names = ["outer_top", "center_top", "sample_top"]
    if "unidentified_round_feature" in meshes:
        names.append("unidentified_round_feature")
    for name in names:
        mesh = meshes[name] = split_at_tile_plane(meshes[name])
        visible = g.above_surrounding_tiles(mesh.cell_centers().points)
        mesh.cell_data["above_tile_plane"] = visible.astype(np.uint8)
        mesh.cell_data["q_perp_MW_m2"] = np.where(visible, q_perp / 1e6, 0.0)
    if "outer_upper_fillet" in meshes and load and "incoming_direction" in load:
        mesh = meshes["outer_upper_fillet"] = split_at_tile_plane(meshes["outer_upper_fillet"])
        normals = mesh.compute_normals(
            cell_normals=True, point_normals=False, consistent_normals=False
        ).cell_data["Normals"]
        q = load["q_parallel_W_m2"] * np.maximum(-normals @ np.asarray(load["incoming_direction"]), 0.0) / 1e6
        visible = g.above_surrounding_tiles(mesh.cell_centers().points)
        mesh.cell_data["above_tile_plane"] = visible.astype(np.uint8)
        mesh.cell_data["q_perp_MW_m2"] = np.where(visible, q, 0.0)
    return max(
        float(mesh.cell_data["q_perp_MW_m2"].max())
        for mesh in meshes.values()
        if "q_perp_MW_m2" in mesh.cell_data
    )


def tilted_head_flux_color_limits(meshes, log_scale=False, log_min_mw_m2=None):
    """Color limits in physical MW/m²; zeros never enter a logarithm."""
    from .pyvista import compute_flux_clim
    values = np.concatenate([
        mesh.cell_data["q_perp_MW_m2"]
        for mesh in meshes.values()
        if "q_perp_MW_m2" in mesh.cell_data
    ])
    return compute_flux_clim(values, log_scale=log_scale, log_min=log_min_mw_m2)


def prepare_tilted_head_shot_load(raw, geometry, dt=0.01):
    """Bin measured S-6/S-7 q_parallel and project onto the tilted WEST geometry along EFIT B.

    Accepts dictionaries returned by :func:`pfc_thermal.diiid.fetch_shot_history`
    (seconds, ``field_time`` / ``field`` / ``probe_<label>_*``) as well as legacy
    millisecond archives (``field_time_ms`` / ``B_R_phi_Z_T`` / ``<label>_*``).
    """
    from ..diiid.processing import bin_average, interpolate_at_position, probe_coverage
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive")
    labels = ["S-6", "S-7"]

    def _probe_series(label):
        if f"probe_{label}_time" in raw:
            return (
                np.asarray(raw[f"probe_{label}_time"], dtype=float),
                np.asarray(raw[f"probe_{label}_parallel"], dtype=float),
                np.asarray(raw[f"probe_{label}_RZ"], dtype=float),
            )
        return (
            np.asarray(raw[label + "_time_ms"], dtype=float) * 0.001,
            np.asarray(raw[label + "_q_parallel_W_m2"], dtype=float),
            np.asarray(raw[label + "_RZ"], dtype=float),
        )

    probe_data = {label: _probe_series(label) for label in labels}
    start = np.floor(max(probe_data[k][0][0] for k in labels) / dt + 1e-10) * dt
    end = np.ceil(min(probe_data[k][0][-1] for k in labels) / dt) * dt
    n = int(round((end - start) / dt))
    edges = np.linspace(start, end, n + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    field_time = (
        np.asarray(raw["field_time"], dtype=float)
        if "field_time" in raw
        else np.asarray(raw["field_time_ms"], dtype=float) * 0.001
    )
    magnetic = np.asarray(raw["field"] if "field" in raw else raw["B_R_phi_Z_T"], dtype=float)
    if not np.all(np.isfinite(magnetic)) or np.any(np.linalg.norm(magnetic, axis=1) == 0):
        raise ValueError("Invalid EFIT magnetic field")
    qpar, qperp, gaps = [], [], {}
    for label in labels:
        time, q, _ = probe_data[label]
        valid = np.isfinite(q) & (q >= 0)
        time, q = time[valid], q[valid]
        heated = q > 0
        if np.any(heated & ((time < field_time[0]) | (time > field_time[-1]))):
            raise ValueError("Positive measured heating outside EFIT coverage; field extrapolation is forbidden")
        field = np.column_stack([np.interp(time, field_time, magnetic[:, j]) for j in range(3)])
        downward_sign = np.where(field[:, 2] > 0.0, -1.0, 1.0)[:, None]
        world = geometry.physical_to_world(downward_sign * field)
        projection = np.maximum(0.0, -(world @ geometry.top_normal) / np.linalg.norm(world, axis=1))
        means = [bin_average(time, y, edges) for y in (q, q * projection)]
        missing = ~np.isfinite(means[0])
        good = ~missing
        if not np.any(good) or missing[0] or missing[-1]:
            raise ValueError("Uncovered probe endpoints")
        gaps[label] = dict(
            interpolated_bin_count=int(missing.sum()),
            interpolated_intervals_s=[[float(edges[i]), float(edges[i + 1])] for i in np.flatnonzero(missing)],
            maximum_raw_sample_gap_s=float(np.diff(time).max()),
        )
        if gaps[label]["maximum_raw_sample_gap_s"] > 0.15:
            raise ValueError("Probe gap exceeds the permitted 150 ms interpolation limit")
        for mean in means:
            mean[missing] = np.interp(centers[missing], centers[good], mean[good])
            zero_tail = missing & (edges[:-1] >= field_time[-1] - 1e-12)
            mean[zero_tail] = 0.0
        gaps[label]["zero_tail_filled_bin_count"] = int(zero_tail.sum())
        qpar.append(means[0])
        qperp.append(means[1])
    rz = np.array([probe_data[k][2] for k in labels])
    coverage = probe_coverage(rz[:, 0], rz[:, 1], labels, 1.486, -1.249)
    parallel = interpolate_at_position(rz[:, 0], qpar, coverage, 1.486)
    perpendicular = interpolate_at_position(rz[:, 0], qperp, coverage, 1.486)
    return edges, parallel, perpendicular, gaps


def require_exposed_inserts(g):
    """Verify both the square and stepped-button tops sit above the surrounding tile plane z = 0."""
    angle = np.linspace(0, 2 * np.pi, 73)
    neck = np.c_[
        g.feature_x_mm + g.feature_diameter_mm / 2 * np.cos(angle),
        g.feature_y_mm + g.feature_diameter_mm / 2 * np.sin(angle),
        np.zeros_like(angle),
    ]
    square = np.c_[g.square_outline(), np.zeros(4)]
    for name, outline in (("square", square), ("button", neck)):
        if not np.all(g.above_surrounding_tiles(g.to_world(outline))):
            raise ValueError(f"This uniform-load benchmark requires an entirely exposed {name}")


def plot_tilted_head_geometry(geometry=None, *, title=None, save_path=None):
    """Draw a 2-panel 2D engineering inspection figure (plan + tilted x-z cross-section) for TiltedInsertHeadGeometry."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, Polygon, Rectangle

    g = geometry or TiltedInsertHeadGeometry()
    fig = Figure(figsize=(12.6, 5.4), layout="constrained")
    FigureCanvasAgg(fig)
    plan, sec = fig.subplots(1, 2)

    # --- Left panel: Top-down plan view (local x-y, mm) ---
    r_out = g.outer_diameter_mm / 2.0
    r_ctr = g.center_diameter_mm / 2.0
    plan.add_patch(Circle((0.0, 0.0), r_out, facecolor="#cfd8e3", edgecolor="#334155", lw=1.5, label="Outer graphite head"))
    plan.add_patch(Circle((0.0, 0.0), r_ctr, facecolor="#94a3b8", edgecolor="#1e293b", lw=1.3, label="Center graphite head"))
    sq_x0 = g.sample_x_mm - g.sample_width_mm / 2.0
    sq_y0 = g.sample_y_mm - g.sample_length_mm / 2.0
    plan.add_patch(
        Rectangle(
            (sq_x0, sq_y0),
            g.sample_width_mm,
            g.sample_length_mm,
            facecolor="#e9c46a",
            edgecolor="#7c2d12",
            lw=1.6,
            label="Square W insert",
        )
    )
    plan.text(
        g.sample_x_mm,
        g.sample_y_mm,
        f"Square W\n{g.sample_width_mm:g}×{g.sample_length_mm:g} mm",
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color="#431407",
    )
    if g.feature_diameter_mm:
        plan.add_patch(
            Circle(
                (g.feature_x_mm, g.feature_y_mm),
                g.button_body_diameter_mm / 2.0,
                facecolor="none",
                edgecolor="#0f766e",
                lw=1.2,
                ls="--",
            )
        )
        plan.add_patch(
            Circle(
                (g.feature_x_mm, g.feature_y_mm),
                g.feature_diameter_mm / 2.0,
                facecolor="#2ec4b6",
                edgecolor="#134e4a",
                lw=1.5,
                label="Stepped W button",
            )
        )
        plan.text(
            g.feature_x_mm,
            g.feature_y_mm - g.button_body_diameter_mm / 2.0 - 1.6,
            f"Ø{g.feature_diameter_mm:g}/{g.button_body_diameter_mm:g} mm",
            ha="center",
            va="top",
            fontsize=8.2,
            color="#134e4a",
            fontweight="bold",
        )
    plan.axhline(0.0, color="#64748b", lw=0.6, ls=":")
    plan.axvline(0.0, color="#64748b", lw=0.6, ls=":")
    lim = r_out + 5.0
    plan.set(
        xlim=(-lim, lim),
        ylim=(-lim, lim),
        aspect="equal",
        xlabel="Toroidal x [mm]  (-x = +φ)",
        ylabel="Radial y [mm]  (+y = +R)",
        title=f"Plan view (Ø{g.outer_diameter_mm:g} / Ø{g.center_diameter_mm:g} mm)",
    )
    plan.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # --- Right panel: Rigidly tilted x-z cross-section (world mm) ---
    def _xz_poly(local_xz, **kwargs):
        pts3 = np.column_stack([local_xz[:, 0], np.zeros(len(local_xz)), local_xz[:, 1]])
        world = g.to_world(pts3)
        sec.add_patch(Polygon(world[:, [0, 2]], closed=True, **kwargs))

    d_h = g.holder_depth_mm
    # Outer graphite ring left & right walls
    _xz_poly(np.array([[-r_out, -d_h], [-r_ctr, -d_h], [-r_ctr, 0.0], [-r_out, 0.0]]), facecolor="#cfd8e3", edgecolor="#334155", lw=1.3)
    _xz_poly(np.array([[r_ctr, -d_h], [r_out, -d_h], [r_out, 0.0], [r_ctr, 0.0]]), facecolor="#cfd8e3", edgecolor="#334155", lw=1.3)
    # Center graphite body
    _xz_poly(np.array([[-r_ctr, -d_h], [r_ctr, -d_h], [r_ctr, 0.0], [-r_ctr, 0.0]]), facecolor="#94a3b8", edgecolor="#1e293b", lw=1.2)

    # Square W insert + open vacuum cavity behind it
    sq_l, sq_r = g.sample_x_mm - g.sample_width_mm / 2.0, g.sample_x_mm + g.sample_width_mm / 2.0
    _xz_poly(np.array([[sq_l, -d_h], [sq_r, -d_h], [sq_r, -g.sample_depth_mm], [sq_l, -g.sample_depth_mm]]), facecolor="#ffffff", edgecolor="#64748b", lw=0.9, hatch="///")
    _xz_poly(np.array([[sq_l, -g.sample_depth_mm], [sq_r, -g.sample_depth_mm], [sq_r, 0.0], [sq_l, 0.0]]), facecolor="#e9c46a", edgecolor="#7c2d12", lw=1.5)

    # Stepped round W button + open vacuum cavity behind it
    if g.feature_diameter_mm:
        bx = g.feature_x_mm
        rn, rb = g.feature_diameter_mm / 2.0, g.button_body_diameter_mm / 2.0
        neck, bd = g.button_neck_depth_mm, g.button_depth_mm
        _xz_poly(np.array([[bx - rb, -d_h], [bx + rb, -d_h], [bx + rb, -bd], [bx - rb, -bd]]), facecolor="#ffffff", edgecolor="#64748b", lw=0.9, hatch="///")
        step_xz = np.array([
            [bx - rb, -bd], [bx + rb, -bd], [bx + rb, -neck],
            [bx + rn, -neck], [bx + rn, 0.0], [bx - rn, 0.0],
            [bx - rn, -neck], [bx - rb, -neck],
        ])
        _xz_poly(step_xz, facecolor="#2ec4b6", edgecolor="#134e4a", lw=1.5)

    sec.axhline(0.0, color="#0f172a", lw=1.2, ls="--", label="Tile floor datum (z = 0)")
    sec.set(
        xlim=(-lim, lim),
        ylim=(-d_h - 3.5, g.floor_lift_mm + 6.0),
        aspect="equal",
        xlabel="Toroidal x [mm]",
        ylabel="Height z [mm]",
        title=f"Tilted cross-section (head_tilt_deg = {g.head_tilt_deg:g}°, hatched = vacuum cavity)",
    )
    sec.grid(alpha=0.25)
    sec.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    fig.suptitle(title or "Tilted insert head — 2D geometry inspection", fontsize=12.5, fontweight="bold")
    if save_path is not None:
        fig.savefig(save_path, dpi=180)
    return fig


# Backwards-compatible aliases for earlier WEST-named scripts and tests
WestSampleGeometry = TiltedInsertHeadGeometry
west_shot_load = project_tilted_head_load
build_west_cad_solids = build_tilted_head_solids
build_west_cad = build_tilted_head_cad
attach_west_flux = attach_tilted_head_flux
west_flux_color_limits = tilted_head_flux_color_limits
prepare_west_shot_load = prepare_tilted_head_shot_load
require_exposed_west_inserts = require_exposed_inserts
plot_west_geometry = plot_tilted_head_geometry
