"""Optional PyVista views, independent of the finite-volume solver.

Render geometry has circular rims and a capped ramp. Temperature colors use
nearest cell centers within each material; no extra thermal resolution is implied.
Coordinates in the exported/rendered meshes are millimeters.
"""
import numpy as np
from scipy.spatial import Delaunay, cKDTree

_opengl_library = None


def load_windows_opengl(dll_path):
    """Preload a supplied OpenGL DLL before VTK creates any render windows.

    Windows reuses the loaded module by name. This permits a process-local
    software renderer without copying a DLL into Python's installation.
    """
    import ctypes
    import os
    from pathlib import Path
    if os.name != "nt":
        raise OSError("An opengl32.dll override is only supported on Windows")
    path = Path(dll_path).expanduser().resolve(strict=True)
    if path.name.lower() != "opengl32.dll":
        raise ValueError("Expected a file named opengl32.dll")
    global _opengl_library
    _opengl_library = ctypes.WinDLL(str(path))


def _pv():
    try:
        import pyvista
    except ImportError as exc:
        raise ImportError('PyVista rendering requires: pip install -e ".[render]"') from exc
    return pyvista


def _triangles(xy, z, keep=None):
    pv = _pv()
    triangles = Delaunay(xy).simplices
    if keep is not None:
        triangles = triangles[keep(xy[triangles].mean(axis=1))]
    faces = np.column_stack((np.full(len(triangles), 3), triangles))
    return pv.PolyData(np.column_stack((xy, z))*1e3, faces.ravel())


def _wall(xy, low, high):
    pv = _pv()
    n = len(xy)
    bottom = np.column_stack((xy, np.broadcast_to(low, n)))
    top = np.column_stack((xy, np.broadcast_to(high, n)))
    ids = np.arange(n)
    faces = np.column_stack((np.full(n, 4), ids, (ids+1) % n,
                             (ids+1) % n+n, ids+n))
    return pv.PolyData(np.vstack((bottom, top))*1e3, faces.ravel())


def head_surface_meshes(geometry, resolution=160):
    """Return named analytic surface meshes, without heat or temperature data."""
    if not isinstance(resolution, (int, np.integer)) or resolution < 16:
        raise ValueError("resolution must be an integer >= 16")
    g = geometry
    angle = np.linspace(0, 2*np.pi, max(180, resolution*2), endpoint=False)
    unit = np.column_stack((np.cos(angle), np.sin(angle)))
    rim = unit*g.head_diameter/2
    button_rim = unit*g.sample_diameter/2+np.array([g.sample_x, g.sample_y])
    x = np.linspace(-g.head_diameter/2, g.head_diameter/2, resolution)
    X, Y = np.meshgrid(x, x)
    points = np.column_stack((X.ravel(), Y.ravel()))
    mask = (np.sum(points**2, axis=1) < (g.head_diameter/2)**2)
    mask &= ~g.sample_mask(points[:, 0], points[:, 1])
    xy = np.vstack((points[mask], rim, button_rim))
    graphite = _triangles(xy, np.zeros(len(xy)),
                          lambda p: ~g.sample_mask(p[:, 0], p[:, 1]))
    # Separate triangulation avoids bridging the height jump at the sample rim.
    x = np.linspace(-g.sample_diameter/2, g.sample_diameter/2, max(30, resolution//2))
    X, Y = np.meshgrid(x+g.sample_x, x+g.sample_y)
    xy = np.column_stack((X.ravel(), Y.ravel()))
    xy = xy[g.sample_mask(xy[:, 0], xy[:, 1])]
    xy = np.vstack((xy, button_rim))
    slope = np.tan(np.radians(g.tilt_deg))
    # Include the ramp/cap junction as a straight line in the triangulation.
    if slope:
        ycap = g.sample_y-g.sample_diameter/2+g.protrusion/slope
        if abs(ycap-g.sample_y) < g.sample_diameter/2:
            half = np.sqrt((g.sample_diameter/2)**2-(ycap-g.sample_y)**2)
            xx = np.linspace(g.sample_x-half, g.sample_x+half, 80)
            xy = np.vstack((xy, np.column_stack((xx, np.full_like(xx, ycap)))))
    xy = np.unique(xy, axis=0)
    height = lambda y: np.clip((y-g.sample_y+g.sample_diameter/2)*slope, 0, g.protrusion)
    sample_top = _triangles(xy, height(xy[:, 1]))
    # Subdivide walls vertically to display the through-depth temperature field.
    sample_wall = None
    body_rim = unit*g.sample_body_diameter/2+np.array([g.sample_x, g.sample_y])
    for ring, bottom, top in ((body_rim, -g.sample_depth, -g.lip_depth),
                               (button_rim, -g.lip_depth, 0.)):
        levels = np.linspace(bottom, top, 31)
        for low, high in zip(levels[:-1], levels[1:]):
            band = _wall(ring, low, high)
            sample_wall = band if sample_wall is None else sample_wall.merge(band)
    sample_wall = sample_wall.merge(_wall(button_rim, 0., height(button_rim[:, 1])))
    meshes = {"graphite_top": graphite, "graphite_wall": _wall(rim, -g.head_depth, 0.),
              "sample_top": sample_top, "sample_wall": sample_wall}
    if g.sample_body_diameter > g.sample_diameter:
        xy = np.vstack((button_rim, body_rim))
        meshes["sample_shoulder"] = _triangles(xy, np.full(len(xy), -g.lip_depth),
                                               lambda p: ~g.sample_mask(p[:, 0], p[:, 1]))
    return meshes


def _plotter(shape=(1, 1), off_screen=False, window_size=(1500, 1000)):
    pv = _pv()
    p = pv.Plotter(shape=shape, off_screen=off_screen, window_size=window_size,
                   border=False)
    # Local styling: do not change the user's global PyVista theme.
    for renderer in p.renderers:
        renderer.set_background("#111b2c", top="#25334a")
    p.enable_anti_aliasing("fxaa")
    return p


def _camera(plotter, center, span, *, flow_sign=1, scale_factor=0.66):
    center = np.asarray(center, dtype=float)
    sign = 1.0 if flow_sign >= 0 else -1.0
    plotter.camera_position = [center + span * np.array([0.8 * sign, -1.25 * sign, 1.0]), center, (0, 0, 1)]
    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = span * scale_factor
    plotter.add_axes(color="#dbe5f3", xlabel="x", ylabel="y", zlabel="height",
                     viewport=(.87, .02, .99, .16))


def _bar(title):
    return dict(title=title, color="#edf3ff", title_font_size=20,
                label_font_size=16, n_labels=5, fmt="%.1f", vertical=False,
                position_x=.14, position_y=.06, width=.72, height=.065)


# Public aliases for shared PyVista scene helpers (American English).
make_plotter = _plotter
configure_camera = _camera
make_scalar_bar = _bar
triangulate_xy = _triangles
extrude_wall = _wall


def export_plotter_html(plotter, path):
    """Export an interactive PyVista HTML scene across PyVista 0.44+ and trame-pyvista."""
    trame = getattr(plotter, "trame", None)
    if trame is not None and hasattr(trame, "export_html"):
        return trame.export_html(str(path))
    return plotter.export_html(str(path))


def compute_flux_clim(values, log_scale=False, log_min=None):
    """Compute physical color limits (min, max) [MW/m^2]; zeros never enter a logarithm."""
    arr = np.asarray(values, dtype=float).ravel()
    positive = arr[np.isfinite(arr) & (arr > 0)]
    maximum = float(positive.max()) if positive.size else 0.0
    if not log_scale:
        return (0.0, max(maximum, 1e-12))
    if log_min is not None and (not np.isfinite(log_min) or log_min <= 0):
        raise ValueError("log_min must be finite and positive")
    lower = (
        float(log_min)
        if log_min is not None
        else (float(10.0 ** np.floor(np.log10(positive.min()))) if positive.size else 1e-3)
    )
    if positive.size and lower > maximum:
        raise ValueError("log_min exceeds the maximum positive heat flux")
    return (lower, maximum if maximum > lower else lower * 10.0)


def add_chunked_mesh(plotter, mesh, chunk_size=50000, show_scalar_bar=False, **kwargs):
    """Add a mesh in <= chunk_size cell chunks to respect software-OpenGL texture limits."""
    first = bool(show_scalar_bar)
    if mesh.n_cells <= chunk_size:
        plotter.add_mesh(mesh, show_scalar_bar=first, **kwargs)
        return
    for start in range(0, mesh.n_cells, chunk_size):
        part = mesh.extract_cells(np.arange(start, min(start + chunk_size, mesh.n_cells)))
        plotter.add_mesh(part, show_scalar_bar=first, **kwargs)
        first = False


def head_heat_flux_meshes(geometry, q_parallel, alpha_deg=1.5, background_flux=0., resolution=160,
                          field_direction=None):
    """Surface meshes with q_perp [MW/m²] attached to top-face cells only."""
    meshes = head_surface_meshes(geometry, resolution)
    for key in ("graphite_top", "sample_top"):
        mesh = meshes[key]
        centers = mesh.cell_centers().points*1e-3
        mesh.cell_data["q_perp_MW_m2"] = geometry.heat_flux(
            centers[:, 0], centers[:, 1], q_parallel, alpha_deg, background_flux,
            field_direction=field_direction)/1e6
    return meshes


def add_head_directions(plotter, geometry, incoming, magnetic_direction=None,
                        strike_radius_offset=None, *, radial_direction=(1., 0., 0.),
                        annotation_side=(1.25, .8, 0.), origin_height_mm=0.,
                        common_origin=None, radial_label="Radial",
                        magnetic_label_fraction=1., magnetic_label_offset=(0., 0., 0.),
                        radial_center_mm=None, magnetic_center_mm=None):
    """Radial/field arrows and projected outer-strike radius, in display mm.

    incoming is the power-travel vector; magnetic_direction retains B's sign.
    strike_radius_offset is R_OSP - R_DiMES in meters. The dashed trace is a
    local constant-R projection, not a traced separatrix on the protrusion.
    """
    pv = _pv()
    span = geometry.head_diameter*1e3
    height = origin_height_mm+max(geometry.protrusion*1e3+1., 2.)
    # Place glyph centers beside the head in the default camera's screen plane.
    # The entire arrow, including its tip, stays beyond the graphite radius.
    side = np.asarray(annotation_side, float)
    radial = np.asarray(radial_direction, float)
    for vector in (side, radial):
        if vector.shape != (3,) or not np.all(np.isfinite(vector)) or np.linalg.norm(vector) == 0:
            raise ValueError("Annotation directions must be finite nonzero 3-vectors")
    side /= np.linalg.norm(side)
    radial /= np.linalg.norm(radial)
    rad_pos = (np.asarray(radial_center_mm, float) if radial_center_mm is not None
               else -.73*span*side+np.array([0., 0., height]))
    arrows = [(rad_pos, radial, radial_label, "#64dfff")]
    vector = incoming if magnetic_direction is None else np.asarray(magnetic_direction, float)
    vector = np.asarray(vector, float)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)) or np.linalg.norm(vector) == 0:
        raise ValueError("Magnetic direction must be a finite nonzero 3-vector")
    vector = vector/np.linalg.norm(vector)
    mag_pos = (np.asarray(magnetic_center_mm, float) if magnetic_center_mm is not None
               else .73*span*side+np.array([0., 0., height+1.]))
    arrows.append((mag_pos, vector, "Magnetic field", "#78efb2"))
    if common_origin is not None:
        common_origin = np.asarray(common_origin, float)
        if common_origin.shape != (3,) or not np.all(np.isfinite(common_origin)):
            raise ValueError("Common arrow origin must be a finite 3-vector in mm")
    magnetic_label_offset = np.asarray(magnetic_label_offset, float)
    if (magnetic_label_offset.shape != (3,) or not np.all(np.isfinite(magnetic_label_offset))
            or not np.isfinite(magnetic_label_fraction)):
        raise ValueError("Magnetic label placement must be finite")
    for index, (center, direction, label, color) in enumerate(arrows):
        length = span*.23
        origin = center-direction*length/2 if common_origin is None else common_origin
        plotter.add_mesh(pv.Arrow(start=origin, direction=direction, scale=length), color=color)
        label_position = origin+direction*length
        if index == 1:
            label_position = origin+direction*length*magnetic_label_fraction+magnetic_label_offset
        plotter.add_point_labels([label_position], [label], font_size=15,
                                text_color=color, shape_opacity=0, show_points=False,
                                always_visible=True)
    if strike_radius_offset is None:
        return
    if not np.isfinite(strike_radius_offset):
        raise ValueError("Strike radius offset must be finite")
    x = strike_radius_offset*1e3
    radius = span/2
    if abs(x) >= radius:
        plotter.add_text(f"OSP radius outside head: x = {x:+.2f} mm", position=(30, 190),
                         font_size=13, color="#64dfff")
        return
    half = np.sqrt(radius*radius-x*x)
    edges = np.linspace(-half, half, 39)
    for lo, hi in zip(edges[::2], edges[1::2]):
        yy = np.linspace(lo, hi, 12)
        xx = np.full_like(yy, x)
        zz, _ = geometry.height_and_slope(xx*1e-3, yy*1e-3)
        line = pv.lines_from_points(np.column_stack((xx, yy, zz*1e3+.08)))
        plotter.add_mesh(line, color="#64dfff", line_width=3, lighting=False)
    plotter.add_point_labels([[x, -half, .5]], ["OSP radius (projected)"], font_size=14,
                            text_color="#64dfff", shape_opacity=0,
                            show_points=False, always_visible=True)


def render_head_heat_flux(geometry, q_parallel, alpha_deg=1.5, background_flux=0.,
                          resolution=160, off_screen=False, screenshot=None,
                          field_direction=None, magnetic_direction=None,
                          strike_radius_offset=None, title=None, annotation=None,
                          show_directions=True):
    """Render local perpendicular flux q_perp on the head and button tops.

    q_parallel is the field-aligned INPUT [W/m²]. The displayed scalar is
    q_perp = q_parallel max(0, -b.n) times visibility, plus background [MW/m²].
    Neutral graphite/button sidewalls provide geometric context and are uncolored.
    field_direction is a downward power-travel vector, overriding alpha_deg for
    the optics. magnetic_direction independently preserves the signed B arrow.
    strike_radius_offset is the projected OSP radius relative to the head [m].
    Returns a live Plotter: call .show(), .screenshot(), or .close().
    """
    meshes = head_heat_flux_meshes(geometry, q_parallel, alpha_deg, background_flux, resolution,
                                   field_direction=field_direction)
    tops = [meshes["graphite_top"], meshes["sample_top"]]
    maximum = max(mesh.cell_data["q_perp_MW_m2"].max() for mesh in tops)
    p = _plotter(off_screen=off_screen)
    first = True
    for mesh in tops:
        # Software OpenGL can limit cell-color texture buffers to 65,536 values.
        # Split render actors without interpolating or changing the scalar data.
        for start in range(0, mesh.n_cells, 50000):
            part = mesh if mesh.n_cells <= 50000 else mesh.extract_cells(
                np.arange(start, min(start+50000, mesh.n_cells)))
            p.add_mesh(part, scalars="q_perp_MW_m2", preference="cell", cmap="inferno",
                       clim=(0, max(maximum, 1e-12)), lighting=False, show_scalar_bar=first,
                       scalar_bar_args=_bar("Perpendicular heat flux  q_perp [MW/m²]"))
            first = False
    for key, color in (("graphite_wall", "#384253"), ("sample_wall", "#9da8b8")):
        p.add_mesh(meshes[key], color=color, smooth_shading=True, specular=.25)
    p.add_text(title or "DiMES  /  perpendicular heat flux", position="upper_left", font_size=23, color="white")
    p.add_text(f"One {geometry.sample_diameter*1e3:g} mm button  /  grazing angle {alpha_deg:g}°  /  dimensions in mm\n"
               "Optical shadow included; sidewalls shown in neutral gray",
               position=(30, 130), font_size=13, color="#c3d2e9")
    if annotation:
        p.add_text(annotation, position=(30, 205), font_size=13, color="#ffd48b")
    if show_directions:
        a = np.radians(alpha_deg)
        incoming = geometry.incoming_direction(field_direction) if field_direction is not None else (0., np.cos(a), -np.sin(a))
        add_head_directions(p, geometry, incoming, magnetic_direction, strike_radius_offset)
    _camera(p, (0, 0, -geometry.head_depth*1e3*.22), geometry.head_diameter*1e3)
    if screenshot:
        p.screenshot(str(screenshot))
    return p


def head_temperature_grid(result, snapshot=-1):
    """Export actual clipped FV cells, cell-center K and material IDs (0 C, 1 W)."""
    pv = _pv()
    s = result.solver
    x, y = s.X[tuple(s.coords[:, :2].T)], s.Y[tuple(s.coords[:, :2].T)]
    dx = s.x_widths[s.coords[:, 0]]/2
    dy = s.y_widths[s.coords[:, 1]]/2
    vertices = np.stack([
        np.column_stack((x-dx, y-dy, s.lo)), np.column_stack((x+dx, y-dy, s.lo)),
        np.column_stack((x+dx, y+dy, s.lo)), np.column_stack((x-dx, y+dy, s.lo)),
        np.column_stack((x-dx, y-dy, s.hi)), np.column_stack((x+dx, y-dy, s.hi)),
        np.column_stack((x+dx, y+dy, s.hi)), np.column_stack((x-dx, y+dy, s.hi)),
    ], axis=1).reshape(-1, 3)*1e3
    cells = np.column_stack((np.full(len(x), 8), np.arange(len(vertices)).reshape(-1, 8)))
    grid = pv.UnstructuredGrid(cells.ravel(), np.full(len(x), pv.CellType.HEXAHEDRON, np.uint8), vertices)
    grid.cell_data["temperature_K"] = result.temperatures[snapshot]
    grid.cell_data["material_id"] = s.is_sample.astype(np.uint8)
    return grid


def render_head_temperature(result, snapshot=-1, resolution=160, off_screen=False,
                             screenshot=None):
    """Head + isolated button + central cross section; same K scale throughout.

    Smooth geometry uses nearest cell-center values within each material.
    The section shows the actual clipped-cell mesh. Returns a live Plotter.
    """
    s, g = result.solver, result.solver.geometry
    T = result.temperatures[snapshot]
    meshes = head_surface_meshes(g, resolution)
    centers = np.column_stack((s.X[tuple(s.coords[:, :2].T)],
                                s.Y[tuple(s.coords[:, :2].T)], s.z))*1e3
    for is_sample, keys in ((False, ("graphite_top", "graphite_wall")),
                             (True, tuple(key for key in meshes if key.startswith("sample_")))):
        ids = np.flatnonzero(s.is_sample == is_sample)
        tree = cKDTree(centers[ids])
        for key in keys:
            mesh = meshes[key]
            nearest = tree.query(mesh.cell_centers().points)[1]
            mesh.cell_data["temperature_K"] = T[ids[nearest]]
    p = _plotter(shape=(1, 3), off_screen=off_screen, window_size=(2100, 1000))
    clim = (float(T.min()), max(float(T.max()), float(T.min())+1))
    for panel, keys, title in (
        (0, tuple(meshes), "01 / DiMES head"),
        (1, tuple(key for key in meshes if key.startswith("sample_")), "02 / Tungsten button"),
    ):
        p.subplot(0, panel)
        for key in keys:
            p.add_mesh(meshes[key], scalars="temperature_K", preference="cell", cmap="inferno",
                       clim=clim, lighting=False, scalar_bar_args=_bar("Temperature [K]"))
        p.add_text(title, position="upper_left", font_size=19, color="white")
        span = g.head_diameter*1.2 if panel == 0 else g.sample_body_diameter*1.4
        _camera(p, (0, 0, -g.head_depth*1e3*.22) if panel == 0 else
                (g.sample_x*1e3, g.sample_y*1e3, -g.sample_depth*1e3*.45), span*1e3)
    p.subplot(0, 2)
    grid = head_temperature_grid(result, snapshot)
    # Cut through a column center: a plane exactly on disconnected FV cell
    # boundaries can be empty in VTK's cutter.
    section_x = s.x[np.argmin(abs(s.x-g.sample_x))]*1e3
    section = grid.slice(normal=(1, 0, 0), origin=(section_x, 0, 0))
    p.add_mesh(section, scalars="temperature_K", preference="cell", cmap="inferno", clim=clim,
               lighting=False, scalar_bar_args=_bar("Temperature [K]"))
    sample_section = section.threshold(.5, scalars="material_id")
    outline = sample_section.extract_surface(algorithm=None).clean(tolerance=1e-7, absolute=True).extract_feature_edges(
        boundary_edges=True, feature_edges=False, manifold_edges=False, non_manifold_edges=False)
    p.add_mesh(outline, color="#dce7f7", line_width=2)
    p.add_text(f"03 / Section at x={section_x:.2f} mm", position="upper_left", font_size=19, color="white")
    # Frame around the sample and adjacent graphite to reveal the depth gradient.
    center = np.array([section_x, g.sample_y*1e3, -g.sample_depth*1e3*.45])
    p.camera_position = [center+np.array([30, 0, 0]), center, (0, 0, 1)]
    p.enable_parallel_projection()
    p.camera.parallel_scale = max((g.sample_depth+g.protrusion)*1e3*.8,
                                 g.sample_body_diameter*1e3*.9)
    for panel in range(3):
        p.subplot(0, panel)
        p.add_text(f"t = {result.snapshot_times[snapshot]:g} s  /  cell-center temperature\n"
                   "Geometry in mm; no vertical exaggeration",
                   position=(15, 135), font_size=11, color="#c3d2e9")
    if screenshot:
        p.screenshot(str(screenshot))
    return p
