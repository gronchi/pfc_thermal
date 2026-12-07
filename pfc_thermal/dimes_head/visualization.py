"""3D physical-height head views and temperature cross sections."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def plot_head_heat_flux(geometry, q_parallel, alpha_deg=1.5,
                        background_flux=0., resolution=201, save_path=None):
    """Plot the physical ramp/cap and its downstream optical shadow [MW/m²]."""
    x = np.linspace(-geometry.head_diameter/2, geometry.head_diameter/2, resolution)
    X, Y = np.meshgrid(x, x)
    Z, _ = geometry.height_and_slope(X, Y)
    q = geometry.heat_flux(X, Y, q_parallel, alpha_deg, background_flux)/1e6
    inside = X**2+Y**2 <= (geometry.head_diameter/2)**2
    norm = Normalize(0, max(float(q[inside].max()), 1e-12))
    colors = plt.get_cmap("inferno")(norm(q))
    colors[~inside, 3] = 0
    # Separate surfaces avoid drawing a spurious ramp across the button rim.
    button = geometry.sample_mask(X, Y)
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    for mask in (inside & ~button,):
        ax.plot_surface(X*1e3, Y*1e3, np.where(mask, Z*1e3, np.nan),
                        facecolors=colors, rstride=1, cstride=1, shade=False,
                        linewidth=0, antialiased=False)
    theta = np.linspace(0, 2*np.pi, 181)
    radius = geometry.sample_diameter/2
    rr, tt = np.meshgrid(np.linspace(0, radius*.999999, 41), theta)
    sx, sy = geometry.sample_x+rr*np.cos(tt), geometry.sample_y+rr*np.sin(tt)
    sz, _ = geometry.height_and_slope(sx, sy)
    sq = geometry.heat_flux(sx, sy, q_parallel, alpha_deg, background_flux)/1e6
    ax.plot_surface(sx*1e3, sy*1e3, sz*1e3, facecolors=plt.get_cmap("inferno")(norm(sq)),
                    rstride=1, cstride=1, shade=False, linewidth=0, antialiased=False)
    xx, yy = geometry.sample_x+radius*np.cos(theta), geometry.sample_y+radius*np.sin(theta)
    # Limit from inside the footprint for the cylinder's exposed wall.
    zz, _ = geometry.height_and_slope(geometry.sample_x+.999999*radius*np.cos(theta),
                                     geometry.sample_y+.999999*radius*np.sin(theta))
    wall = [[(xx[i]*1e3, yy[i]*1e3, 0), (xx[i+1]*1e3, yy[i+1]*1e3, 0),
             (xx[i+1]*1e3, yy[i+1]*1e3, zz[i+1]*1e3), (xx[i]*1e3, yy[i]*1e3, zz[i]*1e3)]
            for i in range(len(theta)-1)]
    ax.add_collection3d(Poly3DCollection(wall, facecolors="0.5", linewidths=0))
    ax.set(xlabel="Radial x [mm]", ylabel="Toroidal y [mm]", zlabel="Height [mm]",
           title=f"Perpendicular surface heat flux q⊥; incoming field along +y, α={alpha_deg:g}°")
    ax.set_box_aspect((1, 1, .22))
    ax.view_init(elev=32, azim=-125)
    fig.colorbar(ScalarMappable(norm=norm, cmap="inferno"), ax=ax, shrink=.65,
                 label="q⊥ [MW/m²]; gray wall uncolored")
    if save_path:
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


def plot_head_temperature(result, snapshot=-1, save_path=None):
    """Figure-10-style full head, sample close-up and central y-height section.

    Colors are adjacent cell-center temperatures, not reconstructed face values.
    No geometric vertical exaggeration in the section or the button close-up.
    """
    s = result.solver
    T = result.temperatures[snapshot]
    sample = s.is_sample
    norm = Normalize(float(T.min()), max(float(T.max()), float(T.min())+1))
    cmap = plt.get_cmap("inferno")
    fig = plt.figure(figsize=(16, 5))
    ax = fig.add_subplot(131, projection="3d")
    zoom = fig.add_subplot(132, projection="3d")
    section = fig.add_subplot(133)
    for target, only_sample in ((ax, False), (zoom, True)):
        polys, values = [], []
        for row in s.faces:
            c = int(row[0])
            if only_sample and not sample[c]:
                continue
            if not only_sample and row[2] != 0:
                continue
            _, area, kind, x, y, z, nx, ny, nz = row
            i, j = s.coords[c, :2]
            dx, dy = s.x_widths[i]/2, s.y_widths[j]/2
            if nz:
                zl = zh = z
                if nz > 0 and sample[c] and z >= -1e-12:
                    g = s.geometry
                    zl, zh = np.clip((np.array([y-dy, y+dy])-g.sample_y+g.sample_diameter/2)
                                     *np.tan(np.radians(g.tilt_deg)), 0, g.protrusion)
                points = [(x-dx, y-dy, zl), (x+dx, y-dy, zl),
                          (x+dx, y+dy, zh), (x-dx, y+dy, zh)]
            elif nx:
                h = area/(4*dy)
                points = [(x, y-dy, z-h), (x, y+dy, z-h), (x, y+dy, z+h), (x, y-dy, z+h)]
            else:
                h = area/(4*dx)
                points = [(x-dx, y, z-h), (x+dx, y, z-h), (x+dx, y, z+h), (x-dx, y, z+h)]
            polys.append(np.asarray(points)*1e3)
            values.append(T[c])
        if only_sample:
            # Embedded sample sides are internal interfaces in the coupled
            # mesh, but belong on the isolated button view.
            for a, b in zip(s.e1, s.e2):
                if sample[a] == sample[b]:
                    continue
                c, other = (a, b) if sample[a] else (b, a)
                i, j, _ = s.coords[c]
                oi, oj, _ = s.coords[other]
                x, y = s.X[i, j], s.Y[i, j]
                low, high = max(s.lo[c], s.lo[other]), min(s.hi[c], s.hi[other])
                dx, dy = s.x_widths[i]/2, s.y_widths[j]/2
                if oi == i and oj == j:
                    # Horizontal annular shoulder against the retaining lip.
                    z = -s.geometry.lip_depth
                    points = [(x-dx, y-dy, z), (x+dx, y-dy, z),
                              (x+dx, y+dy, z), (x-dx, y+dy, z)]
                elif oi != i:
                    x += np.sign(oi-i)*dx
                    points = [(x, y-dy, low), (x, y+dy, low), (x, y+dy, high), (x, y-dy, high)]
                else:
                    y += np.sign(oj-j)*dy
                    points = [(x-dx, y, low), (x+dx, y, low), (x+dx, y, high), (x-dx, y, high)]
                polys.append(np.asarray(points)*1e3)
                values.append(T[c])
        target.add_collection3d(Poly3DCollection(polys, facecolors=cmap(norm(values)), linewidths=0))
        g = s.geometry
        r = g.sample_body_diameter/2+s.dx if only_sample else g.head_diameter/2
        target.set_xlim((g.sample_x if only_sample else 0)*1e3-r*1e3,
                        (g.sample_x if only_sample else 0)*1e3+r*1e3)
        target.set_ylim((g.sample_y if only_sample else 0)*1e3-r*1e3,
                        (g.sample_y if only_sample else 0)*1e3+r*1e3)
        target.set_zlim(-g.sample_depth*1e3 if only_sample else -.2, max(g.protrusion*1e3, .1))
        target.set(xlabel="x [mm]", ylabel="y [mm]", zlabel="Height [mm]")
        target.set_box_aspect((2*r, 2*r, g.sample_depth+g.protrusion) if only_sample else (1, 1, .22))
        target.view_init(elev=30, azim=-125)
        if not only_sample:
            target.set_zticks([0, .5, 1.])
    ax.set_title("Coupled head: exposed surfaces")
    zoom.set_title("Button surface and sides")
    i = int(np.argmin(abs(s.x-s.geometry.sample_x)))
    # Draw clipped cell rectangles, preserving the physical height coordinate.
    from matplotlib.collections import PolyCollection
    polys, values = [], []
    for c, (ii, j, k) in enumerate(s.coords):
        if ii == i:
            y, dy = s.y[j], s.y_widths[j]/2
            polys.append(np.array([(y-dy, s.lo[c]), (y+dy, s.lo[c]),
                                   (y+dy, s.hi[c]), (y-dy, s.hi[c])])*1e3)
            values.append(T[c])
    section.add_collection(PolyCollection(polys, facecolors=cmap(norm(values)), linewidths=0))
    section.autoscale_view()
    section.set_aspect("equal")
    section.set(xlabel="y [mm]", ylabel="Height [mm]", title=f"Section at x={s.x[i]*1e3:.2f} mm")
    fig.suptitle(f"t={result.snapshot_times[snapshot]:g} s; cell-center temperature")
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=[ax, zoom, section], shrink=.7, label="Temperature [K]")
    if save_path:
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig
