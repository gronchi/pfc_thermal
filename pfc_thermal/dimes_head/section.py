"""Exact dimensioned central y-height sections of the parametric button."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Arc


def button_section_vertices(geometry):
    """Counterclockwise/cyclic polygon in local (y, height), in meters.

    The polygon includes the true ramp/cap intersection, not a thermal mesh.
    y=0 passes through the sample axis, at x=sample_x.
    """
    g = geometry
    rn, rb = g.sample_diameter/2, g.sample_body_diameter/2
    slope = np.tan(np.radians(g.tilt_deg))
    top = [(-rn, 0.)]
    if slope and 0 < g.protrusion < 2*rn*slope:
        top.append((-rn+g.protrusion/slope, g.protrusion))
    top.append((rn, min(g.protrusion, 2*rn*slope)))
    return np.asarray(top+[(rn, -g.lip_depth), (rb, -g.lip_depth),
                           (rb, -g.sample_depth), (-rb, -g.sample_depth),
                           (-rb, -g.lip_depth), (-rn, -g.lip_depth)])


def plot_button_section(geometry, save_path=None, ax=None):
    """Draw the true-scale central section, graphite lip, and dimensions [mm]."""
    g = geometry
    if ax is None:
        fig, ax = plt.subplots(figsize=(11, 8))
    else:
        fig = ax.figure
        ax.clear()
    rn, rb = g.sample_diameter*500, g.sample_body_diameter*500
    lip, depth = g.lip_depth*1e3, g.sample_depth*1e3
    outline = button_section_vertices(g)*1e3
    top = outline[:, 1].max()
    scale = max(2*rb, depth, top, 1.)
    margin = scale*.3
    outer = np.sqrt((g.head_diameter/2)**2-g.sample_x**2)*1e3
    left = max(-outer-g.sample_y*1e3, -rb-margin)
    right = min(outer-g.sample_y*1e3, rb+margin)
    bottom = -min(g.head_depth*1e3, depth+scale*.17)
    graphite = [
        [(left, 0), (-rn, 0), (-rn, -lip), (-rb, -lip), (-rb, bottom), (left, bottom)],
        [(rn, 0), (right, 0), (right, bottom), (rb, bottom), (rb, -lip), (rn, -lip)],
    ]
    for polygon in graphite:
        ax.add_patch(Polygon(polygon, facecolor="#e5e9ed", edgecolor="#64717d",
                              linewidth=1.3, hatch="///", zorder=1))
    ax.add_patch(Polygon(outline, facecolor="#bed7ed", edgecolor="#1e4d75", linewidth=2, zorder=3))
    ax.axhline(0, color="#738293", linestyle=(0, (5, 4)), linewidth=.8, zorder=0)
    ax.axvline(0, color="#738293", linestyle=(0, (5, 4)), linewidth=.7, zorder=4)
    ax.text(0, -(lip+depth)/2, "W button", ha="center", va="center", color="#173e5b", fontsize=12)
    ax.text(0, bottom-scale*.06, "Rear: Ta foil / ceramic holders / thermocouple\nNo rear contact to graphite",
             ha="center", va="top", color="#46586b", fontsize=10)
    ax.annotate("Graphite retaining lip", xy=((rn+rb)/2, -lip*.5),
                 xytext=(right+scale*.08, -lip-scale*.18), ha="left", va="center",
                 fontsize=10, color="#46586b", arrowprops=dict(arrowstyle="-", color="#64717d"))

    def horizontal(a, b, height, label):
        ax.annotate("", xy=(a, height), xytext=(b, height),
                     arrowprops=dict(arrowstyle="<->", color="#34495e", shrinkA=0, shrinkB=0))
        ax.text((a+b)/2, height+scale*.035, label, ha="center", va="bottom", fontsize=10, color="#34495e")

    def vertical(x, low, high, label):
        ax.annotate("", xy=(x, low), xytext=(x, high),
                     arrowprops=dict(arrowstyle="<->", color="#34495e", shrinkA=0, shrinkB=0))
        ax.text(x-scale*.035, (low+high)/2, label, rotation=90,
                 ha="right", va="center", fontsize=10, color="#34495e")

    dimtop = top+scale*.2
    horizontal(-rn, rn, dimtop, f"Neck Ø {2*rn:g} mm")
    for y in (-rn, rn):
        ax.plot([y, y], [top+scale*.025, dimtop+scale*.03], color="#9aa8b4", linewidth=.7)
    dimbottom = bottom-scale*.29
    horizontal(-rb, rb, dimbottom, f"Body Ø {2*rb:g} mm")
    for y in (-rb, rb):
        ax.plot([y, y], [-depth-scale*.03, dimbottom-scale*.02], color="#9aa8b4", linewidth=.7)
    dimx = left-scale*.12
    vertical(dimx, -lip, 0, f"{lip:g} mm")
    vertical(dimx, -depth, -lip, f"{depth-lip:g} mm")
    vertical(dimx-scale*.2, -depth, 0, f"Total {depth:g} mm")
    for height in (0, -lip, -depth):
        ax.plot([dimx-scale*.23, -rb-scale*.03], [height, height], color="#9aa8b4", linewidth=.7)
    if top:
        x = right+scale*.12
        # Witness lines tie the dimension to the cap and graphite datum.
        # The lip callout sits below it, so its leader cannot cross the arrows.
        for height in (0., top):
            ax.plot([rn+scale*.025, x+scale*.04], [height, height],
                     color="#9aa8b4", linewidth=.7)
        ax.annotate("", xy=(x, 0), xytext=(x, top),
                     arrowprops=dict(arrowstyle="<->", color="#34495e", shrinkA=0, shrinkB=0))
        ax.text(x+scale*.06, top/2, f"Rise {top:g} mm", rotation=90, ha="left", va="center", fontsize=10)
    if g.tilt_deg and g.protrusion:
        radius = min(rn*.65, g.protrusion*1e3/np.tan(np.radians(g.tilt_deg))*.8)
        ax.add_patch(Arc((-rn, 0), 2*radius, 2*radius, theta1=0, theta2=g.tilt_deg,
                          color="#1e4d75", zorder=5))
        ax.text(-rn+radius*.95, scale*.045, f"{g.tilt_deg:g}°", color="#1e4d75", fontsize=11,
                 ha="left", va="bottom", zorder=6)
    ax.set_title("Parametric DiMES button — central section", fontsize=16, loc="left", pad=18)
    ax.set(xlabel="Toroidal position relative to button axis [mm]", ylabel="Height above graphite [mm]")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(dimx-scale*.35, right+scale*.62)
    ax.set_ylim(dimbottom-scale*.14, dimtop+scale*.14)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#607080")
    if save_path:
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig


def interactive_button_section(geometry, save_callback=None):
    """Live Matplotlib sliders for dimensions and tilt; invalid combinations flagged."""
    from dataclasses import replace
    from matplotlib.widgets import Slider, Button
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_axes((.1, .4, .83, .54))
    plot_button_section(geometry, ax=ax)
    fields = [("sample_diameter_mm", "Neck diameter [mm]", 1., geometry.head_diameter_mm * 0.8),
              ("sample_body_diameter_mm", "Body diameter [mm]", 1., geometry.head_diameter_mm * 0.9),
              ("sample_depth_mm", "Total embedded depth [mm]", .2, geometry.head_depth_mm),
              ("lip_depth_mm", "Lip depth [mm]", .1, geometry.head_depth_mm * 0.99),
              ("tilt_deg", "Tilt [deg]", 0., 79.),
              ("protrusion_mm", "Protrusion cap [mm]", 0., max(5., geometry.protrusion_mm * 2.0))]
    sliders = {}
    for index, (name, label, low, high) in enumerate(fields):
        sliders[name] = Slider(fig.add_axes((.31, .30-index*.043, .58, .022)),
                               label, low, high, valinit=getattr(geometry, name))
    message = fig.text(.12, .018, "", color="#b33b33", fontsize=10)
    current = [geometry]

    def update(_):
        try:
            candidate = replace(geometry, **{name: sliders[name].val for name, _, _, _ in fields})
        except ValueError as error:
            message.set_text(str(error))
        else:
            current[0] = candidate
            message.set_text("")
            plot_button_section(candidate, ax=ax)
        fig.canvas.draw_idle()

    for slider in sliders.values():
        slider.on_changed(update)
    save = None
    if save_callback:
        save = Button(fig.add_axes((.77, .005, .12, .032)), "Save geometry")
        save.on_clicked(lambda _: save_callback(current[0]))
    # Keep widgets alive for the lifetime of the figure.
    fig._button_widgets = (sliders, save)
    return fig
