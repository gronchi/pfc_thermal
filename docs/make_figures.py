"""Generate the manual's vector schematics. Run from any working directory."""

from pathlib import Path
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Arc, Circle, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pfc_thermal.geometry import SampleGeometry
from pfc_thermal.dimes_head.geometry import DiMESHeadGeometry
from pfc_thermal.dimes_head.section import plot_button_section

OUT = Path(__file__).resolve().parent / "figures"
INK, TEAL, ORANGE, GRAY = "#17324d", "#087f8c", "#cf6827", "#657580"
PALE, HOLDER = "#e6f1f4", "#e0e4e7"
# Use the same Roman faces as the manual's lmodern package when TeX is installed.
try:
    for style in ("regular", "bold", "italic", "bolditalic"):
        font = subprocess.check_output(
            ["kpsewhich", f"lmroman10-{style}.otf"], text=True
        ).strip()
        if font:
            font_manager.fontManager.addfont(font)
    _FONT_FAMILY = "Latin Modern Roman"
except (FileNotFoundError, subprocess.CalledProcessError):
    _FONT_FAMILY = "DejaVu Serif"

plt.rcParams.update({
    "font.family": _FONT_FAMILY, "font.size": 11,
    "mathtext.fontset": "cm",
    "text.color": INK, "axes.labelcolor": INK,
    "svg.fonttype": "path", "pdf.fonttype": 3,
    "savefig.facecolor": "white",
})
PNG_DIR = None


def arrow(ax, start, end, color=INK, both=False, **kwargs):
    ax.annotate("", xy=end, xytext=start, arrowprops={
        "arrowstyle": "<->" if both else "-|>", "color": color,
        "lw": 1.5, "mutation_scale": 13, **kwargs,
    })


def label(ax, x, y, text, **kwargs):
    ax.text(x, y, text, ha="center", va="center", **kwargs)


def panel(ax, title, limits):
    ax.set_aspect("equal")
    ax.set_xlim(*limits[0])
    ax.set_ylim(*limits[1])
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=12)


def save(fig, stem):
    if PNG_DIR is not None:
        PNG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(PNG_DIR / f"{stem}.png", bbox_inches="tight", dpi=180)
    else:
        OUT.mkdir(exist_ok=True)
        fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight",
                    metadata={"Creator": "DiMES docs/make_figures.py"})
    plt.close(fig)
    print(stem)


def geometry():
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5))
    for ax, title in zip(axes, ("a  Circular button", "b  Rectangular coupon")):
        panel(ax, title, ((-1.85, 1.85), (-1.65, 1.75)))
        arrow(ax, (0, 0), (1.58, 0))
        arrow(ax, (0, 0), (0, 1.5))
        label(ax, 1.56, -.22, "$x$ · radial", fontsize=10)
        label(ax, .52, 1.48, "$y$ · toroidal", fontsize=10)
        ax.plot(0, 0, "o", ms=4, color=INK)
        label(ax, -.24, -.19, "$(0,0)$", fontsize=10)
    axes[0].add_patch(Circle((0, 0), 1, fc=PALE, ec=TEAL, lw=2, zorder=-1))
    arrow(axes[0], (-1, -1.25), (1, -1.25), both=True)
    label(axes[0], 0, -1.47, "$D=2R$")
    axes[1].add_patch(Rectangle((-.95, -.7), 1.9, 1.4,
                               fc=PALE, ec=TEAL, lw=2, zorder=-1))
    arrow(axes[1], (-.95, -1.06), (.95, -1.06), both=True)
    label(axes[1], 0, -1.29, "$W$ · width")
    arrow(axes[1], (-1.25, -.7), (-1.25, .7), both=True)
    label(axes[1], -1.5, 0, "$L$", rotation=90)
    fig.text(.5, .02, "Plan view at z = 0   •   Both solids extend to depth z = H",
             ha="center", fontsize=11, color=GRAY)
    fig.subplots_adjust(wspace=.18, bottom=.12)
    save(fig, "geometry_plan")


def tilt():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    panel(ax, "a  Local orientation in the y–z plane",
          ((-2.2, 2.35), (-1.35, 1.65)))
    alpha, beta = np.deg2rad(18), np.deg2rad(25)
    xx = np.array([-1.85, 1.85])
    ax.plot(xx, xx*np.tan(beta), color=TEAL, lw=3)
    ax.plot([-2, 2], [0, 0], color=GRAY, lw=1, ls="--")
    label(ax, -1.22, -.1, "floor reference", fontsize=9)
    arrow(ax, (-1.8, 1.8*np.tan(alpha)), (1.65, -1.65*np.tan(alpha)),
          color=ORANGE)
    label(ax, -1.1, 1.13, r"incoming $\hat{b}$, $q_\parallel$", color=ORANGE)
    arrow(ax, (0, 0), (-np.sin(beta), np.cos(beta)), color=TEAL)
    label(ax, -.64, .88, r"$\hat{n}$", color=TEAL)
    ax.add_patch(Arc((0, 0), 2.2, 2.2, theta1=-18, theta2=0,
                     color=ORANGE, lw=1.3))
    ax.add_patch(Arc((0, 0), 1.45, 1.45, theta1=0, theta2=25,
                     color=TEAL, lw=1.3))
    label(ax, 1.4, -.21, r"$\alpha_B$", color=ORANGE)
    label(ax, .95, .24, r"$+\beta$", color=TEAL)
    label(ax, .95, .94, "local tangent", color=TEAL, fontsize=10)
    arrow(ax, (1.75, -.7), (2.25, -.7))
    arrow(ax, (1.75, -.7), (1.75, -1.2))
    label(ax, 2.25, -.5, "$+y$", fontsize=9)
    label(ax, 1.48, -1.12, "$+z$", fontsize=9)
    ax = axes[1]
    panel(ax, "b  Rooftop incidence map", ((-2.25, 2.25), (-1.35, 1.65)))
    ax.plot([-1.8, 0, 1.8], [.15, .95, .15], color=TEAL, lw=3)
    ax.plot([0, 0], [-.7, 1.14], color=GRAY, ls=":", lw=1)
    label(ax, -1.05, .85, r"$+\beta_0$", color=TEAL)
    label(ax, 1.05, .85, r"$-\beta_0$", color=TEAL)
    arrow(ax, (-1.9, 1.57), (1.5, 1.22), color=ORANGE)
    label(ax, .1, 1.7, "incoming field direction", color=ORANGE, fontsize=10)
    ax.add_patch(Rectangle((-1.8, -.7), 3.6, .5, fc=PALE, ec=TEAL, lw=1.5))
    label(ax, 0, -.45, "extruded thermal domain", fontsize=10)
    label(ax, -1.02, -.98, "$y<0$")
    label(ax, 1.02, -.98, r"$y\geq 0$")
    fig.text(.5, .035,
             r"$q_{\perp,\mathrm{raw}}=q_\parallel\,"
             r"\max[0,\sin(\alpha_B+\beta(y))]\,f(x,y)$",
             ha="center", fontsize=14)
    fig.subplots_adjust(wspace=.13, bottom=.17)
    save(fig, "tilt_projection")


def boundaries():
    fig, ax = plt.subplots(figsize=(10.4, 5.5))
    panel(ax, "Heat exchange on the extruded sample",
          ((-2.5, 9.3), (-3.8, 2.1)))
    for rect in [(-.75, -2.65, .5, 2.95), (6.6, -2.65, .5, 2.95),
                 (-.75, -3.15, 7.85, .5)]:
        ax.add_patch(Rectangle(rect[:2], *rect[2:], fc=HOLDER, ec=GRAY, lw=1))
    ax.add_patch(Rectangle((0, -2.25), 6, 2.25, fc=PALE, ec=TEAL, lw=2))
    label(ax, 3, -1.1, "sample\n$k(T)$, $c_p(T)$, fixed cell mass", fontsize=13,
          linespacing=1.6)
    for x in (1.2, 2, 2.8):
        arrow(ax, (x, 1.5), (x, .08), color=ORANGE)
    label(ax, 2, 1.85, r"applied $q_\perp$", color=ORANGE)
    for x in (4.2, 5):
        arrow(ax, (x, .08), (x, 1.48), color=TEAL)
    label(ax, 4.65, 1.85, r"radiation to $T_\mathrm{vessel}$", color=TEAL)
    arrow(ax, (6.02, -.9), (7.6, -.9), color=TEAL)
    label(ax, 8, -.34, "side loss", color=TEAL)
    label(ax, 8, -1.43, "gap radiation\n+ contact", color=TEAL, linespacing=1.5)
    arrow(ax, (3, -2.27), (3, -2.95), color=TEAL)
    label(ax, 3, -3.48, r"bottom loss to graphite at $T_\mathrm{graphite}$",
          color=TEAL)
    arrow(ax, (-1.3, 0), (-1.3, -2.25), both=True)
    label(ax, -1.62, -1.12, "$H$")
    label(ax, -.8, .62, "top: $z=0$", fontsize=10)
    label(ax, -1.32, -2.32, "bottom: $z=H$", fontsize=10)
    arrow(ax, (7.7, 1.65), (8.8, 1.65))
    arrow(ax, (7.7, 1.65), (7.7, .55))
    label(ax, 8.83, 1.92, "$+y$", fontsize=10)
    label(ax, 8.03, .62, "$+z$", fontsize=10)
    arrow(ax, (6.0, -.35), (6.6, -.35), both=True)
    label(ax, 6.3, .25, r"$\delta$", color=GRAY)
    fig.subplots_adjust(left=.02, right=.98, top=.9, bottom=.03)
    save(fig, "thermal_boundaries")


def finite_volume():
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.9))
    ax = axes[0]
    panel(ax, "a  Circular cut cells · plan view",
          ((-1.4, 1.4), (-1.45, 1.45)))
    geom = SampleGeometry(diameter_mm=2000.0, thickness_mm=200.0, nx=9, ny=9, nz=1)
    circle = Circle((0, 0), 1, fc=PALE, ec=TEAL, lw=2)
    ax.add_patch(circle)
    for edge in np.linspace(-1, 1, 10):
        for line in (ax.plot([edge, edge], [-1, 1], color=GRAY, lw=.6)[0],
                     ax.plot([-1, 1], [edge, edge], color=GRAY, lw=.6)[0]):
            line.set_clip_path(circle)
    active = geom.mask_2d
    ax.scatter(geom.centroid_x[active], geom.centroid_y[active], s=7, color=INK)
    ax.add_patch(Arc((0, 0), 2, 2, theta1=28, theta2=51, color=ORANGE, lw=4))
    label(ax, .95, 1.2, "true arc", color=ORANGE, fontsize=10)
    label(ax, 0, -1.22, "dots: physical area centroids", fontsize=10)
    ax = axes[1]
    panel(ax, "b  Boundary face reconstruction",
          ((-.45, 4.4), (-2.1, 2.7)))
    ax.add_patch(Rectangle((0, -1.6), 3.6, 2.8, fc=PALE, ec=GRAY, lw=1))
    ax.plot([0, 3.6], [1.2, 1.2], color=TEAL, lw=2.5)
    ax.plot([1.8], [1.2], "o", color=TEAL, ms=7)
    ax.plot([1.8], [-.2], "o", color=INK, ms=7)
    label(ax, 2.65, 1.48, "$T_f$ · face", color=TEAL, fontsize=10)
    label(ax, 2.7, -.2, "$T_i$ · cell", fontsize=10)
    arrow(ax, (.65, -.2), (.65, 1.2), both=True)
    label(ax, .32, .5, "$d_f$")
    arrow(ax, (1.8, 1.22), (1.8, 2.3), color=ORANGE)
    label(ax, 1.8, 2.55, r"$q_\mathrm{out}=q_\mathrm{loss}-q_\mathrm{incident}$",
          color=ORANGE, fontsize=11)
    label(ax, 1.8, -1.06, r"$T_f=T_i-\dfrac{d_f}{k(T_i)}q_\mathrm{out}$", fontsize=13)
    label(ax, 1.8, -1.94, "face temperature closes the boundary law", fontsize=9)
    fig.subplots_adjust(wspace=.18, bottom=.05)
    save(fig, "finite_volume")


def button_section():
    fig = plot_button_section(DiMESHeadGeometry())
    fig.axes[0].set_title("")
    save(fig, "button_section")


def write_version_tex():
    """Write docs/version.tex from pfc_thermal.__version__ for LaTeX manual sync."""
    from pfc_thermal import __version__
    (Path(__file__).resolve().parent / "version.tex").write_text(
        f"% Auto-generated by docs/make_figures.py from pfc_thermal.__version__\n"
        f"\\newcommand{{\\pfcversion}}{{{__version__}}}\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--png-dir", type=Path, default=None,
                        help="Export PNG schematics to this directory (for Sphinx HTML) instead of PDF.")
    args = parser.parse_args()
    PNG_DIR = args.png_dir
    write_version_tex()
    geometry()
    tilt()
    boundaries()
    finite_volume()
    button_section()
