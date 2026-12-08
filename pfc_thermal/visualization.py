"""
Visualization and plotting module for DiMES thermal simulations.

Generates publication-quality figures:
- Time history of peak/mean surface and bottom temperatures with melt line
- 2D surface temperature maps (circular or square cross section) centered at (0,0)
- Depth profiles T(z) across time snapshots
- Energy balance breakdown (plasma input vs radiation vs graphite loss vs stored heat)
- Comprehensive multi-panel overview dashboard
"""

from typing import Optional
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from .solver_3d import SimulationResult


def setup_plot_style():
    """Apply clean, modern styling for scientific figures."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 14,
        "lines.linewidth": 2.0,
        "grid.alpha": 0.4,
        "grid.linestyle": ":",
    })


def plot_temperature_history(result: SimulationResult,
                             save_path: Optional[str] = None,
                             show: bool = False) -> plt.Figure:
    """Plot time evolution of peak surface, average surface, and bottom temperatures."""
    setup_plot_style()
    fig, ax1 = plt.subplots(figsize=(9, 5.5))

    time = result.time
    T_max = result.T_max_surface
    T_mean = result.T_mean_surface
    T_bot = result.T_bottom_center

    # Convert to Celsius for secondary axis
    ax1.plot(time, T_max, color="#d32f2f", label="Peak Surface T (x, y)")
    ax1.plot(time, T_mean, color="#e65100", linestyle="--", label="Mean Surface T")
    ax1.plot(time, T_bot, color="#1976d2", linestyle="-.", label="Bottom Center T (z=H)")

    # Melting line
    Tm = result.material.melting_point
    ax1.axhline(Tm, color="#b71c1c", linestyle=":", linewidth=1.5,
                label=f"{result.material.name} Melt Limit ({Tm:.0f} K)")

    ax1.set_xlabel("Time [s]")
    ax1.set_ylabel("Temperature [K]")
    ax1.set_title(
        f"DiMES Thermal Evolution: {result.material.name} ({result.geometry.cross_section.capitalize()})\n"
        f"Tilt: {result.geometry.toroidal_tilt_deg}° | Peak T: {result.peak_temperature:.1f} K "
        f"{'[MELTING THRESHOLD REACHED]' if result.melted else '[BELOW MELTING THRESHOLD]'}"
    )
    ax1.grid(True)

    # Right axis: heat flux input
    ax2 = ax1.twinx()
    q_MW = result.q_plasma_history / 1e6
    ax2.fill_between(time, q_MW, color="#ff9800", alpha=0.15, label="Incident Heat Flux (MW/m²)")
    ax2.plot(time, q_MW, color="#f57c00", linewidth=1.0, alpha=0.7)
    ax2.set_ylabel("Peak Heat Flux [MW/m²]", color="#e65100")
    ax2.tick_params(axis="y", labelcolor="#e65100")

    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", framealpha=0.9)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_surface_temperature_map(result: SimulationResult,
                                 snapshot_idx: int = -1,
                                 save_path: Optional[str] = None,
                                 show: bool = False) -> plt.Figure:
    """Plot 2D surface temperature distribution T(x, y) at a given snapshot."""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(7.5, 6.5))

    snap_t = result.snapshot_times[snapshot_idx]
    T_surf = result.snapshots_surface[snapshot_idx]
    geo = result.geometry

    # Convert coordinates to millimeters
    X_mm = geo.X * 1e3
    Y_mm = geo.Y * 1e3

    # Use masked array for circular geometry
    T_masked = np.ma.masked_where(~geo.mask_2d, T_surf)

    # Heatmap contour
    cmap = plt.cm.inferno
    levels = 40
    cf = ax.contourf(X_mm, Y_mm, T_masked, levels=levels, cmap=cmap)
    cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Surface Temperature [K]")

    # Overlay sample boundary outline
    if geo.cross_section == "circular":
        radius_mm = (geo.diameter / 2.0) * 1e3
        circ = Circle((0, 0), radius_mm, fill=False, edgecolor="white", linewidth=2.0, linestyle="--")
        ax.add_patch(circ)
        ax.set_xlim(-radius_mm * 1.15, radius_mm * 1.15)
        ax.set_ylim(-radius_mm * 1.15, radius_mm * 1.15)
    else:
        w_mm = geo.width * 1e3
        l_mm = geo.length * 1e3
        rect = Rectangle((-w_mm / 2, -l_mm / 2), w_mm, l_mm, fill=False, edgecolor="white", linewidth=2.0, linestyle="--")
        ax.add_patch(rect)
        ax.set_xlim(-w_mm * 0.6, w_mm * 0.6)
        ax.set_ylim(-l_mm * 0.6, l_mm * 0.6)

    # Center marker at (0, 0)
    ax.plot(0, 0, marker="+", markersize=12, color="cyan", markeredgewidth=2, label="Sample Center (0,0)")

    ax.set_xlabel("Radial Coordinate X [mm] (Major Radius)")
    ax.set_ylabel("Toroidal Coordinate Y [mm]")
    ax.set_title(f"Surface Temperature Map at t = {snap_t:.2f} s\n(Surrounded by Graphite Holder in Vacuum)")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", framealpha=0.8)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_depth_profiles(result: SimulationResult,
                        save_path: Optional[str] = None,
                        show: bool = False) -> plt.Figure:
    """Plot temperature versus depth z at different time snapshots."""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(8, 5.5))

    geo = result.geometry
    z_mm = geo.z * 1e3
    i_mid = geo.nx // 2
    j_mid = geo.ny // 2

    # Select up to 6 evenly spaced snapshots
    num_snaps = len(result.snapshot_times)
    select_indices = np.linspace(0, num_snaps - 1, min(6, num_snaps), dtype=int)

    colors = plt.cm.viridis(np.linspace(0.1, 0.95, len(select_indices)))

    for idx, c in zip(select_indices, colors):
        t = result.snapshot_times[idx]
        T_3d = result.snapshots_3d[idx]
        # Depth profile at center (i_mid, j_mid)
        T_depth = T_3d[i_mid, j_mid, :]
        ax.plot(z_mm, T_depth, color=c, marker="o", markersize=4, label=f"t = {t:.2f} s")

    ax.set_xlabel("Depth into Sample z [mm] (0 = Top Plasma Surface)")
    ax.set_ylabel("Temperature [K]")
    ax.set_title(f"Internal Depth Temperature Profiles: {result.material.name}\nSample Center (x=0, y=0)")
    ax.grid(True)
    ax.legend(loc="upper right", framealpha=0.9)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_energy_balance(result: SimulationResult,
                        save_path: Optional[str] = None,
                        show: bool = False) -> plt.Figure:
    """Plot cumulative energy balance and conservation error."""
    setup_plot_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})

    time = result.time
    E_in_kJ = result.energy_in / 1e3
    E_rad_kJ = result.energy_radiated_top / 1e3
    E_graphite_kJ = result.energy_lost_graphite / 1e3
    E_int_kJ = result.energy_internal_change / 1e3

    ax1.plot(time, E_in_kJ, color="#212121", linewidth=2.5, label="Total Plasma Energy Input")
    ax1.plot(time, E_int_kJ, color="#d32f2f", label="Internal Thermal Energy Stored")
    ax1.plot(time, E_rad_kJ, color="#ff9800", linestyle="--", label="Top Surface Radiation to Vacuum")
    ax1.plot(time, E_graphite_kJ, color="#388e3c", linestyle="-.", label="Heat Lost to Surrounding Graphite")
    for field, label in (("energy_evaporated_top", "Evaporation"),
                         ("energy_vapor_shielded", "Vapor Shielding")):
        values = getattr(result, field, None)
        if values is not None:
            ax1.plot(time, values/1e3, label=label)

    ax1.set_ylabel("Cumulative Energy [kJ]")
    ax1.set_title("Global Energy Balance & Heat Dissipation")
    ax1.grid(True)
    ax1.legend(loc="upper left", framealpha=0.9)

    # Relative error
    ax2.plot(time, result.energy_balance_error_percent, color="#512da8", linewidth=1.5)
    ax2.axhline(0.0, color="gray", linestyle=":")
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Error [%]")
    ax2.set_title("Energy Balance Closure Error", fontsize=10)
    ax2.set_ylim(-1.0, 1.0)
    ax2.grid(True)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_summary_dashboard(result: SimulationResult,
                           save_path: Optional[str] = None,
                           show: bool = False) -> plt.Figure:
    """
    Generate an executive 4-panel dashboard containing:
    1. Temperature time evolution with melt threshold and heat flux
    2. 2D Surface temperature heatmap at peak time
    3. Depth profiles at key time points
    4. Cumulative energy balance
    """
    setup_plot_style()
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(2, 2, hspace=0.28, wspace=0.25)

    # Panel 1: Time history
    ax1 = fig.add_subplot(gs[0, 0])
    time = result.time
    ax1.plot(time, result.T_max_surface, color="#d32f2f", label="Peak Surface T")
    ax1.plot(time, result.T_mean_surface, color="#e65100", linestyle="--", label="Mean Surface T")
    ax1.plot(time, result.T_bottom_center, color="#1976d2", linestyle="-.", label="Bottom Center T")
    Tm = result.material.melting_point
    ax1.axhline(Tm, color="#b71c1c", linestyle=":", label=f"Melt Limit ({Tm:.0f} K)")
    ax1.set_xlabel("Time [s]")
    ax1.set_ylabel("Temperature [K]")
    ax1.set_title("A. Thermal Evolution History")
    ax1.grid(True)

    ax1_twin = ax1.twinx()
    ax1_twin.fill_between(time, result.q_plasma_history / 1e6, color="#ff9800", alpha=0.15)
    ax1_twin.set_ylabel("Peak q_perp [MW/m²]", color="#e65100")
    ax1_twin.tick_params(axis="y", labelcolor="#e65100")
    ax1.legend(loc="upper left", framealpha=0.85)

    # Panel 2: 2D Surface Map
    ax2 = fig.add_subplot(gs[0, 1])
    geo = result.geometry
    X_mm = geo.X * 1e3
    Y_mm = geo.Y * 1e3
    peak_snap_idx = int(np.argmax([np.nanmax(s) for s in result.snapshots_surface]))
    T_peak_surf = result.snapshots_surface[peak_snap_idx]
    T_masked = np.ma.masked_where(~geo.mask_2d, T_peak_surf)

    cf = ax2.contourf(X_mm, Y_mm, T_masked, levels=35, cmap=plt.cm.inferno)
    cbar = fig.colorbar(cf, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Surface T [K]")

    if geo.cross_section == "circular":
        radius_mm = (geo.diameter / 2.0) * 1e3
        circ = Circle((0, 0), radius_mm, fill=False, edgecolor="white", linewidth=2.0, linestyle="--")
        ax2.add_patch(circ)
        ax2.set_xlim(-radius_mm * 1.15, radius_mm * 1.15)
        ax2.set_ylim(-radius_mm * 1.15, radius_mm * 1.15)
    else:
        w_mm = geo.width * 1e3
        l_mm = geo.length * 1e3
        rect = Rectangle((-w_mm / 2, -l_mm / 2), w_mm, l_mm, fill=False, edgecolor="white", linewidth=2.0, linestyle="--")
        ax2.add_patch(rect)
        ax2.set_xlim(-w_mm * 0.6, w_mm * 0.6)
        ax2.set_ylim(-l_mm * 0.6, l_mm * 0.6)

    ax2.plot(0, 0, marker="+", markersize=10, color="cyan", markeredgewidth=2, label="Center (0,0)")
    ax2.set_xlabel("Radial X [mm]")
    ax2.set_ylabel("Toroidal Y [mm]")
    ax2.set_title(f"B. Surface Map at Peak (t = {result.snapshot_times[peak_snap_idx]:.2f} s)")
    ax2.set_aspect("equal")
    ax2.legend(loc="upper right", framealpha=0.8)

    # Panel 3: Depth profiles
    ax3 = fig.add_subplot(gs[1, 0])
    z_mm = geo.z * 1e3
    i_mid = geo.nx // 2
    j_mid = geo.ny // 2
    num_snaps = len(result.snapshot_times)
    select_indices = np.linspace(0, num_snaps - 1, min(5, num_snaps), dtype=int)
    colors = plt.cm.viridis(np.linspace(0.1, 0.95, len(select_indices)))
    for idx, c in zip(select_indices, colors):
        t = result.snapshot_times[idx]
        T_depth = result.snapshots_3d[idx][i_mid, j_mid, :]
        ax3.plot(z_mm, T_depth, color=c, marker="o", markersize=3, label=f"t = {t:.2f} s")
    ax3.set_xlabel("Depth z [mm] (0 = Top Plasma Surface)")
    ax3.set_ylabel("Temperature [K]")
    ax3.set_title("C. Internal Depth Profiles (Center x=0, y=0)")
    ax3.grid(True)
    ax3.legend(loc="upper right", framealpha=0.85)

    # Panel 4: Energy Balance
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(time, result.energy_in / 1e3, color="#212121", linewidth=2.2, label="Plasma Energy In")
    ax4.plot(time, result.energy_internal_change / 1e3, color="#d32f2f", label="Internal Stored Heat")
    ax4.plot(time, result.energy_radiated_top / 1e3, color="#ff9800", linestyle="--", label="Top Radiation")
    ax4.plot(time, result.energy_lost_graphite / 1e3, color="#388e3c", linestyle="-.", label="Loss to Graphite")
    for field, label in (("energy_evaporated_top", "Evaporation"),
                         ("energy_vapor_shielded", "Vapor Shielding")):
        values = getattr(result, field, None)
        if values is not None:
            ax4.plot(time, values/1e3, label=label)
    ax4.set_xlabel("Time [s]")
    ax4.set_ylabel("Cumulative Energy [kJ]")
    ax4.set_title("D. Global Energy Partitioning")
    ax4.grid(True)
    ax4.legend(loc="upper left", framealpha=0.85)

    # Overall title
    fig.suptitle(
        f"DiMES Tokamak Divertor Thermal Model Dashboard\n"
        f"Material: {result.material.name} | Geometry: {result.geometry.cross_section.capitalize()} | "
        f"Toroidal Tilt: {result.geometry.toroidal_tilt_deg}° | Max T: {result.peak_temperature:.1f} K",
        fontsize=14, fontweight="bold", y=0.99
    )

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    return fig



def plot_multi_part_history(
    time: np.ndarray,
    curves: list,
    save_path: Optional[str] = None,
    *,
    reference_time_s: Optional[float] = None,
    melting_point_K: Optional[float] = None,
    melting_label: Optional[str] = None,
    melting_samples: Optional[tuple] = None,
    heat_flux_time: Optional[np.ndarray] = None,
    heat_flux_mw_m2: Optional[np.ndarray] = None,
    heat_flux_label: str = "Incident $q_\\perp$ [MW/m²]",
    xlabel: str = "Discharge time [s]",
    ylabel: str = "Maximum temperature [K]",
    title: str = "Multi-sample temperature history",
    legend_cols: int = 4,
    dpi: int = 175,
):
    """Plot multiple temperature histories on a single clean Matplotlib figure.

    Parameters
    ----------
    time : array-like
        Time axis [s].
    curves : list of tuples
        Each item is ``(label, values, style_dict)`` where ``style_dict`` is
        optional (e.g. ``{"ls": "--", "color": ".35"}``).
    save_path : str or Path, optional
        If provided, saves the figure to this path.
    melting_point_K : float, optional
        If provided, draws a horizontal dashed melting-point line and marks the
        first crossing time on any curve exceeding this threshold.
    heat_flux_time, heat_flux_mw_m2 : array-like, optional
        If ``heat_flux_mw_m2`` is provided, adds a shared-x lower subplot showing
        the heat-flux evolution [MW/m²]. ``heat_flux_time`` defaults to ``time``.
    """
    from matplotlib.figure import Figure

    t_arr = np.asarray(time, dtype=float)
    if heat_flux_mw_m2 is not None:
        fig = Figure(figsize=(10, 7.0), layout="constrained")
        ax, ax_q = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [2.4, 1.1]})
    else:
        fig = Figure(figsize=(10, 5.5), layout="constrained")
        ax = fig.subplots()
        ax_q = None
    melt_count = 0
    for entry in curves:
        label, values = entry[0], entry[1]
        y_arr = np.asarray(values, dtype=float)
        style = dict(entry[2]) if len(entry) > 2 and entry[2] else {}
        style.setdefault("lw", 1.4)
        ax.plot(t_arr, y_arr, label=label, **style)
        check_melt = melting_samples is None or label in melting_samples
        if melting_point_K is not None and check_melt and np.any(y_arr >= melting_point_K):
            idx = int(np.argmax(y_arr >= melting_point_K))
            if idx > 0 and y_arr[idx] != y_arr[idx - 1]:
                frac = (melting_point_K - y_arr[idx - 1]) / (y_arr[idx] - y_arr[idx - 1])
                t_cross = float(t_arr[idx - 1] + frac * (t_arr[idx] - t_arr[idx - 1]))
            else:
                t_cross = float(t_arr[idx])
            dy = 10 if melt_count % 2 == 0 else -18
            melt_count += 1
            ax.plot(t_cross, melting_point_K, "o", color="#c1121f", ms=6.0, zorder=5)
            ax.annotate(
                f"{label} melts ({t_cross:.2f} s)",
                xy=(t_cross, melting_point_K),
                xytext=(6, dy),
                textcoords="offset points",
                fontsize=8.5,
                color="#9b111e",
                fontweight="bold",
            )
    if melting_point_K is not None:
        ax.axhline(
            melting_point_K,
            color="#c1121f",
            lw=1.2,
            ls="--",
            label=melting_label or f"Melting point ({melting_point_K:.0f} K)",
        )
    if reference_time_s is not None:
        ax.axvline(reference_time_s, color=".55", lw=0.9)
    ax.set(ylabel=ylabel, title=title)
    ax.grid(alpha=0.2)
    ax.legend(ncol=legend_cols)

    if ax_q is not None:
        tq = t_arr if heat_flux_time is None else np.asarray(heat_flux_time, dtype=float)
        q_arr = np.asarray(heat_flux_mw_m2, dtype=float)
        ax_q.fill_between(tq, 0.0, q_arr, color="#d97706", alpha=0.22)
        ax_q.plot(tq, q_arr, color="#b45309", lw=1.4)
        if reference_time_s is not None:
            ax_q.axvline(reference_time_s, color=".55", lw=0.9)
        ax_q.set(xlabel=xlabel, ylabel=heat_flux_label)
        ax_q.set_ylim(bottom=0.0)
        ax_q.grid(alpha=0.2)
    else:
        ax.set(xlabel=xlabel)

    if save_path is not None:
        fig.savefig(save_path, dpi=dpi)
    return fig


def plot_sample_history(
    time,
    series_by_sample,
    *,
    samples=None,
    quantity="temperature",
    ylabel=None,
    title=None,
    reference_time_s=None,
    melting_point_K=None,
    melting_label=None,
    melting_samples=None,
    heat_flux_time=None,
    heat_flux_mw_m2=None,
    heat_flux_label="Incident $q_\\perp$ [MW/m²]",
    save_path=None,
    styles=None,
):
    """Plot 1D time evolution (temperature or heat flux) for selected sample names.

    Parameters
    ----------
    time : array-like
        Time grid in seconds.
    series_by_sample : dict[str, array-like]
        Mapping from sample name (e.g. ``'S6'``, ``'S5'``, ``'Graphite'``) to
        1D time series (maximum temperature [K] by default, or heat flux [MW/m²]).
    samples : sequence of str, optional
        Ordered list of sample names to plot. Defaults to all keys in
        ``series_by_sample``.
    quantity : {'temperature', 'heat_flux'}
        Sets the default y-axis label when ``ylabel`` is omitted.
    """
    names = list(series_by_sample.keys()) if samples is None else list(samples)
    style_map = styles or {}
    curves = []
    for name in names:
        if name not in series_by_sample:
            raise KeyError(f"Unknown sample {name!r}; available: {list(series_by_sample)}")
        curves.append((name, series_by_sample[name], style_map.get(name, {})))
    if ylabel is None:
        ylabel = (
            "Perpendicular heat flux [MW/m²]"
            if quantity == "heat_flux"
            else "Maximum temperature [K]"
        )
    return plot_multi_part_history(
        time,
        curves,
        ylabel=ylabel,
        title=title,
        reference_time_s=reference_time_s,
        melting_point_K=melting_point_K,
        melting_label=melting_label,
        melting_samples=melting_samples,
        heat_flux_time=heat_flux_time,
        heat_flux_mw_m2=heat_flux_mw_m2,
        heat_flux_label=heat_flux_label,
        save_path=save_path,
    )


def plot_surface_flux_overview(
    top_surfaces,
    buttons,
    sample_labels,
    incoming,
    *,
    sidewalls=(),
    osp_offset_mm=None,
    title=None,
    subtitle=None,
    flip_y=True,
    save_path=None,
):
    """Matplotlib 2D plan + 3D surface heat-flux overview with consistent y orientation.

    Parameters
    ----------
    top_surfaces : sequence of (xyz_m, flux_mw_m2, button_or_None)
        Triangulated top surfaces and per-triangle heat fluxes [MW/m²].
    buttons : sequence of DiMESHeadGeometry
        Button geometries for rim outlines and sample labels.
    sample_labels : sequence of str
        Display name for each button (e.g. ``('S0', 'S3', ...)``).
    incoming : array-like, shape (3,)
        Unit incoming heat-travel direction in (radial, toroidal, height).
    flip_y : bool
        When ``True`` (default), flips the y axis in the 2D plan and aligns the
        3D azimuth so the orientation matches the PyVista 3D camera view.
    """
    from matplotlib import colormaps, colors
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import PolyCollection
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = Figure(figsize=(12, 6))
    FigureCanvasAgg(fig)
    plan, view = fig.add_subplot(121), fig.add_subplot(122, projection="3d")
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.20, top=0.84, wspace=0.06)

    max_flux = max((float(np.max(flux)) for _, flux, _ in top_surfaces if len(flux)), default=1.0)
    norm = colors.Normalize(0.0, max(max_flux, 1e-12))
    cmap = colormaps["inferno"]

    for xyz, flux, _ in top_surfaces:
        xyz_mm = xyz * 1e3
        style = dict(facecolors=cmap(norm(flux)), edgecolors="none", antialiaseds=False)
        plan.add_collection(PolyCollection(xyz_mm[:, :, :2], **style))
        view.add_collection3d(Poly3DCollection(xyz_mm, **style))
    for quads, flux, *_ in sidewalls:
        view.add_collection3d(
            Poly3DCollection(quads * 1e3, facecolors=cmap(norm(flux)), edgecolors="none", antialiaseds=False)
        )

    circle = np.linspace(0.0, 2.0 * np.pi, 181)
    for i, b in enumerate(buttons):
        x, y = b.sample_x * 1e3, b.sample_y * 1e3
        r_mm = b.sample_diameter * 500.0
        rx, ry = x + r_mm * np.cos(circle), y + r_mm * np.sin(circle)
        rz = np.clip((b.ramp_sign * (ry - y) + r_mm) * np.tan(np.deg2rad(b.tilt_deg)), 0.0, b.protrusion * 1e3)
        plan.plot(rx, ry, color="white", lw=0.8)
        view.plot(rx, ry, rz + 0.03, color="white", lw=0.8, zorder=10)
        plan.text(
            x,
            y,
            sample_labels[i],
            ha="center",
            va="center",
            color="white",
            fontsize=8,
            bbox=dict(boxstyle="circle,pad=.12", fc="#303030", ec="none"),
        )

    head_r_mm = buttons[0].head_diameter * 500.0
    if osp_offset_mm is not None and abs(osp_offset_mm) < head_r_mm:
        half = np.sqrt(head_r_mm**2 - osp_offset_mm**2)
        plan.plot([osp_offset_mm, osp_offset_mm], [-half, half], color="#64dfff", ls="--", lw=1.4)
        plan.text(osp_offset_mm + 0.6, -half + 1.5, f"OSP ({osp_offset_mm:+.1f} mm)", color="#64dfff", fontsize=8, ha="right")

    inc = np.asarray(incoming, dtype=float)
    plan.quiver(-21.5, -14.5, inc[0], inc[1], angles="xy", scale_units="xy", scale=0.14, color="teal")
    plan.text(-21.5, -23.0, "B field", color="teal", fontsize=9, ha="center")
    plan.set(xlim=(-26, 26), ylim=(-26, 26), aspect="equal", xlabel="Radial R [mm]", ylabel="Toroidal y [mm]")
    plan.invert_xaxis()
    if flip_y:
        plan.invert_yaxis()
        view.set(xlim=(25, -25), ylim=(25, -25), zlim=(0, 3), xlabel="Radial [mm]", ylabel="Toroidal [mm]", zlabel="Height [mm]")
    else:
        view.set(xlim=(25, -25), ylim=(-25, 25), zlim=(0, 3), xlabel="Radial [mm]", ylabel="Toroidal [mm]", zlabel="Height [mm]")
    view.set_box_aspect((50, 50, 6))
    view.view_init(elev=30, azim=-60)

    tilted = ", ".join(sample_labels[i] for i, b in enumerate(buttons) if b.tilt_deg)
    if title:
        fig.suptitle(title, fontsize=16)
    plan.set_title(f"15° samples: {tilted}   |   max top {max_flux:.1f} MW/m²")
    view.set_title("Exposed surfaces (height shown at 2×)")
    bar = fig.add_axes([0.32, 0.115, 0.36, 0.022])
    fig.colorbar(ScalarMappable(norm, cmap), cax=bar, orientation="horizontal", label="Perpendicular heat flux [MW/m²]")
    if subtitle:
        fig.text(0.5, 0.018, subtitle, ha="center", fontsize=9)
    if save_path is not None:
        fig.savefig(save_path, dpi=180)
    return fig


def plot_sample_schematic(
    geometry,
    *,
    alpha_B_deg=None,
    material_name=None,
    holder_diameter_mm=50.0,
    holder_depth_mm=10.0,
    title=None,
    save_path=None,
):
    """Draw a 2-panel engineering schematic (plan + rigidly tilted toroidal cross-section) for SampleGeometry."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle

    fig = Figure(figsize=(12.5, 5.6), layout="constrained")
    FigureCanvasAgg(fig)
    plan, sec = fig.subplots(1, 2)

    is_circ = geometry.cross_section == "circular"
    w_mm = (geometry.diameter if is_circ else geometry.width) * 1e3
    l_mm = (geometry.diameter if is_circ else geometry.length) * 1e3
    h_mm = geometry.thickness * 1e3
    tilt = float(geometry.toroidal_tilt_deg)
    mat_label = material_name or "Sample"

    r_max = max(w_mm, l_mm) * 0.5
    holder_r = max(float(holder_diameter_mm) * 0.5, r_max * 1.35)
    holder_d = holder_r * 2.0
    holder_h = max(float(holder_depth_mm), h_mm * 1.6)

    # --- Left panel: Top-down plan view (x-y) ---
    plan.add_patch(Circle((0, 0), holder_r, facecolor="#dfe5ec", edgecolor="#4a5b6c", lw=1.4))
    if is_circ:
        plan.add_patch(Circle((0, 0), r_max, facecolor="#c8d6e5", edgecolor="#1b324b", lw=1.8))
    else:
        plan.add_patch(
            Rectangle((-w_mm / 2, -l_mm / 2), w_mm, l_mm, facecolor="#c8d6e5", edgecolor="#1b324b", lw=1.8)
        )
    plan.axhline(0, color="#6d7e90", lw=0.6, ls=":")
    plan.axvline(0, color="#6d7e90", lw=0.6, ls=":")
    plan.text(0, 0, f"{mat_label}\n({geometry.nx}×{geometry.ny}×{geometry.nz} mesh)",
              ha="center", va="center", fontsize=9.5, color="#12263a", fontweight="bold")
    plan.text(0, -(r_max + holder_r) * 0.5, "Graphite holder", ha="center", va="center",
              fontsize=9.0, color="#4a5b6c")

    # Dimension arrows on plan (sample + holder)
    y_dim = holder_r + 2.2
    plan.annotate("", (-w_mm / 2, y_dim), (w_mm / 2, y_dim), arrowprops=dict(arrowstyle="<->", color="#17324d", lw=1.2))
    dim_txt = f"D = {w_mm:g} mm" if is_circ else f"W = {w_mm:g} mm"
    plan.text(0, y_dim + 0.8, dim_txt, ha="center", va="bottom", fontsize=9.5, color="#17324d")
    for xv in (-w_mm / 2, w_mm / 2):
        plan.plot([xv, xv], [0, y_dim], color="#6d7e90", lw=0.6, ls="--")

    y_hdim = -holder_r - 2.6
    plan.annotate("", (-holder_r, y_hdim), (holder_r, y_hdim), arrowprops=dict(arrowstyle="<->", color="#4a5b6c", lw=1.1))
    plan.text(0, y_hdim - 0.8, f"Holder D = {holder_d:g} mm", ha="center", va="top", fontsize=9.0, color="#4a5b6c")
    for xv in (-holder_r, holder_r):
        plan.plot([xv, xv], [0, y_hdim], color="#8b9aa8", lw=0.5, ls="--")

    if not is_circ:
        x_dim = holder_r + 2.2
        plan.annotate("", (x_dim, -l_mm / 2), (x_dim, l_mm / 2), arrowprops=dict(arrowstyle="<->", color="#17324d", lw=1.2))
        plan.text(x_dim + 0.9, 0, f"L = {l_mm:g} mm", ha="left", va="center", rotation=90, fontsize=9.5, color="#17324d")

    lim = holder_r + 8.0
    plan.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal",
             xlabel="Radial x [mm]", ylabel="Toroidal y [mm]", title="Top-down plan view")

    # --- Right panel: Rigidly tilted toroidal cross-section (y-z) ---
    # Entire holder + flush sample rotate rigidly by tilt; lowest holder upper-rim edge sits at z = 0.
    half_y = l_mm * 0.5
    rad = np.radians(tilt)
    c, s = np.cos(rad), np.sin(rad)
    z_lift = holder_r * abs(s)

    def to_world(pts):
        arr = np.asarray(pts, dtype=float)
        # Positive tilt rises along +y: y' = y*cos - z*sin, z' = y*sin + z*cos + z_lift
        return np.column_stack((arr[:, 0] * c - arr[:, 1] * s, arr[:, 0] * s + arr[:, 1] * c + z_lift))

    holder_local = [(-holder_r, -holder_h), (holder_r, -holder_h), (holder_r, 0.0), (-holder_r, 0.0)]
    sample_local = [(-half_y, -h_mm), (half_y, -h_mm), (half_y, 0.0), (-half_y, 0.0)]
    holder_w = to_world(holder_local)
    sample_w = to_world(sample_local)

    sec.add_patch(Polygon(holder_w, facecolor="#dfe5ec", edgecolor="#4a5b6c", lw=1.4))
    sec.add_patch(Polygon(sample_w, facecolor="#c8d6e5", edgecolor="#1b324b", lw=1.8))

    # Floor datum dashed line at z = 0 passing through the lowest upper-rim corner of the holder
    sec.axhline(0.0, color="#087f8c", lw=1.0, ls="--")

    # Sample thickness H arrow (perpendicular to tilted face)
    p_top = to_world([[half_y + 1.8, 0.0]])[0]
    p_bot = to_world([[half_y + 1.8, -h_mm]])[0]
    sec.annotate("", p_top, p_bot, arrowprops=dict(arrowstyle="<->", color="#17324d", lw=1.2))
    p_mid = 0.5 * (p_top + p_bot)
    sec.text(p_mid[0] + 1.0, p_mid[1], f"H = {h_mm:g} mm", va="center", ha="left", fontsize=9.0, color="#17324d")

    # Sample width arrow beneath sample inside holder
    w_a = to_world([[-half_y, -h_mm - 1.5]])[0]
    w_b = to_world([[half_y, -h_mm - 1.5]])[0]
    sec.annotate("", w_a, w_b, arrowprops=dict(arrowstyle="<->", color="#17324d", lw=1.1))
    w_mid = 0.5 * (w_a + w_b)
    sec.text(w_mid[0], w_mid[1] - 0.6, f"{l_mm:g} mm", ha="center", va="top", fontsize=9.0, color="#17324d")

    # Material label centered inside tilted sample
    s_center = to_world([[0.0, -h_mm * 0.5]])[0]
    sec.text(s_center[0], s_center[1], mat_label, ha="center", va="center",
             fontsize=9.5, color="#12263a", fontweight="bold", rotation=tilt)

    # Incoming B-field arrow
    z_max = max(holder_w[:, 1].max(), sample_w[:, 1].max())
    if alpha_B_deg is not None and alpha_B_deg > 0:
        a_rad = np.radians(max(float(alpha_B_deg), 5.0))
        arrow_len = holder_r * 0.72
        x0 = -holder_r * 0.85
        z0 = z_max + arrow_len * np.sin(a_rad) + 1.2
        x1 = x0 + arrow_len * np.cos(a_rad)
        z1 = z0 - arrow_len * np.sin(a_rad)
        sec.add_patch(FancyArrowPatch((x0, z0), (x1, z1), arrowstyle="-|>", mutation_scale=16,
                                      color="#0b7a75", lw=2.0))
        eff = float(alpha_B_deg) + abs(tilt)
        sec.text(
            0.5 * (x0 + x1),
            z0 + 0.6,
            f"B field (α_B = {alpha_B_deg:g}°, θ_inc = {eff:g}°)",
            ha="center",
            va="bottom",
            fontsize=9.0,
            color="#0b7a75",
            fontweight="bold",
        )

    sec.set(
        xlim=(-holder_r - 4.0, holder_r + 5.5),
        ylim=(holder_w[:, 1].min() - 2.5, z_max + 6.5),
        xlabel="Toroidal y [mm]",
        ylabel="Height z [mm]",
        title=f"Toroidal cross-section (head inclination = {tilt:g}°)",
    )
    sec.set_aspect("equal")

    fig.suptitle(title or f"{mat_label} head geometry schematic", fontsize=14, fontweight="bold")
    if save_path is not None:
        fig.savefig(save_path, dpi=180)
    return fig


def plot_evaporation_history(result, *, title=None, save_path=None):
    """Plot evaporation, mass-loss, and optional vapor-shielding/divertlet evolution for 1D or 3D results."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if getattr(result, "m_dot_evap_history", None) is None:
        raise ValueError("Result does not contain evaporation diagnostics (enable evaporation=True)")

    is_1d = hasattr(result, "T_surface")
    t = np.asarray(result.time, dtype=float)
    temp = np.asarray(result.T_surface if is_1d else result.T_max_surface, dtype=float)
    m_dot = np.asarray(result.m_dot_evap_history, dtype=float) * 1e3  # g/(m^2 s)
    mass_raw = np.asarray(result.mass_loss_cumulative_history, dtype=float)
    has_shield = getattr(result, "vapor_shielding_history", None) is not None
    has_cavity = getattr(result, "divertlet_pressure_history", None) is not None

    fig = Figure(figsize=(11.5, 7.2), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2, sharex=True)

    # Panel 1: Peak surface temperature
    ax = axes[0, 0]
    ax.plot(t, temp, color="#cf6827", lw=2.0)
    ax.set(ylabel="Surface temperature [K]", title="Peak surface temperature")
    ax.grid(alpha=0.3)

    # Panel 2: Evaporation mass flux
    ax = axes[0, 1]
    ax.plot(t, m_dot, color="#087f8c", lw=2.0)
    ax.set(ylabel="Evaporation flux [g/(m²·s)]", title="Peak evaporation mass flux")
    ax.grid(alpha=0.3)

    # Panel 3: Cumulative evaporated mass
    ax = axes[1, 0]
    if is_1d:
        ax.plot(t, mass_raw * 1e3, color="#17324d", lw=2.0)
        ax.set(xlabel="Time [s]", ylabel="Cumulative mass loss [g/m²]", title="Cumulative mass evaporated per area")
    else:
        ax.plot(t, mass_raw * 1e6, color="#17324d", lw=2.0)
        ax.set(xlabel="Time [s]", ylabel="Cumulative mass loss [mg]", title="Cumulative mass evaporated")
    ax.grid(alpha=0.3)

    # Panel 4: Vapor shielding & divertlet cavity pressure (or evaporative energy)
    ax = axes[1, 1]
    if has_shield or has_cavity:
        if has_shield:
            eta_pct = np.asarray(result.vapor_shielding_history, dtype=float) * 100.0
            ax.plot(t, eta_pct, color="#7b2cbf", lw=2.0, label="Vapor shielding [%]")
            ax.set_ylabel("Vapor shielding [%]", color="#7b2cbf")
            ax.tick_params(axis="y", labelcolor="#7b2cbf")
        if has_cavity:
            p_cav = np.asarray(result.divertlet_pressure_history, dtype=float)
            ax2 = ax.twinx() if has_shield else ax
            ax2.plot(t, p_cav, color="#2a9d8f", lw=2.0, ls="--", label="Cavity pressure [Pa]")
            ax2.set_ylabel("Cavity vapor pressure [Pa]", color="#2a9d8f")
            ax2.tick_params(axis="y", labelcolor="#2a9d8f")
        ax.set(xlabel="Time [s]", title="Vapor shielding & divertlet cavity pressure")
    else:
        e_evap = np.asarray(result.energy_evaporated_top, dtype=float)
        if is_1d:
            ax.plot(t, e_evap * 1e-3, color="#7b2cbf", lw=2.0)
            ax.set(xlabel="Time [s]", ylabel="Evaporative cooling [kJ/m²]", title="Cumulative evaporative energy loss")
        else:
            ax.plot(t, e_evap, color="#7b2cbf", lw=2.0)
            ax.set(xlabel="Time [s]", ylabel="Evaporative cooling [J]", title="Cumulative evaporative energy loss")
    ax.grid(alpha=0.3)

    mat_name = getattr(result.material, "name", "Liquid metal")
    fig.suptitle(title or f"Evaporation evolution — {mat_name}", fontsize=13.5, fontweight="bold")
    if save_path is not None:
        fig.savefig(save_path, dpi=180)
    return fig
