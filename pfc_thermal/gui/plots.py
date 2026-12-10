"""Embedded Matplotlib plotting widgets for material curves and temperature histories."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtWidgets import QVBoxLayout, QWidget


class MaterialCurvesWidget(QWidget):
    """2x2 Matplotlib preview of k(T), cp(T), rho(T), and eps(T)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.figure = Figure(figsize=(5.5, 4.0), dpi=96)
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)

    def plot_material(self, material) -> None:
        self.figure.clear()
        t_max = min(float(material.melting_point) * 0.98, 3500.0)
        t_max = max(t_max, 400.0)
        T = np.linspace(300.0, t_max, 120)
        specs = [
            ("k(T)", "W / (m K)", material.k(T)),
            ("cp(T)", "J / (kg K)", material.cp(T)),
            ("rho(T)", "kg / m^3", material.rho(T)),
            ("eps(T)", "emissivity", material.eps(T)),
        ]
        for idx, (title, unit, vals) in enumerate(specs, start=1):
            ax = self.figure.add_subplot(2, 2, idx)
            ax.plot(T, vals, lw=1.8, color="#2563eb")
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("T [K]", fontsize=8)
            ax.set_ylabel(unit, fontsize=8)
            ax.tick_params(labelsize=7.5)
            ax.grid(True, alpha=0.25)
        self.figure.suptitle(f"{material.name}  (Tm = {material.melting_point:.0f} K)", fontsize=10)
        self.figure.tight_layout()
        self.canvas.draw_idle()


class HistoryPlotWidget(QWidget):
    """1D temperature history viewer supporting single-study and multi-study comparison."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.figure = Figure(figsize=(7.0, 4.5), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

    def clear(self) -> None:
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.text(0.5, 0.5, "Run a study to display temperature history", ha="center", va="center", color="#64748b")
        ax.set_axis_off()
        self.canvas.draw_idle()

    def plot_study(self, time_s: Sequence[float], part_histories: Dict[str, Sequence[float]], title: str = "") -> None:
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        t = np.asarray(time_s, dtype=float)
        for name, vals in part_histories.items():
            ls = ":" if "graphite" in name.lower() or "head" in name.lower() else "-"
            ax.plot(t, vals, lw=1.8, ls=ls, label=name)
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Maximum temperature [K]")
        ax.set_title(title or "Part Maximum Temperature History")
        ax.grid(True, alpha=0.3)
        if part_histories:
            ax.legend(loc="best", fontsize=8.5, ncol=2)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def plot_comparison(self, studies: List[dict], part_name: Optional[str] = None) -> None:
        """Overlay peak temperature histories across multiple saved studies."""
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        for rec in studies:
            summary = rec.get("summary", {})
            t = np.asarray(summary.get("time_s", []), dtype=float)
            histories = summary.get("part_max_histories", {})
            if len(t) == 0 or not histories:
                continue
            if part_name and part_name in histories:
                y = np.asarray(histories[part_name], dtype=float)
                label = f"{rec['name']} ({part_name})"
            else:
                y = np.max(np.vstack([np.asarray(v, dtype=float) for v in histories.values()]), axis=0)
                label = f"{rec['name']} (overall max)"
            ax.plot(t, y, lw=2.0, label=label)
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Maximum temperature [K]")
        ax.set_title(f"Study Comparison — {part_name or 'Overall Peak'}")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8.5)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def save_png(self, path: str) -> None:
        self.figure.savefig(path, dpi=180, bbox_inches="tight")


class LoadPreviewWidget(QWidget):
    """Pre-solve heat-flux load preview (Uniform, CSV waveform, or DIII-D Eich + shot waveform)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.figure = Figure(figsize=(7.5, 4.2), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

    def clear(self, message: str = "Click 'Preview Load' in Physics & BCs to inspect the heat-flux input.") -> None:
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.text(0.5, 0.5, message, ha="center", va="center", color="#64748b")
        ax.set_axis_off()
        self.canvas.draw_idle()

    def plot_uniform(self, q_mw: float, duration_s: float, heated_area_mm2: float) -> None:
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        t = np.array([0.0, max(duration_s, 1e-3)])
        q = np.array([q_mw, q_mw])
        ax.plot(t, q, lw=2.2, color="#ea580c")
        ax.fill_between(t, 0.0, q, color="#fb923c", alpha=0.2)
        power_w = q_mw * 1e6 * (heated_area_mm2 * 1e-6)
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("q_perp [MW/m²]")
        ax.set_title(f"Uniform Heat Flux  |  {q_mw:.2f} MW/m²  |  Heated area {heated_area_mm2:.1f} mm² ({power_w:.1f} W)")
        ax.set_ylim(0.0, max(q_mw * 1.25, 0.5))
        ax.grid(True, alpha=0.3)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def plot_csv(self, t_s: np.ndarray, q_mw: np.ndarray, filename: str) -> None:
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.plot(t_s, q_mw, lw=1.8, color="#ea580c")
        ax.fill_between(t_s, 0.0, q_mw, color="#fb923c", alpha=0.18)
        energy_mj_m2 = float(np.trapezoid(q_mw, t_s)) if len(t_s) > 1 else 0.0
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("q_perp [MW/m²]")
        ax.set_title(f"CSV Waveform: {filename}  |  peak {q_mw.max():.2f} MW/m², fluence {energy_mj_m2:.2f} MJ/m²")
        ax.grid(True, alpha=0.3)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def plot_diiid_shot(
        self,
        snapshot: dict,
        q_par_fn,
        profile_info: dict,
        probe_time_s: np.ndarray,
        probe_q_mw: np.ndarray,
        alignment_note: str = "",
    ) -> None:
        self.figure.clear()
        ax1 = self.figure.add_subplot(1, 2, 1)
        x_mm = np.linspace(-25.0, 25.0, 200)
        q_prof = q_par_fn(x_mm * 1e-3) / 1e6
        ax1.plot(x_mm, q_prof, lw=2.0, color="#2563eb", label=profile_info.get("mode", "eich"))
        osp_mm = snapshot.get("outer_strike_point", {}).get("radius_offset_m", None)
        if osp_mm is not None:
            ax1.axvline(osp_mm * 1e3, color="#06b6d4", ls="--", lw=1.3, label=f"OSP ({osp_mm*1e3:+.1f} mm)")
        r_dimes = snapshot.get("dimes", {}).get("R_m", 1.486)
        probes = snapshot.get("probe_window", [])
        if probes:
            px = [(row["R_m"] - r_dimes) * 1e3 for row in probes]
            pq = [row["q_parallel_W_m2"] / 1e6 for row in probes]
            ax1.scatter(px, pq, s=26, color="#ea580c", zorder=4, label="Probes")
        ax1.set_xlim(-25.0, 25.0)
        ax1.set_xlabel("R - R_DiMES [mm]")
        ax1.set_ylabel("q_parallel [MW/m²]")
        ax1.set_title("Radial SOL Profile")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=8)

        ax2 = self.figure.add_subplot(1, 2, 2)
        ax2.plot(probe_time_s, probe_q_mw, lw=1.4, color="#ea580c")
        ax2.set_xlabel("Discharge time [s]")
        ax2.set_ylabel("Anchor q_parallel [MW/m²]")
        ax2.set_title(f"Shot {snapshot.get('shot', '')} Probe Waveform")
        ax2.grid(True, alpha=0.3)

        if alignment_note:
            self.figure.suptitle(alignment_note, fontsize=9.5)
        self.figure.tight_layout()
        self.canvas.draw_idle()


class DimensionsPlotWidget(QWidget):
    """2-panel dimensioned engineering drawing (top plan + cross-section) for presets and STEP models."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.figure = Figure(figsize=(8.0, 4.4), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

    def clear(self, message: str = "Build or import a geometry to inspect sample dimensions.") -> None:
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.text(0.5, 0.5, message, ha="center", va="center", color="#64748b")
        ax.set_axis_off()
        self.canvas.draw_idle()

    @staticmethod
    def _dim_arrow(ax, p0, p1, label: str, offset=(0.0, 0.0), color="#0f172a"):
        ax.annotate(
            "", xy=p1, xytext=p0,
            arrowprops=dict(arrowstyle="<->", color=color, lw=1.1, shrinkA=0, shrinkB=0),
        )
        mid = (0.5 * (p0[0] + p1[0]) + offset[0], 0.5 * (p0[1] + p1[1]) + offset[1])
        ax.text(mid[0], mid[1], label, ha="center", va="center", fontsize=8, color=color,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))

    def plot_state(self, state) -> None:
        """Render dimensioned plan & cross-section drawings for the current ProjectState."""
        from pathlib import Path
        from matplotlib.patches import Circle, Polygon, Rectangle

        self.figure.clear()
        src = state.geometry.source
        preset = state.geometry.preset_name
        p = state.geometry.params

        if src == "preset" and preset in ("single_button", "dimes_7_buttons"):
            from ..dimes_head import DiMESHeadGeometry, hexagonal_button_layout

            if preset == "dimes_7_buttons":
                buttons = hexagonal_button_layout(
                    pitch_mm=float(p.get("pitch_mm", 10.92)),
                    tilted=tuple(int(i) for i in p.get("tilted_indices", [1, 2, 3, 4])),
                    flow_sign=int(p.get("flow_sign", -1)),
                    tilt_deg=float(p.get("tilt_deg", 15.0)),
                )
            else:
                buttons = [
                    DiMESHeadGeometry(
                        head_diameter_mm=float(p.get("head_diameter_mm", 50.0)),
                        head_depth_mm=float(p.get("head_depth_mm", 10.0)),
                        sample_diameter_mm=float(p.get("sample_diameter_mm", 6.0)),
                        tilt_deg=float(p.get("tilt_deg", 15.0)),
                        protrusion_mm=float(p.get("protrusion_mm", 1.19)),
                        ramp_sign=int(p.get("flow_sign", -1)),
                    )
                ]

            head_r = buttons[0].head_diameter_mm * 0.5
            # Left panel: XY top plan view
            ax1 = self.figure.add_subplot(1, 2, 1)
            ax1.add_patch(Circle((0.0, 0.0), head_r, fc="#e2e8f0", ec="#334155", lw=1.5))
            for idx, b in enumerate(buttons):
                fc = "#93c5fd" if b.tilt_deg > 0 else "#cbd5e1"
                ax1.add_patch(Circle((b.sample_x_mm, b.sample_y_mm), b.sample_body_diameter_mm * 0.5,
                                     fc="none", ec="#64748b", ls="--", lw=0.9))
                ax1.add_patch(Circle((b.sample_x_mm, b.sample_y_mm), b.sample_diameter_mm * 0.5,
                                     fc=fc, ec="#1d4ed8", lw=1.2))
                ax1.text(b.sample_x_mm, b.sample_y_mm, f"B{idx}", ha="center", va="center", fontsize=8, weight="bold")
            self._dim_arrow(ax1, (-head_r, -head_r - 3.0), (head_r, -head_r - 3.0), f"Ø {2*head_r:.1f} mm", offset=(0, -1.8))
            if len(buttons) > 1:
                b1 = buttons[1]
                self._dim_arrow(ax1, (0.0, 0.0), (b1.sample_x_mm, b1.sample_y_mm),
                                f"pitch {float(p.get('pitch_mm', 10.92)):.2f} mm", offset=(0, 2.2), color="#dc2626")
            ax1.set_aspect("equal")
            lim = head_r + 7.0
            ax1.set_xlim(-lim, lim)
            ax1.set_ylim(-lim, lim)
            ax1.set_xlabel("x (Radial) [mm]")
            ax1.set_ylabel("y (Toroidal) [mm]")
            ax1.set_title("Top Plan (XY) — Solid=Neck, Dashed=Body", fontsize=9.5)
            ax1.grid(True, alpha=0.25)

            # Right panel: YZ stepped button cross-section
            b_ref = next((b for b in buttons if b.tilt_deg > 0), buttons[0])
            rn = b_ref.sample_diameter_mm * 0.5
            rb = b_ref.sample_body_diameter_mm * 0.5
            lip = b_ref.lip_depth_mm
            depth = b_ref.sample_depth_mm
            hdepth = b_ref.head_depth_mm
            prot = b_ref.protrusion_mm if b_ref.tilt_deg > 0 else 0.0
            tan_t = float(np.tan(np.radians(b_ref.tilt_deg)))

            ax2 = self.figure.add_subplot(1, 2, 2)
            # Graphite holder shoulders on either side of bore
            w_view = rb + 4.5
            for sign in (-1.0, 1.0):
                pts_h = [
                    (sign * rn, 0.0), (sign * w_view, 0.0), (sign * w_view, -hdepth),
                    (sign * rb, -hdepth), (sign * rb, -lip), (sign * rn, -lip),
                ]
                ax2.add_patch(Polygon(pts_h, closed=True, fc="#cbd5e1", ec="#334155", lw=1.1))
            # Stepped button profile (with capped ramp top)
            ys_top = np.linspace(-rn, rn, 60)
            zs_top = np.clip((b_ref.ramp_sign * ys_top + rn) * tan_t, 0.0, prot)
            btn_pts = [(-rb, -depth), (rb, -depth), (rb, -lip), (rn, -lip)]
            btn_pts += [(float(y), float(z)) for y, z in zip(ys_top[::-1], zs_top[::-1])]
            btn_pts += [(-rn, -lip), (-rb, -lip)]
            ax2.add_patch(Polygon(btn_pts, closed=True, fc="#93c5fd", ec="#1d4ed8", lw=1.3))

            self._dim_arrow(ax2, (-rn, prot + 1.3), (rn, prot + 1.3), f"Ø {2*rn:.2f} mm", offset=(0, 0.8))
            self._dim_arrow(ax2, (-rb, -depth - 1.3), (rb, -depth - 1.3), f"Ø {2*rb:.2f} mm", offset=(0, -0.9))
            self._dim_arrow(ax2, (rb + 1.2, 0.0), (rb + 1.2, -lip), f"lip {lip:.2f}", offset=(2.1, 0.0))
            self._dim_arrow(ax2, (-rb - 1.2, 0.0), (-rb - 1.2, -depth), f"depth {depth:.1f}", offset=(-2.4, 0.0))
            if prot > 0:
                self._dim_arrow(ax2, (rn + 0.8, 0.0), (rn + 0.8, prot), f"{prot:.2f} mm ({b_ref.tilt_deg:g}°)", offset=(3.0, 0.2), color="#dc2626")

            ax2.set_aspect("equal")
            ax2.set_xlim(-w_view - 1.5, w_view + 3.0)
            ax2.set_ylim(-hdepth - 2.5, prot + 3.5)
            ax2.set_xlabel("y (Toroidal) [mm]")
            ax2.set_ylabel("z (Height) [mm]")
            ax2.set_title("Button Cross-Section (YZ)", fontsize=9.5)
            ax2.grid(True, alpha=0.25)

        elif src == "preset" and preset == "tilted_head":
            from ..dimes_head.tilted_head import TiltedInsertHeadGeometry

            geo = TiltedInsertHeadGeometry(
                head_tilt_deg=float(p.get("head_tilt_deg", -5.0)),
                outer_diameter_mm=float(p.get("outer_diameter_mm", 47.75)),
                holder_depth_mm=float(p.get("holder_depth_mm", 8.0)),
            )
            ax1 = self.figure.add_subplot(1, 2, 1)
            r_out = geo.outer_diameter_mm * 0.5
            r_cen = geo.center_diameter_mm * 0.5
            ax1.add_patch(Circle((0.0, 0.0), r_out, fc="#e2e8f0", ec="#334155", lw=1.4))
            ax1.add_patch(Circle((0.0, 0.0), r_cen, fc="#cbd5e1", ec="#475569", ls="--", lw=1.0))
            ax1.add_patch(Rectangle(
                (geo.sample_x_mm - geo.sample_width_mm * 0.5, geo.sample_y_mm - geo.sample_length_mm * 0.5),
                geo.sample_width_mm, geo.sample_length_mm, fc="#93c5fd", ec="#1d4ed8", lw=1.3
            ))
            ax1.text(geo.sample_x_mm, geo.sample_y_mm, f"{geo.sample_width_mm:.1f}×{geo.sample_length_mm:.1f}",
                     ha="center", va="center", fontsize=8, weight="bold")
            if geo.feature_diameter_mm > 0:
                ax1.add_patch(Circle((geo.feature_x_mm, geo.feature_y_mm), geo.feature_diameter_mm * 0.5,
                                     fc="#fdba74", ec="#c2410c", lw=1.2))
                ax1.text(geo.feature_x_mm, geo.feature_y_mm, f"Ø{geo.feature_diameter_mm:.1f}", ha="center", va="center", fontsize=7.5)
            self._dim_arrow(ax1, (-r_out, -r_out - 3.0), (r_out, -r_out - 3.0), f"Ø {geo.outer_diameter_mm:.2f} mm", offset=(0, -2.0))
            ax1.set_aspect("equal")
            lim = r_out + 7.0
            ax1.set_xlim(-lim, lim)
            ax1.set_ylim(-lim, lim)
            ax1.set_xlabel("x [mm]")
            ax1.set_ylabel("y [mm]")
            ax1.set_title("Tilted Head Plan (XY)", fontsize=9.5)
            ax1.grid(True, alpha=0.25)

            ax2 = self.figure.add_subplot(1, 2, 2)
            # Tilted side profile (XZ)
            a = np.radians(geo.head_tilt_deg)
            c, s = np.cos(a), np.sin(a)
            rot = np.array([[c, s], [-s, c]])
            head_box = np.array([[-r_out, 0.0], [r_out, 0.0], [r_out, -geo.holder_depth_mm], [-r_out, -geo.holder_depth_mm]]) @ rot.T
            ax2.add_patch(Polygon(head_box, closed=True, fc="#cbd5e1", ec="#334155", lw=1.3))
            sq_box = np.array([
                [geo.sample_x_mm - geo.sample_width_mm * 0.5, 0.0],
                [geo.sample_x_mm + geo.sample_width_mm * 0.5, 0.0],
                [geo.sample_x_mm + geo.sample_width_mm * 0.5, -geo.sample_depth_mm],
                [geo.sample_x_mm - geo.sample_width_mm * 0.5, -geo.sample_depth_mm],
            ]) @ rot.T
            ax2.add_patch(Polygon(sq_box, closed=True, fc="#93c5fd", ec="#1d4ed8", lw=1.3))
            ax2.axhline(0.0, color="#64748b", ls=":", lw=1.0)
            ax2.set_aspect("equal")
            ax2.set_xlim(-r_out - 5.0, r_out + 5.0)
            ax2.set_ylim(-geo.holder_depth_mm - 6.0, 6.0)
            ax2.set_xlabel("x [mm]")
            ax2.set_ylabel("z [mm]")
            ax2.set_title(f"Side Elevation (XZ)  |  tilt = {geo.head_tilt_deg:g}°, depth = {geo.holder_depth_mm:g} mm", fontsize=9.5)
            ax2.grid(True, alpha=0.25)

        elif state.pick_mesh_path and Path(state.pick_mesh_path).exists():
            # Generic imported STEP: per-part XY and XZ bounding boxes in mm
            with np.load(state.pick_mesh_path) as data:
                pts = data["points_mm"]
                tris = data["triangles"]
                pids = data["part_ids"]
                pnames = [str(n) for n in data["part_names"]]
            ax1 = self.figure.add_subplot(1, 2, 1)
            ax2 = self.figure.add_subplot(1, 2, 2)
            colors = ["#60a5fa", "#f97316", "#34d399", "#f43f5e", "#a78bfa", "#facc15"]
            for idx, name in enumerate(pnames):
                t_sub = tris[pids == idx]
                if not len(t_sub):
                    continue
                p_sub = pts[np.unique(t_sub)]
                lo, hi = p_sub.min(axis=0), p_sub.max(axis=0)
                col = colors[idx % len(colors)]
                ax1.add_patch(Rectangle((lo[0], lo[1]), hi[0] - lo[0], hi[1] - lo[1], fc=col, alpha=0.35, ec=col, lw=1.4))
                ax1.text(0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), f"{name}\n{hi[0]-lo[0]:.1f}×{hi[1]-lo[1]:.1f}",
                         ha="center", va="center", fontsize=7.5)
                ax2.add_patch(Rectangle((lo[0], lo[2]), hi[0] - lo[0], hi[2] - lo[2], fc=col, alpha=0.35, ec=col, lw=1.4))
                ax2.text(0.5 * (lo[0] + hi[0]), 0.5 * (lo[2] + hi[2]), f"{hi[2]-lo[2]:.1f} mm",
                         ha="center", va="center", fontsize=7.5)
            for ax, xl, yl, ttl in (
                (ax1, "x [mm]", "y [mm]", "Imported STEP — Top Bounding Boxes (XY)"),
                (ax2, "x [mm]", "z [mm]", "Imported STEP — Elevation Bounding Boxes (XZ)"),
            ):
                ax.autoscale()
                ax.set_aspect("equal", adjustable="datalim")
                ax.set_xlabel(xl)
                ax.set_ylabel(yl)
                ax.set_title(ttl, fontsize=9.5)
                ax.grid(True, alpha=0.25)
        else:
            self.clear()
            return

        self.figure.tight_layout()
        self.canvas.draw_idle()
