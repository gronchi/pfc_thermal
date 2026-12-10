"""Interactive 3D PyVista viewport with BC color overlay, face picking, and slice planes."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .state import ProjectState

BC_COLORS: Dict[str, str] = {
    "heated": "#ef4444",
    "side_contact": "#f59e0b",
    "convective": "#3b82f6",
    "fixed_temperature": "#06b6d4",
    "bonded": "#10b981",
    "vacuum": "#64748b",
    "unassigned": "#a855f7",
}

PART_PALETTE = [
    "#60a5fa",
    "#f97316",
    "#34d399",
    "#f43f5e",
    "#a78bfa",
    "#facc15",
    "#38bdf8",
    "#94a3b8",
]

MATERIAL_COLORS: Dict[str, str] = {
    "tungsten": "#60a5fa",
    "graphite": "#475569",
    "copper": "#f97316",
    "cucrzr": "#fb923c",
    "molybdenum": "#34d399",
    "steel": "#94a3b8",
    "stainless_steel": "#94a3b8",
    "tantalum": "#a78bfa",
    "beryllium": "#facc15",
    "lithium": "#f472b6",
    "tin": "#38bdf8",
}

VIEW_MODES = (
    "Geometry (Parts)",
    "Geometry (Materials)",
    "Geometry (BC Overlay)",
    "Heat Flux",
    "3D Mesh",
    "Temperature",
)


def _polydata_from_triangles(points_mm: np.ndarray, triangles: np.ndarray) -> pv.PolyData:
    n = len(triangles)
    faces = np.column_stack((np.full(n, 3, dtype=np.int64), triangles.astype(np.int64))).ravel()
    return pv.PolyData(points_mm, faces)


class PyVistaViewport(QWidget):
    """Interactive 3D viewport backed by ``pyvistaqt.QtInteractor``."""

    surface_picked = Signal(str, int, bool)  # (part_name, surface_id, additive)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._mode = "geometry"  # "geometry", "mesh", "temperature"
        self._pick_data: Optional[dict] = None
        self._pick_poly: Optional[pv.PolyData] = None
        self._visible_poly: Optional[pv.PolyData] = None
        self._selected_surfaces: Set[Tuple[str, int]] = set()
        self._highlight_actor = None
        self._result_data: Optional[dict] = None
        self._result_grids: Dict[str, pv.UnstructuredGrid] = {}
        self._flux_dirty: bool = False
        self._mesh_grid: Optional[pv.UnstructuredGrid] = None
        self._mesh_surface: Optional[pv.PolyData] = None
        self._pick_normals: Optional[np.ndarray] = None
        self._clip_axis: str = "none"
        self._clip_offset_mm: float = 0.0
        self._section_style: str = "3D Cutaway"  # "3D Cutaway", "3D Section (Ghost)", "Slice Only"
        self._clip_invert: bool = False
        self._last_snapshot_idx: int = 0
        self._state: Optional[ProjectState] = None

        # Top toolbar inside viewport
        bar = QHBoxLayout()
        bar.setContentsMargins(4, 4, 4, 2)
        bar.addWidget(QLabel("View:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(list(VIEW_MODES))
        self.mode_combo.currentIndexChanged.connect(self._on_mode_combo)
        bar.addWidget(self.mode_combo)

        bar.addWidget(QLabel("Parts:"))
        self.part_filter_combo = QComboBox()
        self.part_filter_combo.addItem("All Parts")
        self.part_filter_combo.currentIndexChanged.connect(self._rerender)
        bar.addWidget(self.part_filter_combo)

        self.pick_checkbox = QCheckBox("3D Face Picking")
        self.pick_checkbox.setChecked(True)
        self.pick_checkbox.toggled.connect(self._update_picking)
        bar.addWidget(self.pick_checkbox)

        self.arrows_checkbox = QCheckBox("Flux Arrows")
        self.arrows_checkbox.setChecked(False)
        self.arrows_checkbox.toggled.connect(self._rerender)
        bar.addWidget(self.arrows_checkbox)

        self.edges_checkbox = QCheckBox("Edges")
        self.edges_checkbox.setChecked(False)
        self.edges_checkbox.toggled.connect(self._rerender)
        bar.addWidget(self.edges_checkbox)

        bar.addStretch()
        for label, cb in (
            ("Iso", self._view_iso),
            ("Top (XY)", self._view_xy),
            ("Front (XZ)", self._view_xz),
            ("Side (YZ)", self._view_yz),
            ("Reset", self._reset_camera),
        ):
            btn = QPushButton(label)
            btn.setMaximumWidth(72)
            btn.clicked.connect(cb)
            bar.addWidget(btn)

        # Second bar: Section/Clip controls + face-picking status
        sel_bar = QHBoxLayout()
        sel_bar.setContentsMargins(6, 0, 6, 2)
        sel_bar.addWidget(QLabel("Section:"))
        self.clip_combo = QComboBox()
        self.clip_combo.addItems(["none", "x", "y", "z"])
        self.clip_combo.currentTextChanged.connect(self._on_clip_controls)
        sel_bar.addWidget(self.clip_combo)

        self.clip_offset_spin = QDoubleSpinBox()
        self.clip_offset_spin.setRange(-100.0, 100.0)
        self.clip_offset_spin.setDecimals(2)
        self.clip_offset_spin.setSingleStep(1.0)
        self.clip_offset_spin.setSuffix(" mm")
        self.clip_offset_spin.setMaximumWidth(86)
        self.clip_offset_spin.valueChanged.connect(self._on_clip_controls)
        sel_bar.addWidget(self.clip_offset_spin)

        self.section_style_combo = QComboBox()
        self.section_style_combo.addItems(["3D Cutaway", "3D Section (Ghost)", "Slice Only"])
        self.section_style_combo.currentTextChanged.connect(self._on_clip_controls)
        sel_bar.addWidget(self.section_style_combo)

        self.flip_clip_check = QCheckBox("Flip")
        self.flip_clip_check.toggled.connect(self._on_clip_controls)
        sel_bar.addWidget(self.flip_clip_check)

        self.selection_label = QLabel("Tip: Click any face in 3D to select (Ctrl+Click for multi-select).")
        self.selection_label.setStyleSheet("color: #64748b; font-size: 11px;")
        self.clear_sel_btn = QPushButton("Clear Selection")
        self.clear_sel_btn.setMaximumWidth(110)
        self.clear_sel_btn.clicked.connect(self.clear_selection)
        sel_bar.addWidget(self.selection_label, 1)
        sel_bar.addWidget(self.clear_sel_btn)

        self.plotter = QtInteractor(self)
        self.plotter.set_background("#111b2c", top="#25334a")
        self.plotter.add_axes()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(bar)
        layout.addLayout(sel_bar)
        layout.addWidget(self.plotter.interactor)

    def closeEvent(self, event):
        try:
            self.plotter.close()
        except Exception:
            pass
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Camera helpers
    # ------------------------------------------------------------------
    def _view_iso(self):
        self.plotter.view_isometric()
        self.plotter.reset_camera()

    def _view_xy(self):
        self.plotter.view_xy()
        self.plotter.reset_camera()

    def _view_xz(self):
        self.plotter.view_xz()
        self.plotter.reset_camera()

    def _view_yz(self):
        self.plotter.view_yz()
        self.plotter.reset_camera()

    def _reset_camera(self):
        self.plotter.reset_camera()

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------
    def mark_flux_dirty(self) -> None:
        """Use live state.physics for flux preview & arrows instead of previous study's saved flux."""
        self._flux_dirty = True

    def clear_results(self) -> None:
        self._result_data = None
        self._result_grids.clear()
        self._flux_dirty = False
        self._mesh_grid = None
        self._mesh_surface = None

    def load_geometry(self, state: ProjectState) -> None:
        self._state = state
        self._selected_surfaces.clear()
        self.clear_results()
        self._update_selection_label()
        if not state.pick_mesh_path or not Path(state.pick_mesh_path).exists():
            self.plotter.clear()
            return
        with np.load(state.pick_mesh_path) as data:
            self._pick_data = {k: data[k].copy() for k in data.files}
        self._pick_poly = _polydata_from_triangles(self._pick_data["points_mm"], self._pick_data["triangles"])
        self._pick_poly.cell_data["part_id"] = self._pick_data["part_ids"]
        self._pick_poly.cell_data["surface_id"] = self._pick_data["surface_ids"]
        # Precompute cell normals once for fast flux previews and arrow overlays.
        pts = self._pick_data["points_mm"][self._pick_data["triangles"]]
        nvec = np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0])
        norms = np.linalg.norm(nvec, axis=1, keepdims=True)
        nvec = np.divide(nvec, norms, out=np.zeros_like(nvec), where=norms > 1e-15)
        nvec[nvec[:, 2] < 0.0] *= -1.0
        self._pick_normals = nvec
        self._populate_part_filter([str(n) for n in self._pick_data["part_names"]])
        if self.mode_combo.currentText() not in ("Geometry (Parts)", "Geometry (Materials)", "Geometry (BC Overlay)"):
            self.mode_combo.setCurrentText("Geometry (Parts)")
        else:
            self._rerender()
        self._view_iso()

    def _populate_part_filter(self, part_names: List[str]) -> None:
        self.part_filter_combo.blockSignals(True)
        self.part_filter_combo.clear()
        self.part_filter_combo.addItem("All Parts")
        head_parts = [n for n in part_names if "graphite" in n.lower() or "head" in n.lower()]
        if head_parts and len(part_names) > len(head_parts):
            self.part_filter_combo.addItem("Samples Only (Hide Head)")
        for name in part_names:
            self.part_filter_combo.addItem(f"Only: {name}")
        self.part_filter_combo.blockSignals(False)

    def _visible_part_names(self, all_names: List[str]) -> Set[str]:
        choice = self.part_filter_combo.currentText()
        if choice == "Samples Only (Hide Head)":
            return {n for n in all_names if "graphite" not in n.lower() and "head" not in n.lower()}
        if choice.startswith("Only: "):
            target = choice[len("Only: "):]
            return {target} if target in all_names else set(all_names)
        return set(all_names)

    def clear_selection(self) -> None:
        self._selected_surfaces.clear()
        self._update_selection_label()
        self._redraw_selection_highlight()

    def _update_selection_label(self) -> None:
        if not self._selected_surfaces:
            self.selection_label.setText("Tip: Click any face in 3D to select (Ctrl+Click for multi-select).")
            return
        if len(self._selected_surfaces) == 1:
            p, sid = next(iter(self._selected_surfaces))
            surf = self._state.get_surface(p, sid) if self._state else None
            if surf is not None:
                partner = f", partner: {', '.join(surf.neighbors)}" if surf.neighbors else ""
                self.selection_label.setText(
                    f"Selected: {p} / face #{sid}  [{surf.kind}, {surf.area_mm2:.2f} mm²{partner}]"
                )
                return
            self.selection_label.setText(f"Selected: {p} / face #{sid}")
        else:
            self.selection_label.setText(f"Selected {len(self._selected_surfaces)} faces (ready to batch-assign BC).")

    def load_mesh(self, state: ProjectState) -> None:
        self._state = state
        self._mesh_grid = None
        self._mesh_surface = None
        self.mode_combo.setCurrentText("3D Mesh")

    def load_result(self, result_npz: str, state: ProjectState) -> Tuple[np.ndarray, float, float]:
        """Load a multi-snapshot result NPZ and render the final snapshot."""
        self._state = state
        self._flux_dirty = False
        with np.load(result_npz) as data:
            self._result_data = {k: data[k].copy() for k in data.files}
        points_mm = self._result_data["points_mm"]
        tets = self._result_data["tetrahedra"]
        part_ids = self._result_data["part_ids"]
        part_names = [str(n) for n in self._result_data["part_names"]]
        self._result_grids = {}
        for idx, name in enumerate(part_names):
            part_nodes = self._result_data[f"{name}_nodes"]
            local_tets = np.searchsorted(part_nodes, tets[part_ids == idx])
            n = len(local_tets)
            cells = np.column_stack((np.full(n, 4, dtype=np.int64), local_tets)).ravel()
            grid = pv.UnstructuredGrid(cells, np.full(n, pv.CellType.TETRA, np.uint8), points_mm[part_nodes])
            self._result_grids[name] = grid
        snap_times = self._result_data["snapshot_time"]
        temps = self._result_data["temperature"]
        self._populate_part_filter(part_names)
        self.mode_combo.blockSignals(True)
        self.mode_combo.setCurrentText("Temperature")
        self.mode_combo.blockSignals(False)
        self._last_snapshot_idx = len(snap_times) - 1
        self.show_temperature_snapshot(self._last_snapshot_idx)
        return snap_times, float(temps.min()), float(temps.max())

    # ------------------------------------------------------------------
    # Section / Clip helpers
    # ------------------------------------------------------------------
    def _on_clip_controls(self, *_):
        self._clip_axis = self.clip_combo.currentText()
        self._clip_offset_mm = float(self.clip_offset_spin.value())
        self._section_style = self.section_style_combo.currentText()
        self._clip_invert = self.flip_clip_check.isChecked()
        self._rerender()

    def _section_plane(self):
        normals = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}
        origins = {
            "x": (self._clip_offset_mm, 0.0, 0.0),
            "y": (0.0, self._clip_offset_mm, 0.0),
            "z": (0.0, 0.0, self._clip_offset_mm),
        }
        return normals[self._clip_axis], origins[self._clip_axis]

    def _apply_section(self, dataset):
        """Apply the active 3D cutaway, 3D section slice, or flat slice to any PyVista mesh/grid."""
        if self._clip_axis == "none":
            return dataset
        n, o = self._section_plane()
        if self._section_style in ("3D Section (Ghost)", "Slice Only"):
            return dataset.slice(normal=n, origin=o)
        return dataset.clip(normal=n, origin=o, invert=self._clip_invert)

    def _add_ghost_context(self) -> None:
        """Render a translucent 3D ghost shell of the full assembly around a 3D section slice."""
        if self._section_style != "3D Section (Ghost)" or self._clip_axis == "none":
            return
        if self._pick_poly is not None:
            self.plotter.add_mesh(
                self._pick_poly, color="#94a3b8", opacity=0.14, show_edges=False, pickable=False
            )

    def _get_volume_mesh(self) -> Optional[pv.UnstructuredGrid]:
        if self._mesh_grid is not None:
            return self._mesh_grid
        if self._state and self._state.mesh_vtu_path and Path(self._state.mesh_vtu_path).exists():
            raw = pv.read(self._state.mesh_vtu_path)
            # Keep only tetrahedral volume cells so section slices show solid interiors.
            tet_ids = np.flatnonzero(raw.celltypes == pv.CellType.TETRA)
            self._mesh_grid = raw.extract_cells(tet_ids) if len(tet_ids) else raw
            self._mesh_surface = self._mesh_grid.extract_surface()
            return self._mesh_grid
        return None

    # ------------------------------------------------------------------
    # Rendering modes
    # ------------------------------------------------------------------
    def _on_mode_combo(self, _idx: int):
        self._rerender()

    def _rerender(self):
        mode = self.mode_combo.currentText()
        if mode == "Geometry (Parts)":
            self._render_geometry(color_mode="parts")
        elif mode == "Geometry (Materials)":
            self._render_geometry(color_mode="materials")
        elif mode == "Geometry (BC Overlay)":
            self._render_geometry(color_mode="bc")
        elif mode == "Heat Flux":
            self._render_heat_flux()
        elif mode == "3D Mesh":
            self._render_mesh()
        elif mode == "Temperature":
            if self._result_data is not None:
                self.show_temperature_snapshot(self._last_snapshot_idx)

    @staticmethod
    def _hex_to_rgb(h: str) -> Tuple[int, int, int]:
        h = h.lstrip("#")
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)

    def _material_color_map(self) -> Dict[str, str]:
        cmap: Dict[str, str] = {}
        if self._state is None:
            return cmap
        extra_idx = 0
        for pname in self._state.part_names:
            mname = self._state.part_materials.get(pname, "tungsten")
            if mname not in cmap:
                key = mname.lower()
                if key in MATERIAL_COLORS:
                    cmap[mname] = MATERIAL_COLORS[key]
                else:
                    cmap[mname] = PART_PALETTE[extra_idx % len(PART_PALETTE)]
                    extra_idx += 1
        return cmap

    def _render_geometry(self, color_mode: str = "parts") -> None:
        self.plotter.clear()
        self.plotter.add_axes()
        self._highlight_actor = None
        if self._pick_poly is None or self._pick_data is None or self._state is None:
            return

        part_names = [str(n) for n in self._pick_data["part_names"]]
        visible_names = self._visible_part_names(part_names)

        # When a section plane is active in Parts or Materials mode AND a 3D mesh exists,
        # slice/clip the solid tetrahedral volume so the material interior is solid, not hollow!
        vol_mesh = self._get_volume_mesh() if (self._clip_axis != "none" and color_mode in ("parts", "materials")) else None
        if vol_mesh is not None and "part_id" in vol_mesh.cell_data:
            # meshio/CADMesh stores 1-based part_id
            cell_pids = np.asarray(vol_mesh.cell_data["part_id"], dtype=int) - 1
            vis_mask = np.isin(cell_pids, [i for i, n in enumerate(part_names) if n in visible_names])
            sub_vol = vol_mesh.extract_cells(np.flatnonzero(vis_mask)) if np.any(vis_mask) else vol_mesh
            sub_pids = np.asarray(sub_vol.cell_data["part_id"], dtype=int) - 1
            rgb = np.zeros((sub_vol.n_cells, 3), dtype=np.uint8)
            mat_colors = self._material_color_map()
            for p_idx, p_name in enumerate(part_names):
                if color_mode == "materials":
                    col = mat_colors.get(self._state.part_materials.get(p_name, "tungsten"), "#94a3b8")
                else:
                    col = "#475569" if "graphite" in p_name.lower() or "head" in p_name.lower() else PART_PALETTE[p_idx % len(PART_PALETTE)]
                rgb[sub_pids == p_idx] = self._hex_to_rgb(col)
            sub_vol.cell_data["display_rgb"] = rgb
            sectioned = self._apply_section(sub_vol)
            self._add_ghost_context()
            if sectioned.n_cells > 0:
                self.plotter.add_mesh(
                    sectioned,
                    scalars="display_rgb",
                    rgb=True,
                    show_edges=self.edges_checkbox.isChecked(),
                    edge_color="#0f172a",
                    smooth_shading=False,
                    pickable=False,
                )
            else:
                self.plotter.add_text("Section plane is outside model bounds.", position="upper_left", color="white", font_size=12)
            if color_mode == "materials":
                self.plotter.add_legend([[m, c] for m, c in mat_colors.items()], bcolor="#1e293b", face="rectangle", size=(0.18, 0.20))
            self.plotter.add_text(
                f"{self._section_style}: {self._clip_axis} = {self._clip_offset_mm:g} mm ({color_mode})",
                position="upper_left", color="white", font_size=12,
            )
            if self.arrows_checkbox.isChecked():
                self._add_flux_arrows()
            self.plotter.disable_picking()
            return

        part_ids = self._pick_data["part_ids"]
        surf_ids = self._pick_data["surface_ids"]
        n_cells = self._pick_poly.n_cells
        rgb = np.zeros((n_cells, 3), dtype=np.uint8)
        mat_colors = self._material_color_map()

        if color_mode == "bc":
            kind_lookup = {(s.part_name, s.surface_id): s.kind for s in self._state.surfaces}
            for p_idx, p_name in enumerate(part_names):
                p_mask = part_ids == p_idx
                for s_id in np.unique(surf_ids[p_mask]):
                    kind = kind_lookup.get((p_name, int(s_id)), "unassigned")
                    rgb[p_mask & (surf_ids == s_id)] = self._hex_to_rgb(BC_COLORS.get(kind, "#a855f7"))
        elif color_mode == "materials":
            for p_idx, p_name in enumerate(part_names):
                col = mat_colors.get(self._state.part_materials.get(p_name, "tungsten"), "#94a3b8")
                rgb[part_ids == p_idx] = self._hex_to_rgb(col)
        else:
            for p_idx, p_name in enumerate(part_names):
                col = "#475569" if "graphite" in p_name.lower() or "head" in p_name.lower() else PART_PALETTE[p_idx % len(PART_PALETTE)]
                rgb[part_ids == p_idx] = self._hex_to_rgb(col)

        self._pick_poly.cell_data["display_rgb"] = rgb
        vis_mask = np.isin(part_ids, [i for i, n in enumerate(part_names) if n in visible_names])
        if np.all(vis_mask):
            base_poly = self._pick_poly
        elif np.any(vis_mask):
            base_poly = self._pick_poly.extract_cells(np.flatnonzero(vis_mask)).extract_surface()
        else:
            base_poly = self._pick_poly

        self._visible_poly = self._apply_section(base_poly) if self._clip_axis != "none" else base_poly
        self._add_ghost_context()
        if self._visible_poly.n_cells > 0:
            self.plotter.add_mesh(
                self._visible_poly,
                scalars="display_rgb",
                rgb=True,
                show_edges=self.edges_checkbox.isChecked(),
                edge_color="#1e293b",
                smooth_shading=False,
                pickable=(self._clip_axis == "none"),
            )
        if color_mode == "bc":
            legend = [[k, v] for k, v in BC_COLORS.items()]
            self.plotter.add_legend(legend, bcolor="#1e293b", face="rectangle", size=(0.18, 0.24))
        elif color_mode == "materials":
            legend = [[m, c] for m, c in mat_colors.items()]
            self.plotter.add_legend(legend, bcolor="#1e293b", face="rectangle", size=(0.18, 0.20))
        if self.arrows_checkbox.isChecked():
            self._add_flux_arrows()
        if self._clip_axis == "none":
            self._redraw_selection_highlight()
            self._update_picking(self.pick_checkbox.isChecked())
        else:
            self.plotter.disable_picking()

    def _add_flux_arrows(self) -> None:
        """Overlay 3D incoming heat-flux arrows (and B-field arrow when directional)."""
        centers = None
        dirs = None
        incoming_global = None
        b_down_global = None
        bounds = None

        if self._result_data is not None and not self._flux_dirty and "heated_centers_mm" in self._result_data:
            centers = self._result_data["heated_centers_mm"]
            normals = self._result_data["heated_normals"]
            q_mw = self._result_data["heated_q_perp_MW_m2"]
            active = q_mw > 1e-6
            if np.any(active):
                centers = centers[active]
                normals = normals[active]
                if "flux_incoming_dir" in self._result_data:
                    incoming_global = self._result_data["flux_incoming_dir"]
                    dirs = np.broadcast_to(incoming_global, centers.shape).copy()
                    b_down_global = self._result_data.get("flux_b_down")
                else:
                    dirs = -normals
            else:
                centers = None
            pts = self._result_data["points_mm"]
            bounds = (pts.min(axis=0), pts.max(axis=0))
        elif self._pick_poly is not None and self._pick_data is not None and self._state is not None:
            part_names = [str(n) for n in self._pick_data["part_names"]]
            part_ids = self._pick_data["part_ids"]
            surf_ids = self._pick_data["surface_ids"]
            heated_keys = {(s.part_name, s.surface_id) for s in self._state.surfaces if s.kind == "heated"}
            mask = np.zeros(len(part_ids), dtype=bool)
            for p_idx, p_name in enumerate(part_names):
                p_mask = part_ids == p_idx
                for s_id in np.unique(surf_ids[p_mask]):
                    if (p_name, int(s_id)) in heated_keys:
                        mask |= p_mask & (surf_ids == s_id)
            if np.any(mask):
                idx = np.flatnonzero(mask)
                pts_tri = self._pick_data["points_mm"][self._pick_data["triangles"][idx]]
                centers = pts_tri.mean(axis=1)
                normals = self._pick_normals[idx] if self._pick_normals is not None else np.tile([0.0, 0.0, 1.0], (len(idx), 1))
                if self._state.physics.load_mode == "directional":
                    incoming_global = self._state.physics.incoming_unit_vector()
                    dirs = np.broadcast_to(incoming_global, centers.shape).copy()
                else:
                    dirs = -normals
            pts = self._pick_data["points_mm"]
            bounds = (pts.min(axis=0), pts.max(axis=0))

        if bounds is None:
            return
        span = float(np.linalg.norm(bounds[1] - bounds[0]))
        arrow_len = max(span * 0.11, 2.5)

        if centers is not None and dirs is not None and len(centers) > 0:
            n_max = 32
            step = max(1, len(centers) // n_max)
            c_sub = centers[::step]
            d_sub = dirs[::step]
            norms = np.linalg.norm(d_sub, axis=1, keepdims=True)
            valid = norms[:, 0] > 1e-12
            c_sub = c_sub[valid]
            d_sub = d_sub[valid] / norms[valid]
            # Place arrow tip right at the heated surface (tail upstream along -d).
            origins = c_sub - d_sub * arrow_len
            pdata = pv.PolyData(origins)
            pdata["vec"] = d_sub * arrow_len
            glyphs = pdata.glyph(orient="vec", scale="vec", factor=1.0, geom=pv.Arrow(tip_length=0.3, tip_radius=0.1, shaft_radius=0.035))
            self.plotter.add_mesh(glyphs, color="#fb923c", lighting=True, pickable=False)

        # Large reference direction arrow(s) beside the assembly
        if incoming_global is not None:
            mid = 0.5 * (bounds[0] + bounds[1])
            ref_len = max(span * 0.24, 6.0)
            inc_u = incoming_global / np.linalg.norm(incoming_global)
            inc_origin = np.array([bounds[1][0] + ref_len * 0.35, mid[1], bounds[1][2] + 3.0]) - 0.5 * ref_len * inc_u
            self.plotter.add_mesh(pv.Arrow(start=inc_origin, direction=inc_u, scale=ref_len), color="#fb923c", pickable=False)
            self.plotter.add_point_labels(
                [inc_origin + ref_len * inc_u], ["Heat flux"], font_size=12, text_color="#fb923c",
                shape_opacity=0, show_points=False, always_visible=True,
            )
            if b_down_global is not None and np.linalg.norm(b_down_global) > 0:
                b_u = b_down_global / np.linalg.norm(b_down_global)
                b_origin = np.array([bounds[0][0] - ref_len * 0.35, mid[1], bounds[1][2] + 3.0]) - 0.5 * ref_len * b_u
                self.plotter.add_mesh(pv.Arrow(start=b_origin, direction=b_u, scale=ref_len), color="#78efb2", pickable=False)
                self.plotter.add_point_labels(
                    [b_origin + ref_len * b_u], ["Magnetic field B"], font_size=12, text_color="#78efb2",
                    shape_opacity=0, show_points=False, always_visible=True,
                )

    def _render_heat_flux(self) -> None:
        self.plotter.clear()
        self.plotter.add_axes()
        self.plotter.disable_picking()
        self._highlight_actor = None

        # Dim background solid context
        if self._pick_poly is not None:
            self.plotter.add_mesh(self._pick_poly, color="#334155", opacity=0.85, show_edges=False, pickable=False)

        if self._result_data is not None and not self._flux_dirty and "heated_triangles" in self._result_data:
            h_poly = _polydata_from_triangles(self._result_data["points_mm"], self._result_data["heated_triangles"])
            q_mw = self._result_data["heated_q_perp_MW_m2"]
            h_poly.cell_data["q_perp [MW/m²]"] = q_mw
            q_max = max(float(np.max(q_mw)), 1e-6)
            self.plotter.add_mesh(
                h_poly,
                scalars="q_perp [MW/m²]",
                cmap="inferno",
                clim=(0.0, q_max),
                show_edges=self.edges_checkbox.isChecked(),
                show_scalar_bar=True,
                scalar_bar_args={"title": "Heat flux q_perp [MW/m²]", "color": "white"},
                lighting=False,
            )
            self.plotter.add_text(f"Peak surface heat flux: {q_max:.2f} MW/m²", position="upper_left", color="white", font_size=12)
        elif self._pick_poly is not None and self._pick_data is not None and self._state is not None:
            part_names = [str(n) for n in self._pick_data["part_names"]]
            part_ids = self._pick_data["part_ids"]
            surf_ids = self._pick_data["surface_ids"]
            heated_keys = {(s.part_name, s.surface_id) for s in self._state.surfaces if s.kind == "heated"}
            mask = np.zeros(len(part_ids), dtype=bool)
            for p_idx, p_name in enumerate(part_names):
                p_mask = part_ids == p_idx
                for s_id in np.unique(surf_ids[p_mask]):
                    if (p_name, int(s_id)) in heated_keys:
                        mask |= p_mask & (surf_ids == s_id)
            if np.any(mask):
                idx = np.flatnonzero(mask)
                sub = _polydata_from_triangles(self._pick_data["points_mm"], self._pick_data["triangles"][idx])
                if self._state.physics.load_mode == "directional":
                    normals = self._pick_normals[idx] if self._pick_normals is not None else np.tile([0.0, 0.0, 1.0], (len(idx), 1))
                    d = self._state.physics.incoming_unit_vector()
                    q_cells = float(self._state.physics.q_parallel_MW_m2) * np.maximum(0.0, -(normals @ d))
                    q_max = max(float(q_cells.max()), 1e-6)
                    title = f"Preview directional q_perp (α_B={self._state.physics.alpha_B_deg:g}°, az={self._state.physics.azimuth_deg:g}°, max={q_max:.2f} MW/m²)"
                else:
                    q_val = float(self._state.physics.q_perp_MW_m2) if self._state.physics.load_mode == "uniform" else 1.0
                    q_cells = np.full(sub.n_cells, q_val, dtype=float)
                    q_max = max(q_val, 1e-6)
                    title = f"Heat flux preview ({self._state.physics.load_mode}: {q_val:.2f} MW/m²)"
                sub.cell_data["q_perp [MW/m²]"] = q_cells
                self.plotter.add_mesh(
                    sub,
                    scalars="q_perp [MW/m²]",
                    cmap="inferno",
                    clim=(0.0, q_max),
                    show_edges=self.edges_checkbox.isChecked(),
                    show_scalar_bar=True,
                    scalar_bar_args={"title": "Preview q_perp [MW/m²]", "color": "white"},
                    lighting=False,
                )
                self.plotter.add_text(title, position="upper_left", color="white", font_size=12)
            else:
                self.plotter.add_text("No 'heated' surfaces assigned.", position="upper_left", color="white", font_size=12)
        else:
            self.plotter.add_text("Build geometry or run a study to view heat flux.", position="upper_left", color="white", font_size=12)

        if self.arrows_checkbox.isChecked():
            self._add_flux_arrows()

    def _render_mesh(self) -> None:
        self.plotter.clear()
        self.plotter.add_axes()
        self.plotter.disable_picking()
        grid = self._get_volume_mesh()
        if grid is None:
            self.plotter.add_text("No 3D mesh generated yet.", position="upper_left", color="white", font_size=12)
            return
        # Render extracted outer surface when unclipped (5-10x faster than rendering all internal tets).
        disp = self._mesh_surface if (self._clip_axis == "none" and self._mesh_surface is not None) else self._apply_section(grid)
        self._add_ghost_context()
        if disp.n_cells == 0:
            self.plotter.add_text("Section plane is outside mesh bounds.", position="upper_left", color="white", font_size=12)
            return
        self.plotter.add_mesh(
            disp,
            scalars="part_id" if "part_id" in disp.cell_data else None,
            cmap="tab10",
            show_edges=True,
            edge_color="#0f172a",
            show_scalar_bar=False,
        )
        if self._clip_axis == "none":
            self.plotter.reset_camera()

    def set_clip(self, axis: str, offset_mm: float, snapshot_idx: int) -> None:
        self._clip_axis = axis
        self._clip_offset_mm = float(offset_mm)
        self._last_snapshot_idx = int(snapshot_idx)
        self.clip_combo.blockSignals(True)
        self.clip_combo.setCurrentText(axis)
        self.clip_combo.blockSignals(False)
        self.clip_offset_spin.blockSignals(True)
        self.clip_offset_spin.setValue(float(offset_mm))
        self.clip_offset_spin.blockSignals(False)
        self._rerender()

    def show_temperature_snapshot(self, snapshot_idx: int) -> None:
        self.plotter.clear()
        self.plotter.add_axes()
        self.plotter.disable_picking()
        if self._result_data is None or not self._result_grids:
            return
        temps_all = self._result_data["temperature"]
        idx = int(np.clip(snapshot_idx, 0, len(temps_all) - 1))
        self._last_snapshot_idx = idx
        T_snap = temps_all[idx]
        t_s = float(self._result_data["snapshot_time"][idx])
        clim = (float(temps_all.min()), max(float(temps_all.max()), float(temps_all.min()) + 1.0))

        first = True
        self._add_ghost_context()
        visible_names = self._visible_part_names(list(self._result_grids.keys()))
        for name, grid in self._result_grids.items():
            if name not in visible_names:
                continue
            dofs = self._result_data[f"{name}_dofs"]
            grid.point_data["Temperature [K]"] = T_snap[dofs]
            disp = self._apply_section(grid)
            if disp.n_cells == 0:
                continue
            self.plotter.add_mesh(
                disp,
                scalars="Temperature [K]",
                cmap="inferno",
                clim=clim,
                show_edges=self.edges_checkbox.isChecked(),
                show_scalar_bar=first,
                scalar_bar_args={"title": "Temperature [K]", "color": "white"},
            )
            first = False
        self.plotter.add_text(f"t = {t_s:.3f} s  |  max T = {T_snap.max():.1f} K", position="upper_left", color="white", font_size=12)
        if self.arrows_checkbox.isChecked():
            self._add_flux_arrows()

    # ------------------------------------------------------------------
    # Tier 2: 3D Face Picking & Highlighting
    # ------------------------------------------------------------------
    def _update_picking(self, enabled: bool) -> None:
        try:
            self.plotter.disable_picking()
        except Exception:
            pass
        mode = self.mode_combo.currentText()
        if not enabled or self._pick_poly is None or self._clip_axis != "none" or mode not in (
            "Geometry (Parts)", "Geometry (Materials)", "Geometry (BC Overlay)"
        ):
            return
        self.plotter.enable_surface_point_picking(
            callback=self._on_surface_point_picked,
            show_message=False,
            show_point=False,
            left_clicking=True,
            use_picker=True,
            clear_on_no_selection=False,
            tolerance=0.005,
        )

    def _on_surface_point_picked(self, point, picker=None) -> None:
        poly = self._visible_poly if self._visible_poly is not None else self._pick_poly
        if poly is None or self._pick_data is None or point is None:
            return
        cell_id = -1
        if picker is not None and hasattr(picker, "GetCellId"):
            try:
                cell_id = int(picker.GetCellId())
            except Exception:
                cell_id = -1
        if cell_id < 0 or cell_id >= poly.n_cells:
            cell_id = int(poly.find_closest_cell(point))
        if cell_id < 0 or cell_id >= poly.n_cells:
            return
        part_names = [str(n) for n in self._pick_data["part_names"]]
        part_name = part_names[int(poly.cell_data["part_id"][cell_id])]
        surf_id = int(poly.cell_data["surface_id"][cell_id])
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication
        additive = bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.ControlModifier)
        if not additive:
            self._selected_surfaces = {(part_name, surf_id)}
        else:
            key = (part_name, surf_id)
            if key in self._selected_surfaces:
                self._selected_surfaces.remove(key)
            else:
                self._selected_surfaces.add(key)
        self._update_selection_label()
        self._redraw_selection_highlight()
        self.surface_picked.emit(part_name, surf_id, additive)

    def highlight_surfaces(self, surfaces: List[Tuple[str, int]]) -> None:
        self._selected_surfaces = set(surfaces)
        self._update_selection_label()
        self._redraw_selection_highlight()

    def _redraw_selection_highlight(self) -> None:
        if self._highlight_actor is not None:
            try:
                self.plotter.remove_actor(self._highlight_actor)
            except Exception:
                pass
            self._highlight_actor = None
        if not self._selected_surfaces or self._pick_poly is None or self._pick_data is None:
            return
        part_names = [str(n) for n in self._pick_data["part_names"]]
        part_ids = self._pick_data["part_ids"]
        surf_ids = self._pick_data["surface_ids"]
        mask = np.zeros(len(part_ids), dtype=bool)
        for p_name, s_id in self._selected_surfaces:
            if p_name in part_names:
                p_idx = part_names.index(p_name)
                mask |= (part_ids == p_idx) & (surf_ids == s_id)
        if not np.any(mask):
            return
        sub = self._pick_poly.extract_cells(np.flatnonzero(mask))
        self._highlight_actor = self.plotter.add_mesh(
            sub, color="#fde047", opacity=0.85, show_edges=True, edge_color="#ca8a04", pickable=False
        )

    def export_screenshot(self, path: str) -> None:
        self.plotter.screenshot(path)
