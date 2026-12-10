"""Interactive PySide6 + PyVistaQt desktop workbench for pfc_thermal."""
from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QProcess, Qt
from PySide6.QtGui import QAction, QKeySequence, QUndoCommand, QUndoStack
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QStackedWidget,
    QTabWidget,
    QToolBar,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .panels import GeometryPanel, MaterialsPanel, MeshPanel, PhysicsPanel, ResultsPanel, StudyPanel
from .plots import DimensionsPlotWidget, HistoryPlotWidget, LoadPreviewWidget
from .state import CustomMaterialSpec, ProjectState, StudyConfig, StudyRecord, SurfaceInfo
from .viewport import PyVistaViewport


# ---------------------------------------------------------------------------
# Undoable model commands (Tier 2)
# ---------------------------------------------------------------------------
class SetMaterialCommand(QUndoCommand):
    def __init__(self, window: "MainWindow", part_name: str, old_mat: str, new_mat: str):
        super().__init__(f"Assign {new_mat} to {part_name}")
        self._win = window
        self._part = part_name
        self._old = old_mat
        self._new = new_mat

    def redo(self):
        self._win.state.part_materials[self._part] = self._new
        self._win.materials_panel.sync_from_state(self._win.state)
        if self._win.viewport.mode_combo.currentText() == "Geometry (Materials)":
            self._win.viewport._rerender()

    def undo(self):
        self._win.state.part_materials[self._part] = self._old
        self._win.materials_panel.sync_from_state(self._win.state)
        if self._win.viewport.mode_combo.currentText() == "Geometry (Materials)":
            self._win.viewport._rerender()


class SetSurfaceBCCommand(QUndoCommand):
    def __init__(self, window: "MainWindow", keys: List[Tuple[str, int]], new_kind: str, mirror: bool = True):
        super().__init__(f"Assign '{new_kind}' to {len(keys)} face(s)")
        self._win = window
        self._keys = list(keys)
        self._new_kind = new_kind
        self._mirror = bool(mirror)
        self._old_kinds: Dict[Tuple[str, int], str] = {}

    def redo(self):
        before = {(s.part_name, s.surface_id): s.kind for s in self._win.state.surfaces}
        self._old_kinds.clear()
        for part_name, surf_id in self._keys:
            for changed_p, changed_id in self._win.state.set_surface_kind(
                part_name, surf_id, self._new_kind, mirror=self._mirror
            ):
                key = (changed_p, changed_id)
                if key not in self._old_kinds and key in before:
                    self._old_kinds[key] = before[key]
        self._win._bc_dirty = True
        self._win._refresh_bc_views()

    def undo(self):
        for (part_name, surf_id), old_kind in self._old_kinds.items():
            self._win.state.set_surface_kind(part_name, surf_id, old_kind, mirror=False)
        self._win._bc_dirty = True
        self._win._refresh_bc_views()


class DeleteStudyCommand(QUndoCommand):
    def __init__(self, window: "MainWindow", row: int):
        rec = window.state.studies[row]
        super().__init__(f"Delete study '{rec.name}'")
        self._win = window
        self._row = row
        self._rec = rec

    def redo(self):
        if 0 <= self._row < len(self._win.state.studies):
            self._win.state.studies.pop(self._row)
            self._win.results_panel.sync_from_state(self._win.state)

    def undo(self):
        self._win.state.studies.insert(self._row, self._rec)
        self._win.results_panel.sync_from_state(self._win.state)


# ---------------------------------------------------------------------------
# Main Application Window
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self, project_path: Optional[str] = None):
        super().__init__()
        self.setWindowTitle("pfc_thermal Studio — Thermal Modeling Workbench")
        self.resize(1520, 920)

        self._temp_dir = tempfile.TemporaryDirectory(prefix="pfc_thermal_gui_")
        self.project_file: Optional[Path] = None
        self.state = ProjectState(work_dir=self._temp_dir.name)
        self.undo_stack = QUndoStack(self)
        self._process: Optional[QProcess] = None
        self._active_cmd: Optional[str] = None
        self._worker_busy = False
        self._stdout_buf = ""
        self._bc_dirty = False

        self._build_ui()
        self._build_menus()
        self._sync_all_panels()
        self.history_plot.clear()
        self.load_preview.clear()
        self.dimensions_plot.plot_state(self.state)
        self._update_visible_tabs("Geometry")
        self._ensure_worker_process()

        if project_path:
            self.open_project(Path(project_path))

    def closeEvent(self, event):
        if self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning:
            try:
                self._process.write(b'{"cmd": "quit"}\n')
                self._process.closeWriteChannel()
                if not self._process.waitForFinished(1000):
                    self._process.kill()
                    self._process.waitForFinished(1000)
            except Exception:
                self._process.kill()
        try:
            self._temp_dir.cleanup()
        except Exception:
            pass
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self):
        # Center tabs: 3D PyVista viewport + Sample Dimensions + 1D History + Load Preview
        self.center_tabs = QTabWidget()
        self.viewport = PyVistaViewport(self)
        self.dimensions_plot = DimensionsPlotWidget(self)
        self.history_plot = HistoryPlotWidget(self)
        self.load_preview = LoadPreviewWidget(self)
        self.center_tabs.addTab(self.viewport, "3D View (PyVista)")
        self.center_tabs.addTab(self.dimensions_plot, "Sample Dimensions")
        self.center_tabs.addTab(self.history_plot, "1D Temperature History")
        self.center_tabs.addTab(self.load_preview, "Heat-Flux Load Preview")
        self.setCentralWidget(self.center_tabs)

        # Left dock: Model Builder Tree
        self.tree = QTreeWidget()
        self.tree.setHeaderLabel("Model Builder")
        self.tree.setMinimumWidth(190)
        self._tree_nodes = {}
        for idx, label in enumerate(("Geometry", "Materials", "Physics & BCs", "Mesh", "Study", "Results")):
            item = QTreeWidgetItem([label])
            item.setData(0, Qt.ItemDataRole.UserRole, idx)
            self.tree.addTopLevelItem(item)
            self._tree_nodes[label] = item
        self.tree.currentItemChanged.connect(self._on_tree_select)

        tree_dock = QDockWidget("Model Builder", self)
        tree_dock.setWidget(self.tree)
        tree_dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, tree_dock)

        # Middle-left dock: Settings stack
        self.settings_stack = QStackedWidget()
        self.settings_stack.setMinimumWidth(340)
        self.geometry_panel = GeometryPanel()
        self.materials_panel = MaterialsPanel()
        self.physics_panel = PhysicsPanel()
        self.mesh_panel = MeshPanel()
        self.study_panel = StudyPanel()
        self.results_panel = ResultsPanel()

        for panel in (
            self.geometry_panel,
            self.materials_panel,
            self.physics_panel,
            self.mesh_panel,
            self.study_panel,
            self.results_panel,
        ):
            self.settings_stack.addWidget(panel)

        settings_dock = QDockWidget("Settings", self)
        settings_dock.setWidget(self.settings_stack)
        settings_dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, settings_dock)
        self.splitDockWidget(tree_dock, settings_dock, Qt.Orientation.Horizontal)

        # Bottom dock: Solver Console & Progress Bar
        bottom_widget = QWidget()
        b_layout = QVBoxLayout(bottom_widget)
        b_layout.setContentsMargins(4, 4, 4, 4)
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(1000)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        b_layout.addWidget(self.log_box)
        b_layout.addWidget(self.progress_bar)

        console_dock = QDockWidget("Messages & Progress", self)
        console_dock.setWidget(bottom_widget)
        console_dock.setMaximumHeight(180)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, console_dock)

        # Wire panel signals
        self.geometry_panel.build_requested.connect(self._run_build_geometry)
        self.materials_panel.material_changed.connect(self._on_material_changed)
        self.materials_panel.custom_material_saved.connect(self._on_custom_material_saved)
        self.materials_panel.custom_material_deleted.connect(self._on_custom_material_deleted)
        self.physics_panel.surface_bc_changed.connect(self._on_surface_bc_changed)
        self.physics_panel.surfaces_selected.connect(self.viewport.highlight_surfaces)
        self.physics_panel.fetch_shot_requested.connect(self._run_fetch_shot)
        self.physics_panel.preview_load_requested.connect(self._preview_heat_flux_load)
        self.physics_panel.physics_edited.connect(self._on_physics_edited)
        self.viewport.surface_picked.connect(self._on_3d_surface_picked)
        self.mesh_panel.mesh_requested.connect(self._run_mesh)
        self.study_panel.run_requested.connect(self._run_solve)
        self.study_panel.cancel_requested.connect(self._cancel_worker)
        self.results_panel.study_selected.connect(self._on_study_selected)
        self.results_panel.snapshot_changed.connect(self.viewport.show_temperature_snapshot)
        self.results_panel.clip_changed.connect(self.viewport.set_clip)
        self.results_panel.compare_requested.connect(self._on_compare_studies)
        self.results_panel.delete_study_requested.connect(self._on_delete_study)
        self.results_panel.load_study_settings_requested.connect(self._on_load_study_settings)
        self.results_panel.export_png_requested.connect(self._export_3d_png)
        self.results_panel.export_csv_requested.connect(self._export_comparison_csv)

        self.tree.setCurrentItem(self._tree_nodes["Geometry"])

    def _build_menus(self):
        file_menu = self.menuBar().addMenu("&File")
        new_act = QAction("&New Project", self)
        new_act.setShortcut(QKeySequence.StandardKey.New)
        new_act.triggered.connect(self._new_project)
        open_act = QAction("&Open Project...", self)
        open_act.setShortcut(QKeySequence.StandardKey.Open)
        open_act.triggered.connect(self._open_project_dialog)
        save_act = QAction("&Save Project", self)
        save_act.setShortcut(QKeySequence.StandardKey.Save)
        save_act.triggered.connect(self._save_project)
        save_as_act = QAction("Save Project &As...", self)
        save_as_act.triggered.connect(self._save_project_as)
        quit_act = QAction("&Quit", self)
        quit_act.triggered.connect(self.close)
        for act in (new_act, open_act, save_act, save_as_act, quit_act):
            file_menu.addAction(act)

        edit_menu = self.menuBar().addMenu("&Edit")
        undo_act = self.undo_stack.createUndoAction(self, "&Undo")
        undo_act.setShortcut(QKeySequence.StandardKey.Undo)
        redo_act = self.undo_stack.createRedoAction(self, "&Redo")
        redo_act.setShortcut(QKeySequence.StandardKey.Redo)
        edit_menu.addAction(undo_act)
        edit_menu.addAction(redo_act)

        toolbar = QToolBar("Main Toolbar", self)
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        toolbar.addAction(open_act)
        toolbar.addAction(save_act)
        toolbar.addSeparator()
        toolbar.addAction(undo_act)
        toolbar.addAction(redo_act)
        toolbar.addSeparator()
        build_act = QAction("Build Geometry", self)
        build_act.triggered.connect(self._run_build_geometry)
        mesh_act = QAction("Generate Mesh", self)
        mesh_act.triggered.connect(self._run_mesh)
        run_act = QAction("Compute Study", self)
        run_act.triggered.connect(self._run_solve)
        toolbar.addAction(build_act)
        toolbar.addAction(mesh_act)
        toolbar.addAction(run_act)

    # ------------------------------------------------------------------
    # State Sync & Logging
    # ------------------------------------------------------------------
    def log(self, text: str) -> None:
        self.log_box.appendPlainText(text)

    def _sync_all_panels(self) -> None:
        self.geometry_panel.sync_from_state(self.state)
        self.materials_panel.sync_from_state(self.state)
        self.physics_panel.sync_from_state(self.state)
        self.mesh_panel.sync_from_state(self.state)
        self.study_panel.sync_from_state(self.state)
        self.results_panel.sync_from_state(self.state)

    def _collect_all_panels(self) -> None:
        self.geometry_panel.write_to_state(self.state)
        self.physics_panel.write_to_state(self.state)
        self.mesh_panel.write_to_state(self.state)
        self.study_panel.write_to_state(self.state)

    def _refresh_bc_views(self) -> None:
        self.physics_panel.sync_surfaces_from_state(self.state)
        self.viewport._update_selection_label()
        if self.viewport.mode_combo.currentText() in (
            "Geometry (Parts)", "Geometry (Materials)", "Geometry (BC Overlay)", "Heat Flux"
        ):
            self.viewport._rerender()

    def _update_visible_tabs(self, label: str) -> None:
        """Show Temperature and Heat-Flux plot tabs only in Study / Results, and Dimensions in Geometry."""
        idx_dim = self.center_tabs.indexOf(self.dimensions_plot)
        idx_hist = self.center_tabs.indexOf(self.history_plot)
        idx_flux = self.center_tabs.indexOf(self.load_preview)
        self.center_tabs.setTabVisible(idx_dim, label == "Geometry")
        show_plots = label in ("Study", "Results")
        self.center_tabs.setTabVisible(idx_hist, show_plots)
        self.center_tabs.setTabVisible(idx_flux, show_plots)
        if not self.center_tabs.isTabVisible(self.center_tabs.currentIndex()):
            self.center_tabs.setCurrentWidget(self.viewport)

    def _on_tree_select(self, current: QTreeWidgetItem, _previous):
        if current is None:
            return
        idx = int(current.data(0, Qt.ItemDataRole.UserRole))
        self.settings_stack.setCurrentIndex(idx)
        # Auto-switch 3D view and center tabs per Model Builder node.
        label = current.text(0)
        self._update_visible_tabs(label)
        cur_mode = self.viewport.mode_combo.currentText()
        show_arrows = label == "Physics & BCs"
        self.viewport.arrows_checkbox.blockSignals(True)
        self.viewport.arrows_checkbox.setChecked(show_arrows)
        self.viewport.arrows_checkbox.blockSignals(False)
        if label == "Mesh":
            if self.state.mesh_vtu_path:
                self.viewport.mode_combo.setCurrentText("3D Mesh")
        elif label == "Geometry":
            if cur_mode != "Geometry (Parts)":
                self.viewport.mode_combo.setCurrentText("Geometry (Parts)")
            else:
                self.viewport._rerender()
        elif label == "Materials":
            if cur_mode != "Geometry (Materials)":
                self.viewport.mode_combo.setCurrentText("Geometry (Materials)")
            else:
                self.viewport._rerender()
        elif label == "Physics & BCs":
            if cur_mode != "Geometry (BC Overlay)":
                self.viewport.mode_combo.setCurrentText("Geometry (BC Overlay)")
            else:
                self.viewport._rerender()
        elif label == "Study":
            if cur_mode not in ("Heat Flux", "Temperature"):
                self.viewport.mode_combo.setCurrentText("Heat Flux")
            else:
                self.viewport._rerender()
        elif label == "Results":
            if self.state.studies and cur_mode != "Temperature":
                self.viewport.mode_combo.setCurrentText("Temperature")
            else:
                self.viewport._rerender()

    # ------------------------------------------------------------------
    # Project File Actions
    # ------------------------------------------------------------------
    def _new_project(self):
        self.project_file = None
        self.state = ProjectState(work_dir=self._temp_dir.name)
        self._bc_dirty = False
        self.undo_stack.clear()
        self._sync_all_panels()
        self.viewport.clear_results()
        self.viewport.plotter.clear()
        self.history_plot.clear()
        self.load_preview.clear()
        self.dimensions_plot.plot_state(self.state)
        self.log("Started new project.")

    def _open_project_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Project", "", "PFC Thermal Project (*.pfc.json *.json)")
        if path:
            self.open_project(Path(path))

    def open_project(self, path: Path):
        try:
            self.state = ProjectState.load(path)
            if not self.state.work_dir:
                self.state.work_dir = str(path.parent)
            self.project_file = path
            self._bc_dirty = False
            self.undo_stack.clear()
            self._sync_all_panels()
            self.viewport.clear_results()
            if self.state.pick_mesh_path and Path(self.state.pick_mesh_path).exists():
                self.viewport.load_geometry(self.state)
            self.dimensions_plot.plot_state(self.state)
            self.log(f"Loaded project: {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Open Project Failed", str(exc))

    def _persist_artifacts_beside(self, project_path: Path) -> None:
        """Copy temporary session artifacts into a persistent sibling folder beside project_path."""
        temp_root = Path(self._temp_dir.name).resolve()
        cur_work = Path(self.state.work_dir).resolve() if self.state.work_dir else temp_root
        if cur_work != temp_root:
            return
        stem = project_path.name
        if stem.endswith(".pfc.json"):
            stem = stem[: -len(".pfc.json")]
        else:
            stem = project_path.stem
        dest_dir = project_path.parent / f"{stem}_files"
        dest_dir.mkdir(parents=True, exist_ok=True)

        def _copy_if_temp(p_str: str, sidecars: Tuple[str, ...] = ()) -> str:
            if not p_str:
                return p_str
            src = Path(p_str)
            if not src.exists():
                return p_str
            try:
                src.resolve().relative_to(temp_root)
            except ValueError:
                return p_str
            dst = dest_dir / src.name
            shutil.copy2(src, dst)
            for suffix in sidecars:
                sc = src.with_suffix(suffix)
                if sc.exists():
                    shutil.copy2(sc, dest_dir / sc.name)
            return str(dst)

        self.state.step_path = _copy_if_temp(self.state.step_path, sidecars=(".json",))
        self.state.pick_mesh_path = _copy_if_temp(self.state.pick_mesh_path)
        self.state.mesh_vtu_path = _copy_if_temp(self.state.mesh_vtu_path, sidecars=(".labels.json", ".msh"))
        self.state.physics.shot_snapshot_path = _copy_if_temp(self.state.physics.shot_snapshot_path)
        self.state.physics.shot_history_path = _copy_if_temp(self.state.physics.shot_history_path)
        for rec in self.state.studies:
            rec.result_npz = _copy_if_temp(rec.result_npz)
        self.state.work_dir = str(dest_dir)

    def _save_project(self):
        if self.project_file is None:
            return self._save_project_as()
        self._collect_all_panels()
        self._persist_artifacts_beside(self.project_file)
        self.state.save(self.project_file)
        self.log(f"Saved project: {self.project_file}")

    def _save_project_as(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save Project", "project.pfc.json", "PFC Thermal Project (*.pfc.json)")
        if not path:
            return
        self.project_file = Path(path)
        self._save_project()

    # ------------------------------------------------------------------
    # Model Edits (Materials & BCs)
    # ------------------------------------------------------------------
    def _on_material_changed(self, part_name: str, new_mat: str):
        old_mat = self.state.part_materials.get(part_name, "")
        if old_mat != new_mat:
            self.undo_stack.push(SetMaterialCommand(self, part_name, old_mat, new_mat))

    def _on_custom_material_saved(self, spec: CustomMaterialSpec):
        self.state.custom_materials[spec.name] = spec
        self.materials_panel.sync_from_state(self.state)
        self.log(f"Saved custom material '{spec.name}' (Tm = {spec.melting_point_K:.0f} K).")

    def _on_custom_material_deleted(self, mat_name: str):
        if mat_name in self.state.custom_materials:
            del self.state.custom_materials[mat_name]
            for p, m in list(self.state.part_materials.items()):
                if m == mat_name:
                    self.state.part_materials[p] = "tungsten"
            self.materials_panel.sync_from_state(self.state)
            self.log(f"Deleted custom material '{mat_name}'.")

    def _on_surface_bc_changed(self, keys: List[Tuple[str, int]], new_kind: str, mirror: bool = True):
        self.undo_stack.push(SetSurfaceBCCommand(self, keys, new_kind, mirror=mirror))
        self.log(f"Assigned '{new_kind}' to {len(keys)} face(s).")

    def _on_physics_edited(self):
        self.physics_panel.write_to_state(self.state)
        self.viewport.mark_flux_dirty()
        mode = self.viewport.mode_combo.currentText()
        if mode == "Heat Flux" or (self.viewport.arrows_checkbox.isChecked() and mode in ("Geometry (Parts)", "Geometry (Materials)", "Geometry (BC Overlay)")):
            self.viewport._rerender()

    def _preview_heat_flux_load(self):
        self._collect_all_panels()
        ph = self.state.physics
        try:
            if ph.load_mode == "uniform":
                heated_area = sum(s.area_mm2 for s in self.state.surfaces if s.kind == "heated")
                self.load_preview.plot_uniform(ph.q_perp_MW_m2, self.state.study.duration_s, heated_area)
            elif ph.load_mode == "directional":
                heated_area = sum(s.area_mm2 for s in self.state.surfaces if s.kind == "heated")
                q_floor = ph.q_parallel_MW_m2 * float(np.sin(np.radians(ph.alpha_B_deg)))
                self.load_preview.plot_uniform(q_floor, self.state.study.duration_s, heated_area)
                d = ph.incoming_unit_vector()
                self.log(
                    f"Directional load: q_par={ph.q_parallel_MW_m2:g} MW/m², α_B={ph.alpha_B_deg:g}°, "
                    f"az={ph.azimuth_deg:g}° -> d=[{d[0]:+.3f}, {d[1]:+.3f}, {d[2]:+.3f}], floor q_perp={q_floor:.2f} MW/m²"
                )
            elif ph.load_mode == "csv":
                csv_path = Path(ph.csv_path)
                if not csv_path.exists():
                    raise FileNotFoundError(f"CSV file not found: {csv_path}")
                arr = np.loadtxt(csv_path, delimiter=",", comments="#")
                self.load_preview.plot_csv(arr[:, 0], np.maximum(arr[:, 1], 0.0) / 1e6, csv_path.name)
            elif ph.load_mode == "diiid_shot":
                from ..tools import normalize_downward_bfield, reconstruct_eich_profile
                snap_path = Path(ph.shot_snapshot_path)
                hist_path = Path(ph.shot_history_path)
                if not snap_path.exists() or not hist_path.exists():
                    raise FileNotFoundError("Fetch or browse both Snapshot JSON and History NPZ files first.")
                snapshot = json.loads(snap_path.read_text(encoding="utf-8"))
                q_par_fn, info = reconstruct_eich_profile(snapshot, mode=ph.profile_mode, spreading_mm=ph.spreading_mm)
                with np.load(hist_path) as raw:
                    t_s = raw["probe_time"].copy()
                    q_mw = raw["parallel"].copy() / 1e6
                    b_mid = np.median(raw["field"], axis=0)
                    _, d_mid = normalize_downward_bfield(b_mid)
                flow_sign = int(self.state.geometry.params.get("flow_sign", -1))
                aligned = (d_mid[1] * flow_sign) > 0
                note = (
                    f"Field check OK: d_y={d_mid[1]:+.3f} matches flow_sign={flow_sign:+d}"
                    if aligned
                    else f"WARNING: d_y={d_mid[1]:+.3f} opposes flow_sign={flow_sign:+d} (check flow_sign / cache!)"
                )
                self.load_preview.plot_diiid_shot(snapshot, q_par_fn, info, t_s, q_mw, alignment_note=note)
                self.log(note)
            self.center_tabs.setTabVisible(self.center_tabs.indexOf(self.load_preview), True)
            self.center_tabs.setCurrentWidget(self.load_preview)
        except Exception as exc:
            QMessageBox.warning(self, "Load Preview Error", str(exc))

    def _on_3d_surface_picked(self, part_name: str, surf_id: int, additive: bool):
        self.physics_panel.select_surface_from_3d(part_name, surf_id, additive)
        self.materials_panel.select_part_from_3d(part_name)
        self.log(f"Picked: {part_name} / face #{surf_id}")

    # ------------------------------------------------------------------
    # Persistent Subprocess Worker Execution (Gmsh & Solver)
    # ------------------------------------------------------------------
    def _ensure_worker_process(self) -> None:
        if self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning:
            return
        self._stdout_buf = ""
        self._process = QProcess(self)
        self._process.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
        self._process.readyReadStandardOutput.connect(self._on_worker_stdout)
        self._process.readyReadStandardError.connect(self._on_worker_stderr)
        self._process.finished.connect(self._on_worker_finished)
        self._process.start(sys.executable, ["-m", "pfc_thermal.gui.worker", "--serve"])

    def _start_worker(self, cmd: str) -> None:
        if self._worker_busy:
            QMessageBox.warning(self, "Task Running", "Wait for the current task to finish or click Cancel.")
            return
        self._ensure_worker_process()
        self._collect_all_panels()
        work = Path(self.state.work_dir)
        work.mkdir(parents=True, exist_ok=True)
        req_path = work / f"_worker_req_{cmd}.json"
        self.state.save(req_path)

        self._active_cmd = cmd
        self._worker_busy = True
        self.progress_bar.setRange(0, 0 if cmd != "solve" else 100)
        self.study_panel.run_btn.setEnabled(False)
        self.study_panel.cancel_btn.setEnabled(True)
        self.geometry_panel.build_btn.setEnabled(False)
        self.mesh_panel.mesh_btn.setEnabled(False)

        payload = (json.dumps({"cmd": cmd, "req_path": str(req_path)}) + "\n").encode("utf-8")
        self._process.write(payload)

    def _cancel_worker(self) -> None:
        if self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning:
            self._process.kill()
            self._process.waitForFinished(2000)
            self._worker_busy = False
            self.log("Task cancelled by user.")
            self._reset_worker_buttons()
            # Pre-warm a fresh persistent worker in the background.
            self._ensure_worker_process()

    def _reset_worker_buttons(self) -> None:
        self._worker_busy = False
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("%p%")
        self.study_panel.run_btn.setEnabled(True)
        self.study_panel.cancel_btn.setEnabled(False)
        self.geometry_panel.build_btn.setEnabled(True)
        self.mesh_panel.mesh_btn.setEnabled(True)

    def _on_worker_stdout(self) -> None:
        if self._process is None:
            return
        chunk = bytes(self._process.readAllStandardOutput()).decode("utf-8", errors="replace")
        self._stdout_buf += chunk
        while "\n" in self._stdout_buf:
            line, self._stdout_buf = self._stdout_buf.split("\n", 1)
            line = line.strip()
            if not line:
                continue
            try:
                evt = json.loads(line)
            except json.JSONDecodeError:
                self.log(line)
                continue
            self._handle_worker_event(evt)

    def _on_worker_stderr(self) -> None:
        if self._process is None:
            return
        err = bytes(self._process.readAllStandardError()).decode("utf-8", errors="replace").strip()
        if err:
            self.log(f"[stderr] {err}")

    def _handle_worker_event(self, evt: dict) -> None:
        etype = evt.get("type")
        if etype == "ready":
            return
        if etype == "log":
            self.log(evt.get("text", ""))
        elif etype == "progress":
            step = int(evt.get("step", 0))
            total = max(1, int(evt.get("total", 1)))
            t_s = float(evt.get("time_s", 0.0))
            pmax = evt.get("part_max") or {}
            peak = max(pmax.values()) if pmax else 0.0
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(step)
            self.progress_bar.setFormat(f"Step {step}/{total}  |  t = {t_s:.3f} s  |  peak T = {peak:.1f} K")
        elif etype == "result":
            self._on_worker_result(self._active_cmd, evt.get("payload", {}))
        elif etype == "done":
            self._reset_worker_buttons()
        elif etype == "error":
            self.log(f"ERROR: {evt.get('message', '')}")
            if evt.get("traceback"):
                self.log(evt["traceback"])
            QMessageBox.critical(self, "Worker Error", evt.get("message", "Unknown error"))

    def _on_worker_finished(self, _exit_code: int, _exit_status) -> None:
        self._on_worker_stdout()
        if self._worker_busy:
            self._reset_worker_buttons()

    def _on_worker_result(self, cmd: Optional[str], payload: dict) -> None:
        if cmd == "build_geometry":
            self.state.part_names = list(payload["part_names"])
            self.state.part_materials = dict(payload["part_materials"])
            self.state.surfaces = [SurfaceInfo(**s) for s in payload["surfaces"]]
            self.state.step_path = payload["step_path"]
            self.state.pick_mesh_path = payload["pick_mesh_path"]
            self.state.mesh_vtu_path = ""
            self.state.mesh_stats = {}
            self._sync_all_panels()
            self.viewport.load_geometry(self.state)
            self.dimensions_plot.plot_state(self.state)
            self.center_tabs.setCurrentWidget(self.viewport)
        elif cmd == "mesh":
            self.state.mesh_vtu_path = payload["mesh_vtu_path"]
            self.state.mesh_stats = payload["mesh_stats"]
            self._bc_dirty = False
            self.mesh_panel.sync_from_state(self.state)
            self.viewport.load_mesh(self.state)
            self.center_tabs.setCurrentIndex(0)
        elif cmd == "fetch_shot":
            self.state.physics.shot_snapshot_path = payload["shot_snapshot_path"]
            self.state.physics.shot_history_path = payload["shot_history_path"]
            self.physics_panel.sync_from_state(self.state)
        elif cmd == "solve":
            rec = StudyRecord(
                name=payload["name"],
                config=payload["config"],
                result_npz=payload["result_npz"],
                summary=payload["summary"],
            )
            # Replace existing study with same name, or append.
            existing = [i for i, s in enumerate(self.state.studies) if s.name == rec.name]
            if existing:
                self.state.studies[existing[0]] = rec
            else:
                self.state.studies.append(rec)
            self.results_panel.sync_from_state(self.state)
            self.tree.setCurrentItem(self._tree_nodes["Results"])
            self._display_study(rec)

    def _run_build_geometry(self):
        self._start_worker("build_geometry")

    def _run_mesh(self):
        if not self.state.step_path:
            QMessageBox.information(self, "No Geometry", "Build or import a geometry first.")
            return
        self._start_worker("mesh")

    def _run_fetch_shot(self):
        self._start_worker("fetch_shot")

    def _run_solve(self):
        if not self.state.mesh_vtu_path:
            QMessageBox.information(self, "No Mesh", "Generate the 3D mesh before running a study.")
            return
        if self._bc_dirty:
            reply = QMessageBox.question(
                self,
                "Mesh Out of Date",
                "Surface boundary conditions changed since the last 3D mesh was generated.\n"
                "Re-mesh is recommended so the solver uses the updated boundary labels.\n\n"
                "Continue solving with the previous mesh anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        self._start_worker("solve")

    # ------------------------------------------------------------------
    # Results Display & Comparison
    # ------------------------------------------------------------------
    def _on_study_selected(self, row: int):
        if 0 <= row < len(self.state.studies):
            self._display_study(self.state.studies[row])

    def _display_study(self, rec: StudyRecord):
        self.results_panel.show_summary(rec.summary)
        t_s = rec.summary.get("time_s", [])
        histories = rec.summary.get("part_max_histories", {})
        self.history_plot.plot_study(t_s, histories, title=f"{rec.name} — Part Maximum Temperatures")
        if rec.result_npz and Path(rec.result_npz).exists():
            snap_times, _, _ = self.viewport.load_result(rec.result_npz, self.state)
            self.results_panel.set_snapshot_times(snap_times)

    def _on_compare_studies(self, indices: List[int], part_name: str):
        selected = [self.state.studies[i] for i in indices if 0 <= i < len(self.state.studies)]
        if not selected:
            return
        self.history_plot.plot_comparison(
            [{"name": s.name, "summary": s.summary} for s in selected],
            part_name=part_name or None,
        )
        self.center_tabs.setCurrentWidget(self.history_plot)

    def _on_delete_study(self, row: int):
        if 0 <= row < len(self.state.studies):
            self.undo_stack.push(DeleteStudyCommand(self, row))
            self.log(f"Deleted study at index {row} (Ctrl+Z to undo).")

    def _on_load_study_settings(self, row: int):
        if 0 <= row < len(self.state.studies):
            rec = self.state.studies[row]
            self.state.study = StudyConfig(**rec.config)
            self.study_panel.sync_from_state(self.state)
            self.tree.setCurrentItem(self._tree_nodes["Study"])
            self.log(f"Loaded settings from '{rec.name}' into Study panel.")

    def _export_3d_png(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export 3D Screenshot", "pfc_3d_view.png", "PNG Image (*.png)")
        if path:
            self.viewport.export_screenshot(path)
            self.log(f"Exported screenshot: {path}")

    def _export_comparison_csv(self, indices: List[int]):
        selected = [self.state.studies[i] for i in indices if 0 <= i < len(self.state.studies)]
        if not selected:
            QMessageBox.information(self, "No Studies", "Run at least one study before exporting CSV.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Study Comparison CSV", "study_comparison.csv", "CSV (*.csv)")
        if not path:
            return
        part_cols = sorted({p for rec in selected for p in rec.summary.get("part_peaks_K", {})})
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["study", "peak_temperature_K", "solve_seconds", "max_energy_residual_J"] + [f"{p}_peak_K" for p in part_cols])
            for rec in selected:
                s = rec.summary
                peaks = s.get("part_peaks_K", {})
                writer.writerow(
                    [rec.name, s.get("peak_temperature_K", ""), s.get("solve_seconds", ""), s.get("max_energy_residual_J", "")]
                    + [peaks.get(p, "") for p in part_cols]
                )
        self.log(f"Exported study comparison CSV: {path}")


def main(project_path: Optional[str] = None) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow(project_path=project_path)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
