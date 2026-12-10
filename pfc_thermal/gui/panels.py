"""Settings panels for Geometry, Materials, Physics/BCs, Mesh, Study, and Results."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import QItemSelectionModel, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..cad.model import BOUNDARIES
from .plots import MaterialCurvesWidget
from .state import CustomMaterialSpec, PRESET_DEFAULTS, ProjectState

BOUNDARY_CHOICES = sorted(BOUNDARIES - {"unassigned"}) + ["unassigned"]


def _dspin(val: float, lo: float, hi: float, step: float = 0.1, dec: int = 3) -> QDoubleSpinBox:
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(dec)
    w.setSingleStep(step)
    w.setValue(float(val))
    return w


# ---------------------------------------------------------------------------
# 1. Geometry Panel
# ---------------------------------------------------------------------------
class GeometryPanel(QWidget):
    build_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)

        src_group = QGroupBox("Geometry Source")
        src_form = QFormLayout(src_group)
        self.source_combo = QComboBox()
        self.source_combo.addItems(["Parametric Preset", "Import STEP File"])
        self.source_combo.currentIndexChanged.connect(self._toggle_source)
        src_form.addRow("Source:", self.source_combo)

        self.preset_combo = QComboBox()
        self.preset_combo.addItems(["single_button", "dimes_7_buttons", "tilted_head"])
        self.preset_combo.currentTextChanged.connect(self._load_preset_defaults)
        src_form.addRow("Preset:", self.preset_combo)

        step_row = QHBoxLayout()
        self.step_edit = QLineEdit()
        self.step_browse = QPushButton("Browse...")
        self.step_browse.clicked.connect(self._browse_step)
        step_row.addWidget(self.step_edit)
        step_row.addWidget(self.step_browse)
        src_form.addRow("STEP file:", step_row)
        layout.addWidget(src_group)

        self.params_group = QGroupBox("Preset Parameters")
        p_form = QFormLayout(self.params_group)
        self.tilt_spin = _dspin(15.0, -45.0, 45.0, 1.0, 2)
        self.protrusion_spin = _dspin(1.19, 0.0, 10.0, 0.1, 2)
        self.pitch_spin = _dspin(10.92, 5.0, 30.0, 0.5, 2)
        self.flow_combo = QComboBox()
        self.flow_combo.addItems(["-1 (Bt < 0, flow along -y)", "+1 (Bt > 0, flow along +y)"])
        self.contact_combo = QComboBox()
        self.contact_combo.addItems(["lip", "all"])
        p_form.addRow("Tilt / Head angle [deg]:", self.tilt_spin)
        p_form.addRow("Protrusion [mm]:", self.protrusion_spin)
        p_form.addRow("Hex pitch [mm]:", self.pitch_spin)
        p_form.addRow("Toroidal flow sign:", self.flow_combo)
        p_form.addRow("Contact mode:", self.contact_combo)
        layout.addWidget(self.params_group)

        self.build_btn = QPushButton("Build / Load Geometry")
        self.build_btn.setStyleSheet("font-weight: bold; padding: 6px;")
        self.build_btn.clicked.connect(self.build_requested.emit)
        layout.addWidget(self.build_btn)

        self.info_label = QLabel("No geometry loaded yet.")
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)
        layout.addStretch()
        self._toggle_source()

    def _toggle_source(self):
        is_preset = self.source_combo.currentIndex() == 0
        self.preset_combo.setEnabled(is_preset)
        self.params_group.setEnabled(is_preset)
        self.step_edit.setEnabled(not is_preset)
        self.step_browse.setEnabled(not is_preset)

    def _load_preset_defaults(self, preset: str):
        d = PRESET_DEFAULTS.get(preset, {})
        if preset == "tilted_head":
            self.tilt_spin.setValue(float(d.get("head_tilt_deg", -5.0)))
        else:
            self.tilt_spin.setValue(float(d.get("tilt_deg", 15.0)))
        self.protrusion_spin.setValue(float(d.get("protrusion_mm", 1.19)))
        self.pitch_spin.setValue(float(d.get("pitch_mm", 10.92)))
        self.flow_combo.setCurrentIndex(0 if int(d.get("flow_sign", -1)) < 0 else 1)
        self.contact_combo.setCurrentText(str(d.get("contact_mode", "lip")))

    def _browse_step(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select STEP Assembly", "", "STEP Files (*.step *.stp)")
        if path:
            self.step_edit.setText(path)

    def sync_from_state(self, state: ProjectState):
        self.source_combo.setCurrentIndex(0 if state.geometry.source == "preset" else 1)
        self.preset_combo.setCurrentText(state.geometry.preset_name)
        self.step_edit.setText(state.geometry.step_path)
        p = state.geometry.params
        if state.geometry.preset_name == "tilted_head":
            self.tilt_spin.setValue(float(p.get("head_tilt_deg", -5.0)))
        else:
            self.tilt_spin.setValue(float(p.get("tilt_deg", 15.0)))
        self.protrusion_spin.setValue(float(p.get("protrusion_mm", 1.19)))
        self.pitch_spin.setValue(float(p.get("pitch_mm", 10.92)))
        self.flow_combo.setCurrentIndex(0 if int(p.get("flow_sign", -1)) < 0 else 1)
        self.contact_combo.setCurrentText(str(p.get("contact_mode", "lip")))
        if state.part_names:
            self.info_label.setText(
                f"Loaded: {len(state.part_names)} parts ({', '.join(state.part_names)}), {len(state.surfaces)} B-rep faces."
            )

    def write_to_state(self, state: ProjectState):
        state.geometry.source = "preset" if self.source_combo.currentIndex() == 0 else "step"
        state.geometry.preset_name = self.preset_combo.currentText()
        state.geometry.step_path = self.step_edit.text().strip()
        params = dict(PRESET_DEFAULTS.get(state.geometry.preset_name, {}))
        if state.geometry.preset_name == "tilted_head":
            params["head_tilt_deg"] = self.tilt_spin.value()
        else:
            params["tilt_deg"] = self.tilt_spin.value()
            params["protrusion_mm"] = self.protrusion_spin.value()
            params["pitch_mm"] = self.pitch_spin.value()
            params["flow_sign"] = -1 if self.flow_combo.currentIndex() == 0 else 1
            params["contact_mode"] = self.contact_combo.currentText()
        state.geometry.params = params


# ---------------------------------------------------------------------------
# 2. Tier 2 Custom Material Editor Dialog + Materials Panel
# ---------------------------------------------------------------------------
class CustomMaterialDialog(QDialog):
    """Tabbed property-table editor with live k/cp/rho/eps curve preview."""

    def __init__(self, spec: Optional[CustomMaterialSpec] = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Custom Material Editor")
        self.resize(860, 500)
        spec = spec or CustomMaterialSpec(name="custom_alloy")

        root = QVBoxLayout(self)
        form = QFormLayout()
        self.name_edit = QLineEdit(spec.name)
        self.tm_spin = _dspin(spec.melting_point_K, 300.0, 6000.0, 50.0, 1)
        self.tm_spin.valueChanged.connect(self._update_preview)
        self.name_edit.textChanged.connect(self._update_preview)
        form.addRow("Material name:", self.name_edit)
        form.addRow("Melting point [K]:", self.tm_spin)
        root.addLayout(form)

        body = QHBoxLayout()
        left = QVBoxLayout()
        self.tabs = QTabWidget()
        self._tables: Dict[str, QTableWidget] = {}
        for key, label, unit, rows in (
            ("k_table", "k(T)", "W / (m K)", spec.k_table),
            ("cp_table", "cp(T)", "J / (kg K)", spec.cp_table),
            ("rho_table", "rho(T)", "kg / m³", spec.rho_table),
            ("eps_table", "eps(T)", "emissivity", spec.eps_table),
        ):
            tbl = QTableWidget(len(rows), 2)
            tbl.setHorizontalHeaderLabels(["T [K]", unit])
            tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
            for r, (t_val, v_val) in enumerate(rows):
                tbl.setItem(r, 0, QTableWidgetItem(f"{t_val:g}"))
                tbl.setItem(r, 1, QTableWidgetItem(f"{v_val:g}"))
            tbl.itemChanged.connect(self._update_preview)
            self._tables[key] = tbl
            self.tabs.addTab(tbl, label)
        left.addWidget(self.tabs)

        row_btns = QHBoxLayout()
        add_btn = QPushButton("+ Add Row")
        add_btn.clicked.connect(self._add_row)
        del_btn = QPushButton("- Remove Row")
        del_btn.clicked.connect(self._remove_row)
        row_btns.addWidget(add_btn)
        row_btns.addWidget(del_btn)
        left.addLayout(row_btns)
        body.addLayout(left, 1)

        self.preview = MaterialCurvesWidget()
        body.addWidget(self.preview, 1)
        root.addLayout(body, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self._update_preview()

    def _current_table(self) -> QTableWidget:
        return self.tabs.currentWidget()

    def _add_row(self):
        tbl = self._current_table()
        r = tbl.rowCount()
        tbl.blockSignals(True)
        tbl.insertRow(r)
        prev_t = float(tbl.item(r - 1, 0).text()) + 300.0 if r > 0 and tbl.item(r - 1, 0) else 300.0
        prev_v = float(tbl.item(r - 1, 1).text()) if r > 0 and tbl.item(r - 1, 1) else 100.0
        tbl.setItem(r, 0, QTableWidgetItem(f"{prev_t:g}"))
        tbl.setItem(r, 1, QTableWidgetItem(f"{prev_v:g}"))
        tbl.blockSignals(False)
        self._update_preview()

    def _remove_row(self):
        tbl = self._current_table()
        if tbl.rowCount() <= 1:
            return
        r = tbl.currentRow()
        if r < 0:
            r = tbl.rowCount() - 1
        tbl.removeRow(r)
        self._update_preview()

    @staticmethod
    def _read_table(tbl: QTableWidget) -> List[List[float]]:
        rows = []
        for r in range(tbl.rowCount()):
            t_item, v_item = tbl.item(r, 0), tbl.item(r, 1)
            if t_item is None or v_item is None:
                continue
            rows.append([float(t_item.text()), float(v_item.text())])
        if not rows:
            raise ValueError("Property table cannot be empty")
        return rows

    def _update_preview(self, *_):
        try:
            spec = self.build_spec()
            self.preview.plot_material(spec.to_material())
        except Exception:
            pass

    def build_spec(self) -> CustomMaterialSpec:
        name = self.name_edit.text().strip().lower().replace(" ", "_")
        if not name:
            raise ValueError("Material name cannot be empty")
        return CustomMaterialSpec(
            name=name,
            melting_point_K=self.tm_spin.value(),
            k_table=self._read_table(self._tables["k_table"]),
            cp_table=self._read_table(self._tables["cp_table"]),
            rho_table=self._read_table(self._tables["rho_table"]),
            eps_table=self._read_table(self._tables["eps_table"]),
        )


class MaterialsPanel(QWidget):
    material_changed = Signal(str, str)       # (part_name, material_name)
    custom_material_saved = Signal(object)    # CustomMaterialSpec
    custom_material_deleted = Signal(str)     # material_name

    def __init__(self, parent=None):
        super().__init__(parent)
        self._state: Optional[ProjectState] = None
        layout = QVBoxLayout(self)

        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Part", "Material"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.currentCellChanged.connect(self._preview_current)
        layout.addWidget(self.table)

        btn_row1 = QHBoxLayout()
        self.new_mat_btn = QPushButton("New Custom...")
        self.new_mat_btn.clicked.connect(self._create_custom)
        self.dup_mat_btn = QPushButton("Duplicate Selected...")
        self.dup_mat_btn.clicked.connect(self._duplicate_selected)
        btn_row1.addWidget(self.new_mat_btn)
        btn_row1.addWidget(self.dup_mat_btn)
        layout.addLayout(btn_row1)

        btn_row2 = QHBoxLayout()
        self.edit_mat_btn = QPushButton("Edit Custom...")
        self.edit_mat_btn.clicked.connect(self._edit_selected_custom)
        self.del_mat_btn = QPushButton("Delete Custom")
        self.del_mat_btn.clicked.connect(self._delete_selected_custom)
        btn_row2.addWidget(self.edit_mat_btn)
        btn_row2.addWidget(self.del_mat_btn)
        layout.addLayout(btn_row2)

        self.curves = MaterialCurvesWidget()
        layout.addWidget(self.curves)

    def sync_from_state(self, state: ProjectState):
        self._state = state
        avail = state.available_material_names()
        self.table.blockSignals(True)
        self.table.setRowCount(len(state.part_names))
        for row, part_name in enumerate(state.part_names):
            item = QTableWidgetItem(part_name)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row, 0, item)
            combo = QComboBox()
            combo.addItems(avail)
            current = state.part_materials.get(part_name, "tungsten")
            if current in avail:
                combo.setCurrentText(current)
            combo.currentTextChanged.connect(lambda mat, p=part_name: self._on_combo_change(p, mat))
            self.table.setCellWidget(row, 1, combo)
        self.table.blockSignals(False)
        if state.part_names:
            self._preview_material(state.part_materials.get(state.part_names[0], "tungsten"))

    def _on_combo_change(self, part_name: str, mat_name: str):
        self.material_changed.emit(part_name, mat_name)
        self._preview_material(mat_name)

    def _preview_current(self, row: int, *_):
        if self._state is None or row < 0:
            return
        combo = self.table.cellWidget(row, 1)
        if combo is not None:
            self._preview_material(combo.currentText())

    def select_part_from_3d(self, part_name: str):
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None and item.text() == part_name:
                self.table.selectRow(row)
                self._preview_current(row)
                break

    def _preview_material(self, mat_name: str):
        if self._state is None or not mat_name:
            return
        try:
            self.curves.plot_material(self._state.resolve_material(mat_name))
        except Exception:
            pass

    def _create_custom(self):
        dlg = CustomMaterialDialog(parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            try:
                spec = dlg.build_spec()
            except Exception as exc:
                QMessageBox.warning(self, "Invalid Material", str(exc))
                return
            self.custom_material_saved.emit(spec)

    def _duplicate_selected(self):
        if self._state is None:
            return
        row = max(0, self.table.currentRow())
        combo = self.table.cellWidget(row, 1)
        base_name = combo.currentText() if combo else "tungsten"
        spec = CustomMaterialSpec.from_material(self._state.resolve_material(base_name))
        dlg = CustomMaterialDialog(spec=spec, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            try:
                new_spec = dlg.build_spec()
            except Exception as exc:
                QMessageBox.warning(self, "Invalid Material", str(exc))
                return
            self.custom_material_saved.emit(new_spec)

    def _edit_selected_custom(self):
        if self._state is None:
            return
        row = max(0, self.table.currentRow())
        combo = self.table.cellWidget(row, 1)
        mat_name = combo.currentText() if combo else ""
        if mat_name not in self._state.custom_materials:
            QMessageBox.information(self, "Built-in Material", "Select a custom material to edit, or click 'Duplicate Selected...'.")
            return
        dlg = CustomMaterialDialog(spec=self._state.custom_materials[mat_name], parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            try:
                updated = dlg.build_spec()
            except Exception as exc:
                QMessageBox.warning(self, "Invalid Material", str(exc))
                return
            self.custom_material_saved.emit(updated)

    def _delete_selected_custom(self):
        if self._state is None:
            return
        row = max(0, self.table.currentRow())
        combo = self.table.cellWidget(row, 1)
        mat_name = combo.currentText() if combo else ""
        if mat_name not in self._state.custom_materials:
            QMessageBox.information(self, "Built-in Material", "Only custom materials can be deleted.")
            return
        self.custom_material_deleted.emit(mat_name)


# ---------------------------------------------------------------------------
# 3. Physics, Boundary Conditions & Heat Flux Panel
# ---------------------------------------------------------------------------
class PhysicsPanel(QWidget):
    surface_bc_changed = Signal(list, str, bool)  # ([(part, surf_id), ...], new_kind, mirror)
    surfaces_selected = Signal(list)              # [(part, surf_id), ...]
    fetch_shot_requested = Signal()
    preview_load_requested = Signal()
    physics_edited = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._state: Optional[ProjectState] = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)

        # Heat flux load (placed first so load mode, q_parallel, and grazing angle are always visible)
        load_group = QGroupBox("Heat Flux Load & Incidence Angle")
        load_form = QFormLayout(load_group)
        self.load_combo = QComboBox()
        self.load_combo.addItems(["directional", "uniform", "csv", "diiid_shot"])
        self.load_combo.currentTextChanged.connect(self._toggle_load)
        self.q_perp_spin = _dspin(5.0, 0.0, 200.0, 0.5, 3)
        self.q_par_spin = _dspin(20.0, 0.0, 500.0, 1.0, 3)
        self.alpha_spin = _dspin(2.0, 0.1, 90.0, 0.5, 2)
        self.alpha_spin.setToolTip("Grazing incidence angle α_B to the horizontal floor [deg] (90° = normal incidence)")
        self.azim_spin = _dspin(-90.0, -180.0, 180.0, 15.0, 1)
        self.azim_spin.setToolTip("In-plane flow direction: -90° = -y, +90° = +y, 0° = +x, 180° = -x")
        for w in (self.q_perp_spin, self.q_par_spin, self.alpha_spin, self.azim_spin):
            w.valueChanged.connect(lambda *_: self.physics_edited.emit())
        self.load_combo.currentTextChanged.connect(lambda *_: self.physics_edited.emit())

        csv_row = QHBoxLayout()
        self.csv_edit = QLineEdit()
        self.csv_btn = QPushButton("Browse...")
        self.csv_btn.clicked.connect(self._browse_csv)
        csv_row.addWidget(self.csv_edit)
        csv_row.addWidget(self.csv_btn)

        self.shot_spin = QSpinBox()
        self.shot_spin.setRange(100000, 999999)
        self.shot_spin.setValue(187181)
        self.snap_t_spin = _dspin(3400.0, 0.0, 20000.0, 100.0, 1)
        self.profile_combo = QComboBox()
        self.profile_combo.addItems(["eich", "uniform"])
        self.fetch_shot_btn = QPushButton("Fetch / Cache DIII-D Shot (MDSplus)")
        self.fetch_shot_btn.clicked.connect(self.fetch_shot_requested.emit)

        snap_row = QHBoxLayout()
        self.snap_edit = QLineEdit()
        self.snap_edit.setPlaceholderText("Cached snapshot JSON...")
        self.snap_browse = QPushButton("...")
        self.snap_browse.setMaximumWidth(32)
        self.snap_browse.clicked.connect(self._browse_snapshot)
        snap_row.addWidget(self.snap_edit)
        snap_row.addWidget(self.snap_browse)

        hist_row = QHBoxLayout()
        self.hist_edit = QLineEdit()
        self.hist_edit.setPlaceholderText("Cached history NPZ...")
        self.hist_browse = QPushButton("...")
        self.hist_browse.setMaximumWidth(32)
        self.hist_browse.clicked.connect(self._browse_history)
        hist_row.addWidget(self.hist_edit)
        hist_row.addWidget(self.hist_browse)

        self.preview_load_btn = QPushButton("Preview Heat-Flux Load")
        self.preview_load_btn.clicked.connect(self.preview_load_requested.emit)
        self.shot_status = QLabel("")
        self.shot_status.setWordWrap(True)

        load_form.addRow("Load mode:", self.load_combo)
        load_form.addRow("Uniform q_perp [MW/m²]:", self.q_perp_spin)
        load_form.addRow("Parallel q_parallel [MW/m²]:", self.q_par_spin)
        load_form.addRow("Grazing angle α_B [deg]:", self.alpha_spin)
        load_form.addRow("Azimuth direction [deg]:", self.azim_spin)
        load_form.addRow("CSV waveform:", csv_row)
        load_form.addRow("DIII-D Shot #:", self.shot_spin)
        load_form.addRow("Snapshot time [ms]:", self.snap_t_spin)
        load_form.addRow("Radial profile:", self.profile_combo)
        load_form.addRow(self.fetch_shot_btn)
        load_form.addRow("Snapshot JSON:", snap_row)
        load_form.addRow("History NPZ:", hist_row)
        load_form.addRow(self.preview_load_btn)
        load_form.addRow(self.shot_status)
        layout.addWidget(load_group)

        # Boundary conditions table + batch assign bar
        bc_group = QGroupBox("Surface Boundary Conditions (click in 3D or table)")
        bc_layout = QVBoxLayout(bc_group)
        assign_row = QHBoxLayout()
        assign_row.addWidget(QLabel("Assign selected:"))
        self.bc_assign_combo = QComboBox()
        self.bc_assign_combo.addItems(BOUNDARY_CHOICES)
        self.bc_assign_btn = QPushButton("Apply")
        self.bc_assign_btn.clicked.connect(self._apply_selected_bc)
        assign_row.addWidget(self.bc_assign_combo)
        assign_row.addWidget(self.bc_assign_btn)
        bc_layout.addLayout(assign_row)

        self.mirror_check = QCheckBox("Mirror shared interface laws automatically")
        self.mirror_check.setChecked(True)
        bc_layout.addWidget(self.mirror_check)

        self.bc_status_label = QLabel("")
        self.bc_status_label.setWordWrap(True)
        bc_layout.addWidget(self.bc_status_label)

        self.surf_table = QTableWidget(0, 5)
        self.surf_table.setHorizontalHeaderLabels(["Part", "ID", "Kind", "Area [mm²]", "Partner"])
        self.surf_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.surf_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.surf_table.setMinimumHeight(140)
        self.surf_table.setMaximumHeight(220)
        self.surf_table.itemSelectionChanged.connect(self._on_table_selection)
        bc_layout.addWidget(self.surf_table)
        layout.addWidget(bc_group)

        # Thermal parameters
        env_group = QGroupBox("Thermal Environment & Cooling")
        env_form = QFormLayout(env_group)
        self.h_contact_spin = _dspin(750.0, 0.0, 1e6, 50.0, 1)
        self.t_vessel_spin = _dspin(300.0, 10.0, 3000.0, 10.0, 1)
        self.t_fixed_spin = _dspin(300.0, 10.0, 3000.0, 10.0, 1)
        self.conv_check = QCheckBox("Enable active convective cooling")
        self.h_coolant_spin = _dspin(5000.0, 0.0, 1e6, 500.0, 1)
        self.t_coolant_spin = _dspin(300.0, 10.0, 1000.0, 10.0, 1)
        env_form.addRow("h_contact [W/(m² K)]:", self.h_contact_spin)
        env_form.addRow("T_vessel [K]:", self.t_vessel_spin)
        env_form.addRow("T_fixed [K]:", self.t_fixed_spin)
        env_form.addRow(self.conv_check)
        env_form.addRow("h_coolant [W/(m² K)]:", self.h_coolant_spin)
        env_form.addRow("T_coolant [K]:", self.t_coolant_spin)
        layout.addWidget(env_group)

        layout.addStretch()
        scroll.setWidget(content)
        outer.addWidget(scroll)
        self._toggle_load("directional")

    def _toggle_load(self, mode: str):
        self.q_perp_spin.setEnabled(mode == "uniform")
        is_dir = mode == "directional"
        for w in (self.q_par_spin, self.alpha_spin, self.azim_spin):
            w.setEnabled(is_dir)
        self.csv_edit.setEnabled(mode == "csv")
        self.csv_btn.setEnabled(mode == "csv")
        is_shot = mode == "diiid_shot"
        for w in (
            self.shot_spin, self.snap_t_spin, self.profile_combo, self.fetch_shot_btn,
            self.snap_edit, self.snap_browse, self.hist_edit, self.hist_browse,
        ):
            w.setEnabled(is_shot)

    def _browse_csv(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select CSV Waveform", "", "CSV Files (*.csv *.txt)")
        if path:
            self.csv_edit.setText(path)

    def _browse_snapshot(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Shot Snapshot JSON", "", "JSON Files (*.json)")
        if path:
            self.snap_edit.setText(path)

    def _browse_history(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Shot History NPZ", "", "NPZ Files (*.npz)")
        if path:
            self.hist_edit.setText(path)

    def sync_surfaces_from_state(self, state: ProjectState):
        """Refresh only the surface BC table and status badge without clobbering other inputs."""
        self._state = state
        self.surf_table.blockSignals(True)
        self.surf_table.setRowCount(len(state.surfaces))
        for row, s in enumerate(state.surfaces):
            vals = [s.part_name, str(s.surface_id), s.kind, f"{s.area_mm2:.2f}", ", ".join(s.neighbors)]
            for col, text in enumerate(vals):
                item = QTableWidgetItem(text)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.surf_table.setItem(row, col, item)
        self.surf_table.blockSignals(False)

        unassigned = sum(1 for s in state.surfaces if s.kind == "unassigned")
        heated = sum(1 for s in state.surfaces if s.kind == "heated")
        if unassigned:
            self.bc_status_label.setText(f"Warning: {unassigned} surface(s) are still unassigned.")
            self.bc_status_label.setStyleSheet("color: #d97706; font-weight: bold;")
        elif state.surfaces:
            self.bc_status_label.setText(f"Ready: {len(state.surfaces)} faces assigned ({heated} heated).")
            self.bc_status_label.setStyleSheet("color: #16a34a;")
        else:
            self.bc_status_label.setText("")

    def sync_from_state(self, state: ProjectState):
        self.sync_surfaces_from_state(state)

        ph = state.physics
        self.h_contact_spin.setValue(ph.h_contact)
        self.t_vessel_spin.setValue(ph.T_vessel)
        self.t_fixed_spin.setValue(ph.T_fixed)
        self.conv_check.setChecked(ph.use_convective)
        self.h_coolant_spin.setValue(ph.h_coolant)
        self.t_coolant_spin.setValue(ph.T_coolant)
        self.load_combo.setCurrentText(ph.load_mode)
        self.q_perp_spin.setValue(ph.q_perp_MW_m2)
        self.q_par_spin.setValue(ph.q_parallel_MW_m2)
        self.alpha_spin.setValue(ph.alpha_B_deg)
        self.azim_spin.setValue(ph.azimuth_deg)
        self.csv_edit.setText(ph.csv_path)
        self.shot_spin.setValue(ph.shot)
        self.snap_t_spin.setValue(ph.snapshot_time_ms)
        self.profile_combo.setCurrentText(ph.profile_mode)
        self.snap_edit.setText(ph.shot_snapshot_path)
        self.hist_edit.setText(ph.shot_history_path)
        if ph.shot_history_path and Path(ph.shot_history_path).exists():
            self.shot_status.setText(f"Cached: {Path(ph.shot_history_path).name}")

    def write_to_state(self, state: ProjectState):
        ph = state.physics
        ph.h_contact = self.h_contact_spin.value()
        ph.T_vessel = self.t_vessel_spin.value()
        ph.T_fixed = self.t_fixed_spin.value()
        ph.use_convective = self.conv_check.isChecked()
        ph.h_coolant = self.h_coolant_spin.value()
        ph.T_coolant = self.t_coolant_spin.value()
        ph.load_mode = self.load_combo.currentText()
        ph.q_perp_MW_m2 = self.q_perp_spin.value()
        ph.q_parallel_MW_m2 = self.q_par_spin.value()
        ph.alpha_B_deg = self.alpha_spin.value()
        ph.azimuth_deg = self.azim_spin.value()
        ph.csv_path = self.csv_edit.text().strip()
        ph.shot = self.shot_spin.value()
        ph.snapshot_time_ms = self.snap_t_spin.value()
        ph.profile_mode = self.profile_combo.currentText()
        ph.shot_snapshot_path = self.snap_edit.text().strip()
        ph.shot_history_path = self.hist_edit.text().strip()

    def _selected_surface_keys(self) -> List[Tuple[str, int]]:
        rows = sorted({idx.row() for idx in self.surf_table.selectedIndexes()})
        keys = []
        for r in rows:
            p = self.surf_table.item(r, 0).text()
            sid = int(self.surf_table.item(r, 1).text())
            keys.append((p, sid))
        return keys

    def _on_table_selection(self):
        self.surfaces_selected.emit(self._selected_surface_keys())

    def _apply_selected_bc(self):
        keys = self._selected_surface_keys()
        if not keys:
            QMessageBox.information(self, "No Surface Selected", "Select one or more surfaces in the table or 3D viewport.")
            return
        self.surface_bc_changed.emit(keys, self.bc_assign_combo.currentText(), self.mirror_check.isChecked())

    def select_surface_from_3d(self, part_name: str, surface_id: int, additive: bool):
        self.surf_table.blockSignals(True)
        if not additive:
            self.surf_table.clearSelection()
        sel_model = self.surf_table.selectionModel()
        for row in range(self.surf_table.rowCount()):
            if self.surf_table.item(row, 0).text() == part_name and int(self.surf_table.item(row, 1).text()) == surface_id:
                idx = self.surf_table.model().index(row, 0)
                flag = (
                    (QItemSelectionModel.SelectionFlag.Toggle | QItemSelectionModel.SelectionFlag.Rows)
                    if additive
                    else (QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows)
                )
                sel_model.select(idx, flag)
                self.surf_table.scrollToItem(self.surf_table.item(row, 0))
                self.bc_assign_combo.setCurrentText(self.surf_table.item(row, 2).text())
                break
        self.surf_table.blockSignals(False)


# ---------------------------------------------------------------------------
# 4. Mesh Panel
# ---------------------------------------------------------------------------
class MeshPanel(QWidget):
    mesh_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        group = QGroupBox("Adaptive Gmsh Tetrahedral Mesh")
        form = QFormLayout(group)
        self.sample_spin = _dspin(0.8, 0.1, 10.0, 0.1, 2)
        self.head_spin = _dspin(3.0, 0.2, 20.0, 0.5, 2)
        self.threads_spin = QSpinBox()
        self.threads_spin.setRange(1, 32)
        self.threads_spin.setValue(4)
        form.addRow("Sample mesh size [mm]:", self.sample_spin)
        form.addRow("Head mesh size [mm]:", self.head_spin)
        form.addRow("Gmsh threads:", self.threads_spin)
        layout.addWidget(group)

        self.mesh_btn = QPushButton("Generate 3D Mesh")
        self.mesh_btn.setStyleSheet("font-weight: bold; padding: 6px;")
        self.mesh_btn.clicked.connect(self.mesh_requested.emit)
        layout.addWidget(self.mesh_btn)

        self.stats_box = QTextEdit()
        self.stats_box.setReadOnly(True)
        layout.addWidget(self.stats_box)

    def sync_from_state(self, state: ProjectState):
        self.sample_spin.setValue(state.mesh.sample_size_mm)
        self.head_spin.setValue(state.mesh.head_size_mm)
        self.threads_spin.setValue(state.mesh.threads)
        if state.mesh_stats:
            st = state.mesh_stats
            lines = [
                f"Tetrahedra: {st.get('tetrahedra', 0):,}",
                f"Nodes:      {st.get('nodes', 0):,}",
                f"Elapsed:    {st.get('elapsed_s', 0):.2f} s",
            ]
            q = st.get("quality", {})
            if q:
                lines.append(f"Quality ({q.get('metric', 'minSICN')}): min={q.get('minimum', 0):.3f}, mean={q.get('mean', 0):.3f}")
            for pname, rec in st.get("measures", {}).items():
                lines.append(f"  {pname}: vol err = {rec.get('mesh_volume_error_percent', 0):+.2f}%")
            self.stats_box.setPlainText("\n".join(lines))

    def write_to_state(self, state: ProjectState):
        state.mesh.sample_size_mm = self.sample_spin.value()
        state.mesh.head_size_mm = self.head_spin.value()
        state.mesh.threads = self.threads_spin.value()


# ---------------------------------------------------------------------------
# 5. Study Panel
# ---------------------------------------------------------------------------
class StudyPanel(QWidget):
    run_requested = Signal()
    cancel_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        group = QGroupBox("Transient Thermal Study")
        form = QFormLayout(group)
        self.name_edit = QLineEdit("Study 1")
        self.dur_spin = _dspin(0.5, 0.001, 100.0, 0.1, 3)
        self.dt_spin = _dspin(0.02, 0.0005, 5.0, 0.01, 4)
        self.t_init_spin = _dspin(300.0, 10.0, 3000.0, 20.0, 1)
        self.snap_spin = _dspin(0.05, 0.001, 10.0, 0.05, 3)
        self.precond_combo = QComboBox()
        self.precond_combo.addItems(["auto", "jacobi", "amg"])
        self.melt_check = QCheckBox("Allow temperatures above melting point")

        form.addRow("Study name:", self.name_edit)
        form.addRow("Duration [s]:", self.dur_spin)
        form.addRow("Time step dt [s]:", self.dt_spin)
        form.addRow("Initial T [K]:", self.t_init_spin)
        form.addRow("Snapshot interval [s]:", self.snap_spin)
        form.addRow("Preconditioner:", self.precond_combo)
        form.addRow(self.melt_check)
        layout.addWidget(group)

        btn_row = QHBoxLayout()
        self.run_btn = QPushButton("Compute Study")
        self.run_btn.setStyleSheet("font-weight: bold; padding: 6px; background-color: #2563eb; color: white;")
        self.run_btn.clicked.connect(self.run_requested.emit)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_requested.emit)
        btn_row.addWidget(self.run_btn)
        btn_row.addWidget(self.cancel_btn)
        layout.addLayout(btn_row)
        layout.addStretch()

    def sync_from_state(self, state: ProjectState):
        s = state.study
        self.name_edit.setText(s.name)
        self.dur_spin.setValue(s.duration_s)
        self.dt_spin.setValue(s.dt_s)
        self.t_init_spin.setValue(s.T_initial_K)
        self.snap_spin.setValue(s.snapshot_interval_s)
        self.precond_combo.setCurrentText(s.preconditioner)
        self.melt_check.setChecked(s.allow_above_melting)

    def write_to_state(self, state: ProjectState):
        s = state.study
        s.name = self.name_edit.text().strip() or "Study 1"
        s.duration_s = self.dur_spin.value()
        s.dt_s = self.dt_spin.value()
        s.T_initial_K = self.t_init_spin.value()
        s.snapshot_interval_s = self.snap_spin.value()
        s.preconditioner = self.precond_combo.currentText()
        s.allow_above_melting = self.melt_check.isChecked()


# ---------------------------------------------------------------------------
# 6. Results & Tier 2 Multi-Study Comparison Panel
# ---------------------------------------------------------------------------
class ResultsPanel(QWidget):
    study_selected = Signal(int)
    snapshot_changed = Signal(int)
    clip_changed = Signal(str, float, int)
    compare_requested = Signal(list, str)  # (study_indices, part_name)
    delete_study_requested = Signal(int)
    load_study_settings_requested = Signal(int)
    export_png_requested = Signal()
    export_csv_requested = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._snap_times: List[float] = []
        layout = QVBoxLayout(self)

        # Saved studies list (multi-select for comparison)
        st_group = QGroupBox("Completed Studies (Ctrl+Click to compare)")
        st_layout = QVBoxLayout(st_group)
        self.study_list = QListWidget()
        self.study_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.study_list.currentRowChanged.connect(self._on_study_row)
        st_layout.addWidget(self.study_list)

        mgmt_row = QHBoxLayout()
        self.load_cfg_btn = QPushButton("Load Settings")
        self.load_cfg_btn.clicked.connect(self._emit_load_settings)
        self.del_study_btn = QPushButton("Delete Study")
        self.del_study_btn.clicked.connect(self._emit_delete_study)
        mgmt_row.addWidget(self.load_cfg_btn)
        mgmt_row.addWidget(self.del_study_btn)
        st_layout.addLayout(mgmt_row)

        cmp_row = QHBoxLayout()
        self.compare_part_combo = QComboBox()
        self.compare_part_combo.addItem("Overall Peak")
        self.compare_btn = QPushButton("Compare Plot")
        self.compare_btn.clicked.connect(self._emit_compare)
        cmp_row.addWidget(self.compare_part_combo)
        cmp_row.addWidget(self.compare_btn)
        st_layout.addLayout(cmp_row)
        layout.addWidget(st_group)

        # Comparison summary table
        self.compare_table = QTableWidget(0, 4)
        self.compare_table.setHorizontalHeaderLabels(["Study", "Peak T [K]", "Solve [s]", "Residual [J]"])
        self.compare_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.compare_table.setMaximumHeight(130)
        layout.addWidget(self.compare_table)

        # 3D Time slider (section/clip controls live in the 3D viewport toolbar)
        view_group = QGroupBox("3D Temperature Snapshot")
        v_form = QFormLayout(view_group)
        self.time_label = QLabel("t = 0.000 s")
        self.time_slider = QSlider(Qt.Orientation.Horizontal)
        self.time_slider.setRange(0, 0)
        self.time_slider.valueChanged.connect(self._on_slider)
        v_form.addRow(self.time_label, self.time_slider)
        tip = QLabel("Use the Section bar above the 3D view for X/Y/Z cutaways and 3D slices.")
        tip.setWordWrap(True)
        tip.setStyleSheet("color: #64748b; font-size: 11px;")
        v_form.addRow(tip)
        layout.addWidget(view_group)

        self.summary_box = QTextEdit()
        self.summary_box.setReadOnly(True)
        layout.addWidget(self.summary_box)

        exp_row = QHBoxLayout()
        self.export_btn = QPushButton("Export 3D PNG...")
        self.export_btn.clicked.connect(self.export_png_requested.emit)
        self.export_csv_btn = QPushButton("Export Comparison CSV...")
        self.export_csv_btn.clicked.connect(self._emit_export_csv)
        exp_row.addWidget(self.export_btn)
        exp_row.addWidget(self.export_csv_btn)
        layout.addLayout(exp_row)

    def sync_from_state(self, state: ProjectState):
        self.study_list.blockSignals(True)
        self.study_list.clear()
        self.compare_table.setRowCount(len(state.studies))
        for row, rec in enumerate(state.studies):
            pk = rec.summary.get("peak_temperature_K", 0.0)
            solve_s = rec.summary.get("solve_seconds", 0.0)
            res_j = rec.summary.get("max_energy_residual_J", 0.0)
            self.study_list.addItem(QListWidgetItem(f"{rec.name}  (max {pk:.1f} K)"))
            for col, text in enumerate((rec.name, f"{pk:.1f}", f"{solve_s:.2f}", f"{res_j:.2e}")):
                item = QTableWidgetItem(text)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.compare_table.setItem(row, col, item)
        self.study_list.blockSignals(False)

        self.compare_part_combo.clear()
        self.compare_part_combo.addItem("Overall Peak")
        for p in state.part_names:
            self.compare_part_combo.addItem(p)

        if state.studies:
            self.study_list.setCurrentRow(len(state.studies) - 1)

    def set_snapshot_times(self, snap_times):
        self._snap_times = [float(t) for t in snap_times]
        self.time_slider.blockSignals(True)
        self.time_slider.setRange(0, max(0, len(self._snap_times) - 1))
        self.time_slider.setValue(max(0, len(self._snap_times) - 1))
        self.time_slider.blockSignals(False)
        if self._snap_times:
            self.time_label.setText(f"t = {self._snap_times[-1]:.3f} s")

    def show_summary(self, summary: Dict):
        lines = [
            f"Peak temperature: {summary.get('peak_temperature_K', 0.0):.2f} K",
            f"Solve time:       {summary.get('solve_seconds', 0.0):.2f} s ({summary.get('iterations', 0)} iters)",
            f"Energy residual:  {summary.get('max_energy_residual_J', 0.0):.2e} J",
            "",
            "Per-part peaks:",
        ]
        for pname, val in summary.get("part_peaks_K", {}).items():
            lines.append(f"  {pname}: {val:.2f} K")
        self.summary_box.setPlainText("\n".join(lines))

    def _on_study_row(self, row: int):
        if row >= 0:
            self.study_selected.emit(row)

    def _on_slider(self, idx: int):
        if 0 <= idx < len(self._snap_times):
            self.time_label.setText(f"t = {self._snap_times[idx]:.3f} s")
        self.snapshot_changed.emit(idx)

    def _emit_clip(self, *_):
        self.clip_changed.emit(self.clip_axis_combo.currentText(), self.clip_offset_spin.value(), self.time_slider.value())

    def _emit_compare(self):
        indices = sorted({idx.row() for idx in self.study_list.selectedIndexes()})
        if not indices:
            indices = list(range(self.study_list.count()))
        part = self.compare_part_combo.currentText()
        self.compare_requested.emit(indices, "" if part == "Overall Peak" else part)

    def _emit_delete_study(self):
        row = self.study_list.currentRow()
        if row >= 0:
            self.delete_study_requested.emit(row)

    def _emit_load_settings(self):
        row = self.study_list.currentRow()
        if row >= 0:
            self.load_study_settings_requested.emit(row)

    def _emit_export_csv(self):
        indices = sorted({idx.row() for idx in self.study_list.selectedIndexes()})
        if not indices:
            indices = list(range(self.study_list.count()))
        self.export_csv_requested.emit(indices)
