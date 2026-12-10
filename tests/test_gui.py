"""Automated tests for the pfc_thermal GUI backend, subprocess worker, and widgets."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pfc_thermal.gui.state import CustomMaterialSpec, ProjectState, SurfaceInfo


def test_project_state_roundtrip_and_custom_material(tmp_path):
    state = ProjectState(name="Test Project", work_dir=str(tmp_path))
    custom = CustomMaterialSpec(
        name="my_alloy",
        melting_point_K=2800.0,
        k_table=[[300.0, 120.0], [1500.0, 90.0]],
        cp_table=[[300.0, 200.0], [1500.0, 250.0]],
        rho_table=[[300.0, 10200.0]],
        eps_table=[[300.0, 0.3], [1500.0, 0.4]],
    )
    state.custom_materials[custom.name] = custom
    state.part_names = ["button_0", "graphite_head"]
    state.part_materials = {"button_0": "my_alloy", "graphite_head": "graphite"}
    state.surfaces = [
        SurfaceInfo("button_0", 0, "lip_a", "side_contact", 22.0, "Plane", ["graphite_head"], [0.0, 0.0, -1.5]),
        SurfaceInfo("graphite_head", 0, "lip_b", "side_contact", 22.0, "Plane", ["button_0"], [0.0, 0.0, -1.5]),
    ]

    # Mirroring shared interface law updates both sides.
    changed = state.set_surface_kind("button_0", 0, "bonded", mirror=True)
    assert set(changed) == {("button_0", 0), ("graphite_head", 0)}
    assert state.get_surface("graphite_head", 0).kind == "bonded"

    saved = state.save(tmp_path / "test.pfc.json")
    reloaded = ProjectState.load(saved)
    assert reloaded.name == "Test Project"
    assert "my_alloy" in reloaded.available_material_names()
    mat = reloaded.resolve_material("my_alloy")
    assert float(mat.k(900.0)) == pytest.approx(105.0)
    assert float(mat.rho(900.0)) == pytest.approx(10200.0)


def test_worker_subprocess_pipeline_and_tessellation(tmp_path):
    """End-to-end subprocess test: build_geometry -> mesh -> solve (including custom material)."""
    state = ProjectState(name="Worker Smoke", work_dir=str(tmp_path))
    state.geometry.source = "preset"
    state.geometry.preset_name = "single_button"
    state.mesh.sample_size_mm = 1.5
    state.mesh.head_size_mm = 6.0
    state.mesh.threads = 2
    state.physics.load_mode = "uniform"
    state.physics.q_perp_MW_m2 = 4.0
    state.study.name = "Smoke Study"
    state.study.duration_s = 0.04
    state.study.dt_s = 0.02
    state.study.snapshot_interval_s = 0.02

    def _run_worker(cmd: str, st: ProjectState):
        req = tmp_path / f"req_{cmd}.json"
        st.save(req)
        proc = subprocess.run(
            [sys.executable, "-m", "pfc_thermal.gui.worker", cmd, str(req)],
            capture_output=True,
            text=True,
            check=True,
        )
        events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        results = [e["payload"] for e in events if e.get("type") == "result"]
        assert len(results) == 1, proc.stdout + proc.stderr
        return results[0], events

    # 1. Build geometry + surface pick mesh
    geo_res, _ = _run_worker("build_geometry", state)
    assert set(geo_res["part_names"]) == {"button_0", "graphite_head"}
    assert Path(geo_res["step_path"]).exists()
    assert Path(geo_res["pick_mesh_path"]).exists()
    with np.load(geo_res["pick_mesh_path"]) as pm:
        assert len(pm["triangles"]) > 20
        assert set(np.unique(pm["part_ids"])) == {0, 1}

    state.part_names = geo_res["part_names"]
    state.part_materials = geo_res["part_materials"]
    state.surfaces = [SurfaceInfo(**s) for s in geo_res["surfaces"]]
    state.step_path = geo_res["step_path"]
    state.pick_mesh_path = geo_res["pick_mesh_path"]

    # Assign a custom material to button_0 to verify end-to-end custom material support.
    state.custom_materials["custom_w"] = CustomMaterialSpec(name="custom_w")
    state.part_materials["button_0"] = "custom_w"

    # 2. Mesh assembly
    mesh_res, _ = _run_worker("mesh", state)
    assert Path(mesh_res["mesh_vtu_path"]).exists()
    assert mesh_res["mesh_stats"]["tetrahedra"] > 50
    state.mesh_vtu_path = mesh_res["mesh_vtu_path"]
    state.mesh_stats = mesh_res["mesh_stats"]

    # 3. Solve with progress streaming (uniform)
    solve_res, events = _run_worker("solve", state)
    progress_events = [e for e in events if e.get("type") == "progress"]
    assert len(progress_events) == 2
    assert progress_events[-1]["step"] == progress_events[-1]["total"] == 2
    assert solve_res["summary"]["peak_temperature_K"] > 300.0
    assert solve_res["summary"]["max_energy_residual_J"] < 1e-4
    assert Path(solve_res["result_npz"]).exists()
    with np.load(solve_res["result_npz"]) as res_npz:
        assert "heated_triangles" in res_npz
        assert "heated_q_perp_MW_m2" in res_npz
        assert float(res_npz["heated_q_perp_MW_m2"].max()) == pytest.approx(4.0)

    # 4. Solve with directional heat-flux angle (alpha_B_deg & azimuth_deg)
    state.physics.load_mode = "directional"
    state.physics.q_parallel_MW_m2 = 20.0
    state.physics.alpha_B_deg = 2.0
    state.physics.azimuth_deg = -90.0
    state.study.name = "Angled Study"
    dir_res, _ = _run_worker("solve", state)
    assert dir_res["summary"]["peak_temperature_K"] > 300.0
    with np.load(dir_res["result_npz"]) as res_npz:
        assert "flux_incoming_dir" in res_npz
        assert res_npz["flux_incoming_dir"][1] < -0.99
        assert res_npz["flux_incoming_dir"][2] < 0.0
    # 5. Verify persistent --serve worker mode executes without restarting Python
    req = tmp_path / "req_serve.json"
    state.save(req)
    proc = subprocess.Popen(
        [sys.executable, "-m", "pfc_thermal.gui.worker", "--serve"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert json.loads(proc.stdout.readline())["type"] == "ready"
    proc.stdin.write(json.dumps({"cmd": "build_geometry", "req_path": str(req)}) + "\n")
    proc.stdin.flush()
    got_result = False
    for line in proc.stdout:
        evt = json.loads(line)
        if evt["type"] == "result":
            got_result = True
        elif evt["type"] == "done":
            break
    proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
    proc.stdin.flush()
    proc.wait(timeout=10)
    assert got_result and proc.returncode == 0


def test_solver_progress_callback_cancellation(tmp_path):
    from pfc_thermal.cad import CADMesh, MeshOptions, build_dimes_head_cad, mesh_assembly
    from pfc_thermal.cad.thermal import CADAssemblySolver
    from pfc_thermal.dimes_head import DiMESHeadGeometry

    buttons = [DiMESHeadGeometry(tilt_deg=0.0, protrusion_mm=0.0)]
    assembly = build_dimes_head_cad(buttons, tmp_path / "cancel.step")
    mesh = mesh_assembly(assembly, MeshOptions(sample_size_mm=2.0, head_size_mm=8.0))
    solver = CADAssemblySolver(mesh, h_contact=750.0, T_vessel=300.0, T_fixed=300.0)

    seen = []

    def _cancel_on_step_1(step, total, time_s, part_max):
        seen.append((step, total, time_s))
        return False

    with pytest.raises(InterruptedError):
        solver.solve(q_perp=2e6, duration=0.1, dt=0.02, progress_callback=_cancel_on_step_1)
    assert len(seen) == 1 and seen[0][0] == 1


def test_gui_panels_headless():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from pfc_thermal.gui.panels import (
        CustomMaterialDialog,
        GeometryPanel,
        MaterialsPanel,
        MeshPanel,
        PhysicsPanel,
        ResultsPanel,
        StudyPanel,
    )
    from pfc_thermal.gui.plots import DimensionsPlotWidget, HistoryPlotWidget, LoadPreviewWidget
    from pfc_thermal.gui.state import PRESET_DEFAULTS, StudyRecord

    app = QApplication.instance() or QApplication([])
    state = ProjectState()
    state.part_names = ["button_0", "graphite_head"]
    state.part_materials = {"button_0": "tungsten", "graphite_head": "graphite"}
    state.surfaces = [
        SurfaceInfo("button_0", 0, "top", "heated", 28.3, "Plane", [], [0.0, 0.0, 0.0]),
        SurfaceInfo("button_0", 1, "side", "unassigned", 12.0, "Cylinder", [], [0.0, 0.0, -1.0]),
    ]
    state.studies = [
        StudyRecord(
            name="Study A",
            config=state.to_dict()["study"],
            result_npz="",
            summary={
                "peak_temperature_K": 650.0,
                "solve_seconds": 1.2,
                "max_energy_residual_J": 1e-8,
                "part_peaks_K": {"button_0": 650.0},
                "time_s": [0.0, 0.1],
                "part_max_histories": {"button_0": [300.0, 650.0]},
            },
        ),
        StudyRecord(
            name="Study B",
            config=state.to_dict()["study"],
            result_npz="",
            summary={
                "peak_temperature_K": 720.0,
                "solve_seconds": 1.4,
                "max_energy_residual_J": 2e-8,
                "part_peaks_K": {"button_0": 720.0},
                "time_s": [0.0, 0.1],
                "part_max_histories": {"button_0": [300.0, 720.0]},
            },
        ),
    ]

    geo_p, mat_p, phys_p, mesh_p, study_p, res_p = (
        GeometryPanel(), MaterialsPanel(), PhysicsPanel(), MeshPanel(), StudyPanel(), ResultsPanel()
    )
    for panel in (geo_p, mat_p, phys_p, mesh_p, study_p, res_p):
        panel.sync_from_state(state)

    assert "1 surface(s) are still unassigned" in phys_p.bc_status_label.text()
    assert res_p.compare_table.rowCount() == 2
    assert res_p.compare_table.item(1, 0).text() == "Study B"

    # Multi-select from 3D (Ctrl+Click) preserves both rows in the table.
    phys_p.select_surface_from_3d("button_0", 0, additive=False)
    phys_p.select_surface_from_3d("button_0", 1, additive=True)
    assert set(phys_p._selected_surface_keys()) == {("button_0", 0), ("button_0", 1)}

    # Refreshing surface table after a BC edit must not clobber unsaved spinbox edits.
    phys_p.q_perp_spin.setValue(12.5)
    phys_p.sync_surfaces_from_state(state)
    assert phys_p.q_perp_spin.value() == pytest.approx(12.5)

    dlg = CustomMaterialDialog()
    initial_rows = dlg._tables["k_table"].rowCount()
    dlg._add_row()
    assert dlg._tables["k_table"].rowCount() == initial_rows + 1
    dlg._remove_row()
    assert dlg._tables["k_table"].rowCount() == initial_rows
    spec = dlg.build_spec()
    assert spec.name == "custom_alloy"

    hist = HistoryPlotWidget()
    hist.plot_study([0.0, 0.1], {"button_0": [300.0, 450.0]})
    hist.plot_comparison([{"name": s.name, "summary": s.summary} for s in state.studies], part_name="button_0")

    preview = LoadPreviewWidget()
    preview.plot_uniform(5.0, 0.5, 28.3)
    preview.plot_csv(np.array([0.0, 0.5]), np.array([2.0, 6.0]), "pulse.csv")

    dims = DimensionsPlotWidget()
    for preset in ("single_button", "dimes_7_buttons", "tilted_head"):
        st = ProjectState()
        st.geometry.source = "preset"
        st.geometry.preset_name = preset
        st.geometry.params = dict(PRESET_DEFAULTS[preset])
        dims.plot_state(st)
        assert len(dims.figure.axes) == 2
    assert app is not None
