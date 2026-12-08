"""Tests for Phase 1 & Phase 2 utilities promoted into pfc_thermal."""
import numpy as np
import pytest

from pfc_thermal.diiid import (
    BinnedFlux,
    normalize_downward_bfield,
    piecewise_linear_bin_average,
    reconstruct_eich_profile,
)
from pfc_thermal.dimes_head.pyvista import compute_flux_clim
from pfc_thermal.visualization import plot_multi_part_history


def test_normalize_downward_bfield_reverses_along_field_line():
    b_raw = np.array([-0.04, -2.40, 0.075])
    b_down, incoming = normalize_downward_bfield(b_raw)
    assert b_down[2] < 0.0
    np.testing.assert_allclose(b_down, -b_raw)
    np.testing.assert_allclose(incoming, -b_raw / np.linalg.norm(b_raw))
    # Already downward vector stays unchanged.
    b_down2, incoming2 = normalize_downward_bfield(b_down)
    np.testing.assert_allclose(b_down2, b_down)
    np.testing.assert_allclose(incoming2, incoming)


def test_piecewise_linear_bin_average_conserves_integral():
    t = np.array([0.0, 0.3, 1.0])
    y = np.array([0.0, 6.0, 2.0])
    edges = np.array([0.0, 0.5, 1.0])
    means = piecewise_linear_bin_average(t, y, edges)
    exact_integral = float(np.trapezoid(y, t))
    binned_integral = float(np.sum(means * np.diff(edges)))
    assert binned_integral == pytest.approx(exact_integral, rel=1e-12)

    bf = BinnedFlux(edges, means)
    assert bf(0.25) == pytest.approx(means[0])
    assert bf(0.75) == pytest.approx(means[1])
    assert bf(-0.1) == 0.0
    assert bf(1.5) == 0.0


def test_reconstruct_eich_profile_and_uniform_mode():
    r_osp = 1.47
    r_dimes = 1.486
    lam = 0.020
    radii = np.array([1.50, 1.53, 1.56, 1.59])
    q_vals = 80e6 * np.exp(-(radii - r_osp) / lam)
    snap = {
        "dimes": {"R_m": r_dimes, "Z_m": -1.249},
        "outer_strike_point": {"R_m": r_osp},
        "load": {"q_parallel_W_m2": float(q_vals[0]), "source_probes": "S-1"},
        "probe_window": [
            {"probe": f"S-{i+1}", "R_m": float(r), "q_parallel_W_m2": float(q)}
            for i, (r, q) in enumerate(zip(radii, q_vals))
        ],
    }
    fn, info = reconstruct_eich_profile(snap, mode="eich", spreading_mm=3.0)
    assert info["mode"] == "eich"
    assert info["lambda_q_target_mm"] == pytest.approx(20.0, rel=1e-6)
    # Must match the anchor probe at R = 1.50 m.
    assert float(fn(radii[0] - r_dimes)) == pytest.approx(q_vals[0], rel=1e-6)

    fn_u, info_u = reconstruct_eich_profile(snap, mode="uniform")
    assert info_u["mode"] == "uniform"
    assert float(fn_u(0.0)) == pytest.approx(q_vals[0])


def test_compute_flux_clim_linear_and_log():
    vals = np.array([0.0, 0.25, 12.5, 25.0])
    assert compute_flux_clim(vals, log_scale=False) == (0.0, 25.0)
    lo, hi = compute_flux_clim(vals, log_scale=True)
    assert lo == pytest.approx(0.1)
    assert hi == pytest.approx(25.0)
    with pytest.raises(ValueError):
        compute_flux_clim(vals, log_scale=True, log_min=-1.0)


def test_plot_multi_part_history_writes_png(tmp_path):
    t = np.linspace(0.0, 1.0, 21)
    curves = [("S6", 300.0 + 1000.0 * t, {"ls": "-"}), ("S0", 300.0 + 100.0 * t, {"ls": "--"})]
    out = tmp_path / "history.png"
    fig = plot_multi_part_history(t, curves, save_path=out, reference_time_s=0.5)
    assert out.exists() and out.stat().st_size > 1000
    assert fig is not None


def test_hexagonal_button_layout_and_multi_button_geometry():
    from pfc_thermal.dimes_head import (
        DiMESMultiButtonGeometry,
        hexagonal_button_layout,
    )

    buttons = hexagonal_button_layout(pitch_mm=10.92, tilted=(1, 2, 3, 4), flow_sign=-1)
    assert len(buttons) == 7
    assert buttons[0].sample_x == 0.0 and buttons[0].sample_y == 0.0
    assert buttons[0].tilt_deg == 0.0
    # Downstream angled buttons (1..4) lie on y <= 0 and rise along -y (ramp_sign == -1).
    for idx in (1, 2, 3, 4):
        assert buttons[idx].tilt_deg == pytest.approx(15.0)
        assert buttons[idx].ramp_sign == -1
        assert buttons[idx].sample_y <= 1e-12

    multi = DiMESMultiButtonGeometry(buttons, sample_indices=range(1, 7))
    # Negative slope must be preserved at the ramp of a tilted button.
    b2 = buttons[2]
    _, slope = multi.height_and_slope(np.array([b2.sample_x]), np.array([b2.sample_y + 0.002]))
    assert slope[0] < 0.0
    # Button 0 (S0) is excluded from sample_solid_mask, while button 1 is included.
    assert not multi.sample_solid_mask(0.0, 0.0, -0.002)
    assert multi.sample_solid_mask(buttons[1].sample_x, buttons[1].sample_y, -0.002)


def test_solver3d_vacuum_rear_bc():
    from pfc_thermal import PFCSimulation
    from pfc_thermal.solver_3d import Solver3D
    from pfc_thermal.thermal_system import VACUUM_FACE

    sim = PFCSimulation(
        material="tungsten",
        cross_section="square",
        width_mm=6.0,
        length_mm=6.0,
        thickness_mm=4.0,
        toroidal_tilt_deg=0.0,
        q_parallel=5e6,
        alpha_B_deg=90.0,
        h_contact_side=750.0,
        h_contact_bottom=5000.0,  # Ignored when rear_bc == "vacuum"
        T_graphite=350.0,
        T_vessel=300.0,
        evaporation=False,
        nx=5,
        ny=5,
        nz=4,
    )
    solver = Solver3D(
        sim.geometry, sim.material, sim.plasma, sim.profile, sim.boundary, rear_bc="vacuum"
    )
    assert np.all(solver.system.kinds[solver.bot_face_mask] == VACUUM_FACE)
    # Environment on vacuum rear faces must be vessel temperature (300 K), not graphite (350 K).
    solver.system.set_time(0.0)
    assert np.allclose(solver.system.environment[solver.bot_face_mask], 300.0)
    res = solver.solve(t_total=0.05, dt=0.025, T_initial=300.0)
    assert res.peak_temperature > 300.0
    assert np.max(np.abs(res.energy_balance_error_percent)) < 1e-6

    with pytest.raises(ValueError):
        Solver3D(sim.geometry, sim.material, sim.plasma, sim.profile, sim.boundary, rear_bc="invalid")


def test_stepped_button_solver_from_core(tmp_path):
    from pfc_thermal.dimes_head import SteppedButtonSolver, WestSampleGeometry

    g = WestSampleGeometry()
    solver = SteppedButtonSolver(g, h_side=750.0, T_graphite=300.0, T_vessel=300.0, dr_mm=0.5, dz_mm=0.5)
    res = solver.solve(q_perp=5e6, duration=0.05, dt=0.025, T_initial=300.0)
    assert res.peak_surface > 300.0
    assert float(np.max(np.abs(res.energy_balance_error))) < 1e-5
    out = tmp_path / "button.npz"
    res.save(out)
    assert out.exists()


def test_cad_builders_validate_reuse_and_directional_flux(tmp_path):
    pytest.importorskip("cadquery")
    pytest.importorskip("gmsh")
    pytest.importorskip("meshio")
    from pfc_thermal.cad import (
        MeshOptions,
        build_dimes_head_cad,
        load_or_mesh_assembly,
    )
    from pfc_thermal.cad.thermal import CADAssemblySolver
    from pfc_thermal.dimes_head import DiMESHeadGeometry
    from pfc_thermal.materials import Graphite, Tungsten

    buttons = [
        DiMESHeadGeometry(sample_x_mm=0.0, sample_y_mm=0.0, tilt_deg=0.0, ramp_sign=-1),
        DiMESHeadGeometry(sample_x_mm=10.92, sample_y_mm=0.0, tilt_deg=15.0, ramp_sign=-1),
    ]
    step_path = tmp_path / "head.step"
    mesh_path = tmp_path / "head.vtu"
    opts = MeshOptions(sample_size_mm=2.0, head_size_mm=6.0, threads=2)

    assembly, mesh, _ = load_or_mesh_assembly(
        step_path,
        mesh_path,
        opts,
        builder_fn=lambda p: build_dimes_head_cad(
            buttons, p, button_materials={0: Graphite, 1: Tungsten}, contact_mode="lip"
        ),
        reuse=False,
    )
    assert set(assembly.parts) == {"button_0", "button_1", "graphite_head"}
    assert assembly.parts["button_0"].material_name == "graphite"
    assert assembly.parts["button_1"].material_name == "tungsten"

    records = mesh.validate_measures()
    assert set(records) == {"button_0", "button_1", "graphite_head"}
    assert abs(records["button_0"]["mesh_volume_error_percent"]) < 15.0

    # Reuse path should reload without invoking builder_fn.
    assembly2, mesh2, _ = load_or_mesh_assembly(
        step_path,
        mesh_path,
        opts,
        builder_fn=lambda p: (_ for _ in ()).throw(AssertionError("should not rebuild")),
        reuse=True,
    )
    assert len(mesh2.tetrahedra) == len(mesh.tetrahedra)
    assert set(assembly2.parts) == set(assembly.parts)

    solver = CADAssemblySolver(mesh2, h_contact=750.0, T_vessel=300.0, T_fixed=300.0)
    # Aligned downward field (Bphi < 0, BZ < 0 -> d_y < 0 matching ramp_sign=-1).
    cb_aligned = solver.make_directional_flux_callback(
        buttons,
        probe_time=np.array([0.0, 1.0]),
        probe_q_parallel=np.array([20e6, 20e6]),
        edges=np.array([0.0, 0.5, 1.0]),
        field_time=np.array([0.0, 1.0]),
        field_r_phi_z=np.array([[0.0, -2.0, -0.07], [0.0, -2.0, -0.07]]),
    )
    load = cb_aligned(0.25)
    assert load.shape == (solver.n_dofs,)
    assert float(load.sum()) > 0.0
    tilted_power_aligned = float(load[solver.part_dofs["button_1"]].sum())
    assert tilted_power_aligned > 50.0

    # Reversed toroidal flow (stale pre-v0.2 EFIT with BZ > 0, Bphi < 0) must warn.
    with pytest.warns(UserWarning, match="opposes all tilted button ramps"):
        cb_reversed = solver.make_directional_flux_callback(
            buttons,
            probe_time=np.array([0.0, 1.0]),
            probe_q_parallel=np.array([20e6, 20e6]),
            edges=np.array([0.0, 0.5, 1.0]),
            field_time=np.array([0.0, 1.0]),
            field_r_phi_z=np.array([[0.0, -2.0, 0.07], [0.0, -2.0, 0.07]]),
        )
    tilted_power_reversed = float(cb_reversed(0.25)[solver.part_dofs["button_1"]].sum())
    assert tilted_power_aligned > 10.0 * tilted_power_reversed


def test_plot_sample_history_and_surface_flux_overview(tmp_path):
    from pfc_thermal.visualization import plot_sample_history, plot_surface_flux_overview
    from pfc_thermal.dimes_head import hexagonal_button_layout

    t = np.linspace(0.0, 1.0, 11)
    series = {"S6": 400.0 + 1000.0 * t, "S0": 400.0 + 200.0 * t}
    p_temp = tmp_path / "temp_hist.png"
    plot_sample_history(t, series, samples=("S6", "S0"), quantity="temperature", save_path=p_temp)
    assert p_temp.exists() and p_temp.stat().st_size > 1000

    p_flux = tmp_path / "flux_hist.png"
    plot_sample_history(t, {"S6": 25.0 * t}, samples=("S6",), quantity="heat_flux", save_path=p_flux)
    assert p_flux.exists() and p_flux.stat().st_size > 1000

    buttons = hexagonal_button_layout(pitch_mm=10.92, tilted=(1, 2, 3, 4), flow_sign=-1)
    tri = np.array([[[0.0, 0.0, 0.0], [0.003, 0.0, 0.0], [0.0, 0.003, 0.0]]])
    p_ov = tmp_path / "overview.png"
    fig = plot_surface_flux_overview(
        [(tri, np.array([10.0]), None)],
        buttons,
        ("S0", "S3", "S4", "S5", "S6", "S1", "S2"),
        incoming=[0.0, -0.999, -0.03],
        flip_y=True,
        save_path=p_ov,
    )
    assert p_ov.exists() and p_ov.stat().st_size > 1000
    # Verify y-axis is inverted on the 2D plan subplot when flip_y=True.
    plan_ax = fig.axes[0]
    y0, y1 = plan_ax.get_ylim()
    assert y0 > y1


def test_fetch_shot_history_cache_rejects_mismatched_params(tmp_path, monkeypatch):
    from pfc_thermal.diiid import shot_history

    fetch_calls = []

    class FakeLangmuir:
        def __init__(self, shot, server=None, gamma_sheath=7.0, q_source="computed"):
            self.shot = shot
            self.gamma = gamma_sheath
            self.q_source = q_source

        def fetch_probes(self, probes):
            fetch_calls.append((self.shot, tuple(probes), self.gamma, self.q_source))
            return {
                p: {"time_ms": np.array([0.0, 1000.0]), "q_parallel_W_m2": np.array([float(self.shot), float(self.shot)])}
                for p in probes
            }

    class FakeEFIT:
        def __init__(self, shot, tree=None, server=None):
            self.tree = tree or "EFIT01"
            self.gtime = np.array([0.0, 1000.0])

        def fetch(self):
            return self

        def calculate_bfield(self, r_m, z_m, t_ms):
            return {"BR": r_m, "Bt": -2.0, "BZ": -0.05}

    monkeypatch.setattr(shot_history, "LangmuirFetcher", FakeLangmuir)
    monkeypatch.setattr(shot_history, "EFITFetcher", FakeEFIT)

    cache = tmp_path / "history.npz"
    d1 = shot_history.fetch_shot_history(187181, ["S-1"], cache_path=cache)
    assert len(fetch_calls) == 1
    assert d1["parallel"][0] == pytest.approx(187181.0)

    # Identical request hits the cache.
    d2 = shot_history.fetch_shot_history(187181, ["S-1"], cache_path=cache)
    assert len(fetch_calls) == 1
    assert d2["parallel"][0] == pytest.approx(187181.0)

    # Different shot invalidates the cache and re-fetches.
    d3 = shot_history.fetch_shot_history(207739, ["S-1"], cache_path=cache)
    assert len(fetch_calls) == 2
    assert d3["parallel"][0] == pytest.approx(207739.0)

    # Different probe or gamma_sheath also invalidates the cache.
    shot_history.fetch_shot_history(207739, ["S-2"], cache_path=cache)
    assert len(fetch_calls) == 3
    shot_history.fetch_shot_history(207739, ["S-2"], gamma_sheath=5.0, cache_path=cache)
    assert len(fetch_calls) == 4

    # Legacy cache missing schema_version (e.g. pre-v0.2 EFIT poloidal sign) is invalidated.
    import json
    with np.load(cache) as old:
        data = {k: old[k].copy() for k in old.files}
    meta = json.loads(str(data["cache_metadata"].item()))
    meta.pop("schema_version", None)
    data["cache_metadata"] = json.dumps(meta, sort_keys=True)
    np.savez(cache, **data)
    shot_history.fetch_shot_history(207739, ["S-2"], gamma_sheath=5.0, cache_path=cache)
    assert len(fetch_calls) == 5


def test_vacuum_rear_radiation_is_not_counted_as_graphite_loss():
    from pfc_thermal import PFCSimulation
    from pfc_thermal.solver_3d import Solver3D

    for method in ("implicit", "explicit"):
        sim = PFCSimulation(
            material="tungsten",
            cross_section="square",
            width_mm=10.0,
            length_mm=10.0,
            thickness_mm=5.0,
            toroidal_tilt_deg=0.0,
            q_parallel=0.0,
            alpha_B_deg=90.0,
            h_contact_side=750.0,
            h_contact_bottom=0.0,
            T_graphite=500.0,
            T_vessel=300.0,
            evaporation=False,
            nx=4,
            ny=4,
            nz=3,
        )
        solver = Solver3D(
            sim.geometry, sim.material, sim.plasma, sim.profile, sim.boundary, rear_bc="vacuum"
        )
        res = solver.solve(t_total=0.001, dt=0.001, T_initial=500.0, method=method)
        # Side faces are at 500 K matching 500 K graphite, so graphite loss must be ~0 (not rear radiation!).
        assert abs(res.energy_lost_graphite[-1]) < 1e-6
        assert res.energy_radiated_vacuum is not None
        assert res.energy_radiated_vacuum[-1] > 1e-5
        assert abs(res.energy_balance_error_percent[-1]) < 1e-5


def test_simulation_summary_1d_prescribed_flux_and_failed_3d_rollback():
    from pfc_thermal import PFCSimulation

    sim = PFCSimulation(
        material="tungsten",
        cross_section="circular",
        diameter_mm=10.0,
        thickness_mm=4.0,
        q_parallel=0.0,
        alpha_B_deg=90.0,
        evaporation=False,
        nx=4,
        ny=4,
        nz=3,
    )
    sim.run_1d(t_total=0.02, dt=0.01, T_initial=300.0, nz=10, surface_flux=1.0e6)
    summary_1d = sim.summary()
    assert "Prescribed surface heat flux (1D run)" in summary_1d
    assert "1.00 MW/m²" in summary_1d

    # Successful 3D plasma run followed by a failed prescribed-flux 3D run must not relabel prior results.
    sim3 = PFCSimulation(
        material="tungsten",
        cross_section="circular",
        diameter_mm=10.0,
        thickness_mm=4.0,
        q_parallel=5.0e6,
        alpha_B_deg=90.0,
        evaporation=False,
        nx=4,
        ny=4,
        nz=3,
    )
    sim3.run(t_total=0.02, dt=0.01, T_initial=300.0)
    before = sim3.summary()
    assert "Plasma & Heat Flux Configuration" in before
    with pytest.raises(ValueError):
        sim3.run(t_total=0.02, dt=0.01, T_initial=300.0, surface_flux=np.full((4, 4), -1.0))
    assert sim3.summary() == before


def test_cad_material_overrides_apply_on_fresh_build(tmp_path):
    pytest.importorskip("cadquery")
    pytest.importorskip("gmsh")
    pytest.importorskip("meshio")
    from pfc_thermal.cad import MeshOptions, build_dimes_head_cad, load_or_mesh_assembly
    from pfc_thermal.dimes_head import DiMESHeadGeometry
    from pfc_thermal.materials import Graphite, Tungsten

    buttons = [DiMESHeadGeometry(sample_x_mm=0.0, sample_y_mm=0.0, tilt_deg=0.0)]
    step_path = tmp_path / "head.step"
    mesh_path = tmp_path / "head.vtu"
    opts = MeshOptions(sample_size_mm=2.5, head_size_mm=6.0, threads=2)

    # Builder assigns Tungsten by default, but material_overrides requests Graphite on fresh build.
    assembly, _, _ = load_or_mesh_assembly(
        step_path,
        mesh_path,
        opts,
        builder_fn=lambda p: build_dimes_head_cad(buttons, p, button_materials=[Tungsten]),
        reuse=False,
        material_overrides={"button_0": Graphite},
    )
    assert assembly.parts["button_0"].material_name == "graphite"


def test_import_mdsplus_falls_back_to_mdsthin(monkeypatch):
    import sys
    import types
    from pfc_thermal.diiid.configuration import import_mdsplus

    sentinel = types.SimpleNamespace(Connection=object)
    fake_mdsthin = types.ModuleType("mdsthin")
    fake_mdsthin.MDSplus = sentinel
    monkeypatch.setitem(sys.modules, "MDSplus", None)
    monkeypatch.setitem(sys.modules, "mdsthin", fake_mdsthin)
    assert import_mdsplus() is sentinel


def test_missing_local_settings_warns_and_exits(tmp_path, monkeypatch):
    from pfc_thermal.diiid import configuration

    monkeypatch.delenv("MDS_SERVER", raising=False)
    monkeypatch.delenv("EFIT_TREE", raising=False)
    monkeypatch.setattr(configuration, "SETTINGS_PATH", tmp_path / "missing_local_settings.py")
    monkeypatch.setattr(configuration, "USER_SETTINGS_PATH", tmp_path / "missing_user_settings.py")
    with pytest.warns(UserWarning, match="DIII-D MDSplus settings are missing"):
        with pytest.raises(SystemExit) as exc:
            configuration.load_settings()
    assert exc.value.code == 0


def test_load_settings_env_and_user_home_fallback(tmp_path, monkeypatch):
    from pfc_thermal.diiid import configuration

    missing_repo = tmp_path / "missing_repo_settings.py"
    user_file = tmp_path / "user_local_settings.py"
    user_file.write_text('MDS_SERVER = "user.example"\nEFIT_TREE = "EFIT02"\n')

    monkeypatch.delenv("MDS_SERVER", raising=False)
    monkeypatch.delenv("EFIT_TREE", raising=False)
    monkeypatch.setattr(configuration, "SETTINGS_PATH", missing_repo)
    monkeypatch.setattr(configuration, "USER_SETTINGS_PATH", user_file)

    s_user = configuration.load_settings()
    assert s_user.server == "user.example"
    assert s_user.efit_tree == "EFIT02"

    monkeypatch.setenv("MDS_SERVER", "env.example")
    monkeypatch.setenv("EFIT_TREE", "EFIT03")
    s_env = configuration.load_settings()
    assert s_env.server == "env.example"
    assert s_env.efit_tree == "EFIT03"


def test_gmsh_occ_cad_fallback_dimes_and_west(tmp_path, monkeypatch):
    pytest.importorskip("gmsh")
    from pfc_thermal.cad import builders
    from pfc_thermal.dimes_head import (
        DiMESHeadGeometry,
        WestSampleGeometry,
        build_west_cad,
    )

    monkeypatch.setattr(builders, "_has_cadquery", lambda: False)

    buttons = [
        DiMESHeadGeometry(sample_x_mm=0.0, sample_y_mm=0.0, tilt_deg=0.0, ramp_sign=-1),
        DiMESHeadGeometry(sample_x_mm=10.92, sample_y_mm=0.0, tilt_deg=15.0, ramp_sign=-1),
    ]
    dimes_assy = builders.build_dimes_head_cad(buttons, tmp_path / "dimes_gmsh.step")
    assert set(dimes_assy.parts) == {"button_0", "button_1", "graphite_head"}
    assert all(p.volume_mm3 > 0 for p in dimes_assy.parts.values())
    assert any(s.kind == "side_contact" for s in dimes_assy.parts["button_1"].surfaces)
    assert any(s.kind == "heated" for s in dimes_assy.parts["button_1"].surfaces)

    west_assy = build_west_cad(tmp_path / "west_gmsh.step", WestSampleGeometry())
    assert set(west_assy.parts) == {"outer_head", "center_head", "square_sample", "button"}
    assert all(p.volume_mm3 > 0 for p in west_assy.parts.values())


def test_efit_calculate_bfield_poloidal_sign_from_ip_and_psi():
    from pfc_thermal.diiid.diagnostics.efit import EFITFetcher

    R = np.linspace(1.0, 2.0, 21)
    Z = np.linspace(-1.5, 0.5, 21)
    RR, ZZ = np.meshgrid(R, Z)
    # Quadratic flux centered at (R0=1.5, Z0=-0.5): psi increases outward from axis
    psi_inc = (RR - 1.5) ** 2 + (ZZ + 0.5) ** 2

    for ip_sign in (+1.0, -1.0):
        for psi_sign in (+1.0, -1.0):
            ef = EFITFetcher(shot=999999, server="mock")
            ef.gtime = np.array([1000.0])
            ef.R, ef.Z = R, Z
            ef.psirz = (psi_sign * psi_inc)[None, :, :]
            ef.ssimag = np.array([0.0])
            ef.ssibry = np.array([psi_sign * 0.25])
            ef.cpasma = np.array([ip_sign * 1.0e6])
            ef.fpol = np.array([[3.4]])
            ef.bcentr = np.array([2.0])
            ef._loaded = True
            # At outboard side (R = 1.7 > R0 = 1.5), Ampere's law requires sign(BZ) = -sign(Ip)
            b = ef.calculate_bfield(1.7, -0.5, 1000.0)
            assert np.sign(b["BZ"]) == -ip_sign


def test_liquid_li_and_sn_viscosity_correlations():
    from pfc_thermal.materials_liquid import Lithium, Tin

    assert Lithium.viscosity(500.0) == pytest.approx(5.309e-4, rel=1e-2)
    assert Lithium.viscosity(700.0) == pytest.approx(3.625e-4, rel=1e-2)
    assert Lithium.viscosity(1000.0) == pytest.approx(2.548e-4, rel=1e-2)

    assert Tin.viscosity(600.0) == pytest.approx(1.460e-3, rel=1e-2)
    assert Tin.viscosity(700.0) == pytest.approx(1.209e-3, rel=1e-2)
    assert Tin.viscosity(1000.0) == pytest.approx(8.618e-4, rel=1e-2)


def test_dimes_visible_honors_ramp_sign():
    from pfc_thermal.dimes_head import DiMESHeadGeometry

    alpha_deg = 2.0
    a = np.radians(alpha_deg)
    direction = np.array([0.0, np.cos(a), -np.sin(a)])
    ys = np.linspace(-0.005, 0.045, 501)
    xs = np.zeros_like(ys)
    zs = np.zeros_like(ys)

    for ramp_sign in (+1, -1):
        g = DiMESHeadGeometry(tilt_deg=15.0, ramp_sign=ramp_sign)
        vis_alpha = g.visible(xs, ys, zs, alpha_deg)
        vis_ray = g.visible_along(xs, ys, zs, direction)
        np.testing.assert_array_equal(vis_alpha, vis_ray)

    # Shadow end must differ between ramp_sign=+1 and ramp_sign=-1.
    g_pos = DiMESHeadGeometry(tilt_deg=15.0, ramp_sign=+1)
    g_neg = DiMESHeadGeometry(tilt_deg=15.0, ramp_sign=-1)
    end_pos = ys[~g_pos.visible(xs, ys, zs, alpha_deg)].max()
    end_neg = ys[~g_neg.visible(xs, ys, zs, alpha_deg)].max()
    assert end_pos - end_neg > 0.002


def test_divertlet_dushman_clausing_factor():
    from pfc_thermal.divertlet import DivertletCavity

    D = 0.02
    A = np.pi * (D / 2.0) ** 2
    L = 0.04  # L/D = 2
    cav = DivertletCavity(target_area_m2=A, recess_depth_m=L, aperture_area_m2=A)
    assert cav.clausing_factor == pytest.approx(1.0 / (1.0 + 0.75 * (L / D)), rel=1e-12)
