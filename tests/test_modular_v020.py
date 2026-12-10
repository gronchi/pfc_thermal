"""Tests for the v0.2.0 modular architecture (SampleSpec, StructuredMesh, SampleSimulation, PFCSimulation, ConvectiveCooling)."""
import numpy as np
import pytest

import pfc_thermal
from pfc_thermal import (
    BoundaryConditions,
    ConvectiveCooling,
    DiMESHeadGeometry,
    PFCSimulation,
    PlasmaHeatSource,
    SampleGeometry,
    SampleSimulation,
    SampleSpec,
    StructuredMesh,
    Tungsten,
)


def test_version_at_least_0_2_0():
    parts = tuple(int(p) for p in pfc_thermal.__version__.split(".")[:3])
    assert parts >= (0, 2, 0)


def test_sample_spec_and_structured_mesh_match_sample_geometry():
    for cross_section in ("circular", "square"):
        spec = SampleSpec(
            cross_section=cross_section,
            diameter_mm=25.4,
            width_mm=20.0 if cross_section == "square" else None,
            length_mm=15.0 if cross_section == "square" else None,
            thickness_mm=5.0,
            toroidal_tilt_deg=5.0,
            bevel_type="uniform",
        )
        mesh = spec.mesh(nx=11, ny=9, nz=5)
        legacy = SampleGeometry(
            cross_section=cross_section,
            diameter_mm=25.4,
            width_mm=20.0 if cross_section == "square" else None,
            length_mm=15.0 if cross_section == "square" else None,
            thickness_mm=5.0,
            toroidal_tilt_deg=5.0,
            bevel_type="uniform",
            nx=11,
            ny=9,
            nz=5,
        )
        assert isinstance(mesh, StructuredMesh)
        assert isinstance(legacy, StructuredMesh)
        np.testing.assert_allclose(mesh.cell_area, legacy.cell_area)
        np.testing.assert_allclose(mesh.cell_volumes, legacy.cell_volumes)
        np.testing.assert_allclose(mesh.centroid_x, legacy.centroid_x)
        np.testing.assert_allclose(mesh.centroid_y, legacy.centroid_y)
        assert mesh.top_area == pytest.approx(legacy.top_area)


def test_sample_simulation_composed_matches_flat_kwargs():
    spec = SampleSpec(cross_section="square", width_mm=20.0, length_mm=20.0, thickness_mm=5.0, bevel_type="flat")
    mesh = StructuredMesh.from_sample(spec, nx=5, ny=5, nz=4)
    bc = BoundaryConditions(T_vessel=300.0, T_graphite=300.0, h_contact_side=250.0, h_contact_bottom=250.0)
    src = PlasmaHeatSource(q_parallel=20e6, alpha_B_deg=3.0)

    sim_composed = SampleSimulation(geometry=spec, mesh=mesh, material=Tungsten, boundary=bc, plasma_source=src)
    sim_flat = PFCSimulation(
        material="tungsten",
        cross_section="square",
        width_mm=20.0,
        length_mm=20.0,
        thickness_mm=5.0,
        bevel_type="flat",
        nx=5,
        ny=5,
        nz=4,
        q_parallel=20e6,
        alpha_B_deg=3.0,
        h_contact=250.0,
        T_vessel=300.0,
        T_graphite=300.0,
    )

    r1 = sim_composed.run(duration=0.04, dt=0.02, T_initial=300.0)
    r2 = sim_flat.run(t_total=0.04, dt=0.02, T_initial=300.0)
    np.testing.assert_allclose(r1.T_max_surface, r2.T_max_surface, rtol=1e-12)
    assert r1.max_energy_residual < 1e-6

    # Also check 1D duration alias
    r1d = sim_composed.run_1d(duration=0.04, dt=0.02, nz=8, T_initial=300.0)
    assert r1d.time[-1] == pytest.approx(0.04)
    assert r1d.max_energy_residual < 1e-6


def test_agnostic_pfc_simulation_with_dimes_head_materials_and_axisymmetric():
    from pfc_thermal.dimes_head import SteppedButtonSolver, WestSampleGeometry

    # Multi-material DiMES head via PFCSimulation
    head_geo = DiMESHeadGeometry(tilt_deg=0.0)
    sim_head = PFCSimulation(
        geometry=head_geo,
        materials={"sample": "tungsten", "head": "graphite"},
        spacing_mm=3.0,
        dz_mm=2.0,
    )
    res_head = sim_head.run(duration=0.04, dt=0.02, q_parallel=20e6, alpha_deg=2.0)
    assert res_head.peak_temperature > 300.0
    assert res_head.max_energy_residual < 1e-6
    assert set(res_head.part_max) == {"sample", "holder"}

    # Pre-built SteppedButtonSolver via PFCSimulation(solver=...)
    btn_solver = SteppedButtonSolver(WestSampleGeometry(), dr_mm=0.5, dz_mm=0.5)
    sim_btn = PFCSimulation(solver=btn_solver)
    res_btn = sim_btn.run(duration=0.04, dt=0.02, q_perp=5e6, T_initial=300.0)
    assert res_btn.peak_temperature > 300.0
    assert res_btn.max_energy_residual < 1e-6


def test_cad_convective_cooling_energy_balance_and_steady_state(tmp_path):
    pytest.importorskip("gmsh")
    pytest.importorskip("meshio")
    from pfc_thermal.cad import CADAssembly, MeshOptions, mesh_assembly
    from pfc_thermal.cad.builders import _write_gmsh_step_with_names
    from pfc_thermal.cad.model import gmsh_session
    from pfc_thermal.materials import Material

    # Build a simple 10x10x5 mm constant-property slab (k=100, rho=1000, cp=500, eps=0)
    slab_mat = Material(
        name="TestSlab",
        density=1000.0,
        thermal_conductivity=100.0,
        specific_heat=500.0,
        emissivity=0.0,
        melting_point=5000.0,
    )
    step_path = tmp_path / "slab.step"
    with gmsh_session() as gmsh:
        gmsh.model.add("slab")
        box = gmsh.model.occ.addBox(0.0, 0.0, 0.0, 10.0, 10.0, 5.0)
        _write_gmsh_step_with_names(gmsh, [("tile", box)], step_path, assembly_name="slab")

    assy = CADAssembly.from_step(step_path, manifest=False)
    part = assy.parts["tile"]
    part.assign_material(slab_mat)
    for s in part.surfaces:
        if np.isclose(s.center_mm[2], 5.0, atol=1e-3):
            s.kind = "heated"
        elif np.isclose(s.center_mm[2], 0.0, atol=1e-3):
            s.kind = "convective"
        else:
            s.kind = "vacuum"
    assy.auto_name_surfaces()
    assy.save_manifest()

    mesh = mesh_assembly(assy, MeshOptions(sample_size_mm=2.5, head_size_mm=2.5, threads=1))
    # Reloaded manifest uses custom material name; re-assign slab_mat
    mesh.assembly.parts["tile"].assign_material(slab_mat)

    h_cool = 2.0e4  # W/(m^2 K)
    T_cool = 320.0  # K
    q_in = 1.0e6    # W/m^2
    cooling = ConvectiveCooling(h_coolant=h_cool, T_coolant=T_cool)

    sim = PFCSimulation(mesh=mesh, convective_cooling=cooling, T_vessel=300.0, T_fixed=300.0)
    res = sim.run(duration=3.0, dt=0.1, q_perp=q_in, T_initial=T_cool)

    # Analytical 1D steady state: T_bottom = T_cool + q/h = 370 K; T_top = T_bottom + q*L/k = 420 K
    T_top_expected = T_cool + q_in / h_cool + q_in * 0.005 / 100.0
    assert res.peak_temperature == pytest.approx(T_top_expected, rel=1e-3)
    assert res.max_energy_residual < 1e-6


def test_audit_fixes_materials_validation_and_convective_shared_fixed_edge(tmp_path):
    # 1. PFCSimulation(solver=...) rejects extra kwargs instead of silently ignoring them
    from pfc_thermal.dimes_head import SteppedButtonSolver, WestSampleGeometry
    btn_solver = SteppedButtonSolver(WestSampleGeometry(), dr_mm=1.0, dz_mm=1.0)
    with pytest.raises(TypeError, match="does not accept extra"):
        PFCSimulation(solver=btn_solver, material="tungsten")

    # 2. PFCSimulation(solver=...) rejects ambiguous positional args on .run()
    sim_btn = PFCSimulation(solver=btn_solver)
    with pytest.raises(TypeError, match="keywords"):
        sim_btn.run(0.02, 0.01)

    # 3. Unknown DiMESHeadSolver material key raises ValueError instead of silent fallback
    with pytest.raises(ValueError, match="Unknown DiMESHeadSolver material keys"):
        PFCSimulation(
            geometry=DiMESHeadGeometry(tilt_deg=0.0),
            materials={"button": "tungsten", "head": "graphite"},
            spacing_mm=3.0,
            dz_mm=2.0,
        )

    # 4. ConvectiveCooling on CADMesh with materials= override + shared convective/fixed edge
    pytest.importorskip("gmsh")
    pytest.importorskip("meshio")
    from pfc_thermal.cad import CADAssembly, MeshOptions, mesh_assembly
    from pfc_thermal.cad.builders import _write_gmsh_step_with_names
    from pfc_thermal.cad.model import gmsh_session

    step_path = tmp_path / "edge_slab.step"
    with gmsh_session() as gmsh:
        gmsh.model.add("edge_slab")
        box = gmsh.model.occ.addBox(0.0, 0.0, 0.0, 10.0, 10.0, 5.0)
        _write_gmsh_step_with_names(gmsh, [("tile", box)], step_path, assembly_name="edge_slab")

    assy = CADAssembly.from_step(step_path, manifest=False)
    part = assy.parts["tile"]
    part.assign_material("graphite")
    for s in part.surfaces:
        if np.isclose(s.center_mm[2], 5.0, atol=1e-3):
            s.kind = "heated"
        elif np.isclose(s.center_mm[2], 0.0, atol=1e-3):
            s.kind = "convective"
        elif np.isclose(s.center_mm[0], 0.0, atol=1e-3):
            s.kind = "fixed_temperature"  # shares an edge with the convective bottom face!
        else:
            s.kind = "vacuum"
    assy.auto_name_surfaces()
    assy.save_manifest()
    mesh = mesh_assembly(assy, MeshOptions(sample_size_mm=3.0, head_size_mm=3.0, threads=1))

    # Callable h(T_wall, t) that asserts it is only evaluated on convective nodes (never high-T top nodes)
    def checked_htc(T_wall, t):
        assert len(T_wall) < len(mesh.points_mm)
        return np.full_like(T_wall, 1.5e4)

    sim = PFCSimulation(
        mesh=mesh,
        materials={"tile": "tungsten"},
        convective_cooling=ConvectiveCooling(h_coolant=checked_htc, T_coolant=320.0),
        T_fixed=350.0,
    )
    assert sim.solver.materials[0].name == Tungsten.name
    # Caller's CADMesh must NOT be mutated by materials= override
    assert mesh.assembly.parts["tile"].material.name == "Graphite"
    res = sim.run(duration=0.1, dt=0.05, q_perp=2e6, T_initial=350.0)
    assert res.max_energy_residual < 1e-6


def test_pfc_simulation_setattr_forwarding_and_v010_pickle_compat():
    import pickle
    from pfc_thermal import Graphite

    # 1. Attribute assignment forwards to _delegate and changes run()
    sim = PFCSimulation(
        material="tungsten",
        cross_section="square",
        width_mm=20.0,
        length_mm=20.0,
        thickness_mm=5.0,
        bevel_type="flat",
        nx=4,
        ny=4,
        nz=3,
        q_parallel=20e6,
        alpha_B_deg=3.0,
    )
    r_w = sim.run(duration=0.04, dt=0.02, T_initial=300.0)
    sim.material = Graphite
    assert sim.material.name == "Graphite"
    assert sim._delegate.material.name == "Graphite"
    r_g = sim.run(duration=0.04, dt=0.02, T_initial=300.0)
    assert r_g.peak_temperature != pytest.approx(r_w.peak_temperature)

    # 2. v0.1.0 flat PFCSimulation state restores cleanly into SampleSimulation delegate
    v010_state = dict(sim._delegate.__dict__)
    restored = PFCSimulation.__new__(PFCSimulation)
    restored.__setstate__(v010_state)
    assert restored._delegate is not None
    assert restored.material.name == "Graphite"
    assert restored.last_result is not None
    assert "Graphite" in restored.summary()

    # 3. Conflicting geometry + mesh raises ValueError; ignored flat kwargs warn
    spec1 = SampleSpec(width_mm=20.0, length_mm=20.0, cross_section="square")
    spec2 = SampleSpec(width_mm=30.0, length_mm=30.0, cross_section="square")
    mesh1 = spec1.mesh(nx=4, ny=4, nz=3)
    with pytest.raises(ValueError, match="Conflicting geometry and mesh"):
        SampleSimulation(geometry=spec2, mesh=mesh1, q_parallel=1e6)
    with pytest.warns(UserWarning, match="nx/ny/nz are ignored"):
        SampleSimulation(mesh=mesh1, nx=10, q_parallel=1e6)
    with pytest.warns(UserWarning, match="Flat boundary kwargs"):
        SampleSimulation(mesh=mesh1, boundary=BoundaryConditions(), h_contact=100.0, q_parallel=1e6)
    with pytest.warns(UserWarning, match="T_vessel, T_graphite, emissivity_graphite, vapor_shielding"):
        SampleSimulation(
            mesh=mesh1,
            boundary=BoundaryConditions(),
            T_vessel=400.0,
            T_graphite=450.0,
            emissivity_graphite=0.7,
            vapor_shielding="sigmoid",
            q_parallel=1e6,
        )

    # 4. HeadResult tracks per-step holder_peak_history even with coarse snapshot_interval
    head_sim = PFCSimulation(
        geometry=DiMESHeadGeometry(tilt_deg=0.0),
        materials={"sample": "tungsten", "head": "graphite"},
        spacing_mm=3.0,
        dz_mm=2.0,
    )
    # Pulse on during first step, off afterwards; coarse snapshot_interval only saves t=0 and t=0.06
    head_res = head_sim.run(
        duration=0.06,
        dt=0.02,
        q_parallel=lambda t: 80e6 if t < 0.02 else 0.0,
        alpha_deg=2.0,
        snapshot_interval=0.06,
    )
    assert len(head_res.holder_peak_history) == len(head_res.time) == 4
    assert len(head_res.temperatures) == 2
    assert head_res.holder_peak_history.max() > head_res.temperatures[:, ~head_res.solver.is_sample].max()
    assert head_res.peak_temperature == pytest.approx(
        max(head_res.sample_peak.max(), head_res.holder_peak.max())
    )

    # 5. Private alias _build_west_step_gmsh remains importable from west shim
    from pfc_thermal.dimes_head.west import _build_west_step_gmsh
    assert callable(_build_west_step_gmsh)
