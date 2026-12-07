"""Optional CAD round-trip, labeling, mesh and thermal conservation checks."""
from pathlib import Path
import json
import numpy as np
import pytest

pytest.importorskip("gmsh")
pytest.importorskip("meshio")

from pfc_thermal.cad import CADAssembly, CADMesh, MeshOptions, mesh_assembly
from pfc_thermal.cad.model import gmsh_session
from dataclasses import replace
from pfc_thermal.cad.thermal import CADAssemblySolver, CADPartSolver, p1_gradients
from pfc_thermal.materials import Tungsten, Graphite, Material
from pfc_thermal.dimes_head.west import (
    WestSampleGeometry,
    build_west_cad as generate_west_cad,
    require_exposed_west_inserts as require_exposed_inserts,
)
from examples.west_sample_cad.run import validate_mesh


@pytest.fixture(scope="module")
def assembly(tmp_path_factory):
    pytest.importorskip("cadquery")
    return generate_west_cad(tmp_path_factory.mktemp("cad")/"head.step")


@pytest.fixture(scope="module")
def mesh(assembly):
    return mesh_assembly(assembly, MeshOptions(sample_size_mm=1.2))


@pytest.fixture(scope="module")
def external_step(tmp_path_factory):
    """Gmsh-written, unnamed and NOT imprinted: an insert shorter than its blind cavity."""
    step = tmp_path_factory.mktemp("external")/"external.step"
    with gmsh_session() as gmsh:
        occ = gmsh.model.occ
        block = occ.addBox(-10, -10, -8, 20, 20, 8)
        occ.cut([(3, block)], [(3, occ.addBox(-3, -3, -6, 6, 6, 6))])
        occ.addBox(-3, -3, -4, 6, 6, 4)
        occ.synchronize(); gmsh.write(str(step))
    return step


def test_cad_roundtrip_preserves_exact_insert_volumes_and_side_only_contact(assembly):
    square, button = assembly.parts["square_sample"], assembly.parts["button"]
    assert square.volume_mm3 == pytest.approx(11.8*11.8*5,rel=1e-9)
    assert button.volume_mm3 == pytest.approx(77.5*np.pi,rel=1e-9)
    for part, expected in ((square,dict(heated=139.24,side_contact=236.,vacuum=139.24)),
                           (button,dict(heated=9*np.pi,side_contact=41*np.pi,vacuum=23*np.pi))):
        for kind, area in expected.items():
            assert sum(s.area_mm2 for s in part.surfaces if s.kind==kind) == pytest.approx(area,rel=1e-8)
    assert len(assembly.parts)==4
    assert button.material is Tungsten
    g=WestSampleGeometry()
    # Button center must survive the signed tilt and world floor translation, in mm.
    expected=g.to_world([[g.feature_x_mm,g.feature_y_mm,0.]])[0]
    top=next(s for s in button.surfaces if s.kind=="heated")
    np.testing.assert_allclose(top.center_mm,expected,atol=1e-7)
    # Only the holder underside is the fixed-temperature sink.
    underside=sum(s.area_mm2 for name in ("outer_head","center_head") for s in assembly.parts[name].surfaces
                  if s.kind=="fixed_temperature")
    assert underside==pytest.approx(np.pi/4*(g.outer_diameter_mm**2-g.button_body_diameter_mm**2)
                                    -g.sample_width_mm*g.sample_length_mm,rel=1e-8)


def test_step_itself_carries_part_names(assembly):
    bare=CADAssembly.from_step(assembly.step_path,manifest=False)
    assert set(bare.parts)=={"outer_head","center_head","square_sample","button"}
    assert all(part.material is None for part in bare.parts.values())
    shoulder=[s for s in bare.parts["button"].surfaces if s.neighbors==["center_head"] and s.geometry_type=="Plane"]
    assert len(shoulder)==1


def test_explicit_material_object_roundtrips_to_builtin_registry(assembly,tmp_path):
    copy=CADAssembly.from_step(assembly.step_path)
    copy.parts["button"].assign_material(Tungsten)
    copy.parts["square_sample"].assign_material("W")
    path=tmp_path/"mapping.json";copy.save_manifest(path)
    restored=CADAssembly.from_step(assembly.step_path,manifest=path)
    for name in ("button","square_sample"):
        assert restored.parts[name].material is Tungsten
        assert restored.parts[name].material_name=="tungsten"


def test_custom_material_requires_explicit_python_reassignment(assembly,tmp_path):
    copy=CADAssembly.from_step(assembly.step_path)
    custom=Material("my_tungsten",19000.,100.,140.)
    copy.parts["button"].assign_material(custom)
    path=tmp_path/"custom.json";copy.save_manifest(path)
    restored=CADAssembly.from_step(assembly.step_path,manifest=path)
    with pytest.raises(ValueError,match="Missing material"):
        restored.validate()
    restored.parts["button"].assign_material(custom)
    restored.validate()


def test_custom_material_named_like_library_entry_is_not_substituted(assembly,tmp_path):
    copy=CADAssembly.from_step(assembly.step_path)
    copy.parts["button"].assign_material(Material("tungsten",19000.,100.,140.))
    path=tmp_path/"shadowed.json";copy.save_manifest(path)
    restored=CADAssembly.from_step(assembly.step_path,manifest=path)
    assert restored.parts["button"].material is None
    # Saving again before reassignment must keep the custom marker.
    restored.save_manifest(path)
    assert CADAssembly.from_step(assembly.step_path,manifest=path).parts["button"].material is None


def test_unassigned_external_cad_does_not_guess_material_or_boundary(assembly,tmp_path):
    unknown=CADAssembly.from_step(assembly.step_path,manifest=tmp_path/"absent.json")
    with pytest.raises(ValueError,match="Missing material"):
        unknown.validate()
    for part in unknown.parts.values():
        part.assign_material(Tungsten)
    with pytest.raises(ValueError,match="Unassigned boundary"):
        unknown.validate()
    assert next(iter(unknown.parts.values())).set_boundary(lambda face:True,"vacuum")>0


def test_changed_step_is_rejected_instead_of_silently_reusing_tags(assembly,tmp_path):
    step=tmp_path/"changed.step";step.write_bytes(assembly.step_path.read_bytes()+b"\n")
    manifest=tmp_path/"changed.json";manifest.write_bytes(assembly.step_path.with_suffix(".json").read_bytes())
    with pytest.raises(ValueError,match="STEP changed"):
        CADAssembly.from_step(step)


def test_external_touching_step_is_imprinted_before_assignment(external_step,tmp_path):
    parts=CADAssembly.from_step(external_step).parts
    block,insert=sorted(parts.values(),key=lambda p:-p.volume_mm3)
    # Inspected faces are the imprinted faces: the cavity wall is split at the insert.
    shared=[s for s in block.surfaces if s.neighbors==[insert.name]]
    assert len(shared)==4
    assert sum(s.area_mm2 for s in shared)==pytest.approx(4*6*4,rel=1e-9)
    assembly=CADAssembly(external_step,parts)
    block.assign_material(Graphite);insert.assign_material(Tungsten)
    for part in (block,insert):
        part.set_boundary(lambda s:True,"vacuum")
        part.set_boundary(lambda s:bool(s.neighbors),"side_contact")
    insert.set_boundary(lambda s:abs(s.center_mm[2])<1e-6,"heated")
    assembly.save_manifest(tmp_path/"external.json")
    meshed=mesh_assembly(assembly,MeshOptions(sample_size_mm=1.,head_size_mm=2.))
    solver=CADPartSolver(meshed,insert.name)
    assert solver.areas["side_contact"].sum()==pytest.approx(96e-6,rel=1e-9)
    assert solver.solve(1e6,duration=.02,dt=.01).surface_max[-1]>300.
    restored=CADAssembly.from_step(external_step,manifest=tmp_path/"external.json")
    assert {s.kind for s in restored.parts[insert.name].surfaces}=={"heated","side_contact","vacuum"}


def test_mesh_volume_quality_and_exported_labels(mesh,tmp_path):
    report=validate_mesh(mesh,WestSampleGeometry())
    assert abs(report["square_sample"]["mesh_volume_error_percent"])<1e-7
    assert abs(report["button"]["mesh_volume_error_percent"])<3.
    assert mesh.quality["metric"]=="minSICN"
    assert mesh.quality["minimum"]>0
    mesh.write(tmp_path/"assembly.vtu")
    import meshio
    exported=meshio.read(tmp_path/"assembly.vtu")
    assert set(np.unique(exported.cell_data["part_id"][0]))=={1,2,3,4}
    assert len(exported.cells)>1
    # Contact faces must be matching triangles on both solids, not nearest-neighbor guesses.
    w={tuple(sorted(f)) for f in mesh.triangles[("button","side_contact")]}
    graphite={tuple(sorted(f)) for f in mesh.triangles[("center_head","side_contact")]}
    assert w<=graphite


def test_vtu_labels_roundtrip_without_gmsh(mesh,tmp_path):
    mesh.write(tmp_path/"assembly.vtu")
    labels=json.loads((tmp_path/"assembly.labels.json").read_text())
    assert labels["part_names"]==mesh.part_names
    restored=CADMesh.read(tmp_path/"assembly.vtu")
    assert restored.part_names==mesh.part_names
    np.testing.assert_allclose(restored.points_mm,mesh.points_mm)
    np.testing.assert_array_equal(restored.tetrahedra,mesh.tetrahedra)
    np.testing.assert_array_equal(restored.part_ids,mesh.part_ids)
    assert set(restored.triangles)==set(mesh.triangles)
    for key,faces in mesh.triangles.items():
        np.testing.assert_array_equal(restored.triangles[key],faces)


def test_p1_gradients_and_stiffness_are_exact_for_linear_fields(mesh):
    points=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    volumes,gradients=p1_gradients(points,np.array([[0,1,2,3]]))
    assert volumes[0]==pytest.approx(1/6)
    np.testing.assert_allclose(gradients[0],[[-1.,-1.,-1.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    solver=CADPartSolver(mesh,"button")
    linear=solver.points@np.array([2e3,-1e3,5e2])+400.
    boundary=np.unique(np.concatenate([faces.ravel() for faces in solver.faces.values()]))
    interior=np.setdiff1d(np.arange(len(solver.points)),boundary)
    assert len(interior)>0
    flux=solver._stiffness(np.full(len(solver.points),300.))@linear
    assert np.max(abs(flux[interior]))<1e-9*np.max(abs(flux))


def test_lumped_measures_match_exact_cad(mesh,assembly):
    exact=CADPartSolver(mesh,"button")
    raw=CADPartSolver(mesh,"button",exact_measures=False)
    part=assembly.parts["button"]
    assert exact.node_volume.sum()==pytest.approx(part.volume_mm3*1e-9,rel=1e-12)
    for kind in exact.areas:
        cad=sum(s.area_mm2 for s in part.surfaces if s.kind==kind)*1e-6
        assert exact.areas[kind].sum()==pytest.approx(cad,rel=1e-12)
        # Inscribed straight facets under-represent the curved CAD.
        assert raw.areas[kind].sum()<cad
    assert raw.measure_scale=={}
    assert 1<exact.measure_scale["heated"]<1.05
    square=CADPartSolver(mesh,"square_sample")
    assert all(abs(scale-1)<1e-9 for scale in square.measure_scale.values())


def test_fem_equilibrium_and_energy_balance(mesh):
    solver=CADPartSolver(mesh,"button")
    equilibrium=solver.solve(0.,duration=.02,dt=.01)
    np.testing.assert_allclose(equilibrium.temperature,300.,atol=1e-9)
    result=solver.solve(1e6,duration=.02,dt=.01)
    assert result.energy_in[-1]==pytest.approx(1e6*solver.areas["heated"].sum()*.02)
    assert abs(result.balance_error_J[-1])<1e-7
    assert result.surface_max[-1]>300.
    # A constant temperature has no spurious internal conduction.
    np.testing.assert_allclose(solver._stiffness(np.full(len(solver.points),300.))@np.ones(len(solver.points)),0.,atol=1e-10)


def test_iterative_linear_solve_matches_direct_solve(mesh,monkeypatch):
    from scipy.sparse.linalg import spsolve
    solver=CADPartSolver(mesh,"square_sample")
    iterative=solver.solve(1e8,duration=.05,dt=.01)
    monkeypatch.setattr(solver,"_linear_solve",lambda matrix,rhs,guess:spsolve(matrix.tocsc(),rhs))
    direct=solver.solve(1e8,duration=.05,dt=.01)
    assert iterative.surface_max[-1]>1000.
    np.testing.assert_allclose(iterative.temperature,direct.temperature,rtol=0.,atol=1e-7)


def test_fem_contact_is_side_only_and_cools_the_insert(mesh):
    contact=CADPartSolver(mesh,"button",h_side=750.)
    free=CADPartSolver(mesh,"button",h_side=0.)
    warm=contact.solve(1e6,duration=.02,dt=.01)
    uncooled=free.solve(1e6,duration=.02,dt=.01)
    assert warm.surface_max[-1]<uncooled.surface_max[-1]
    assert contact.areas["vacuum"].sum()*1e6>65.
    with pytest.raises(NotImplementedError,match="cannot solve"):
        CADPartSolver(mesh,"outer_head")


def test_bad_mesh_settings_are_rejected():
    for params in (dict(sample_size_mm=0),dict(sample_size_mm=10.),dict(head_size_mm=float("nan")),dict(threads=0)):
        with pytest.raises(ValueError):
            MeshOptions(**params)


def test_uniform_load_benchmark_requires_both_inserts_exposed(monkeypatch):
    g=WestSampleGeometry()
    require_exposed_inserts(g)
    # Pretend the tile plane is high enough to shadow only the button side of the head.
    monkeypatch.setattr(WestSampleGeometry,"above_surrounding_tiles",
                        staticmethod(lambda world:np.asarray(world)[...,0]<g.feature_x_mm-1.))
    with pytest.raises(ValueError,match="exposed button"):
        require_exposed_inserts(g)


def test_solid_backend_rejects_phase_change_initial_state(mesh):
    with pytest.raises(ValueError,match="phase change"):
        CADPartSolver(mesh,"button").solve(0.,T_initial=4000.,duration=.01)


@pytest.fixture(scope="module")
def coupled(mesh):
    return CADAssemblySolver(mesh)


def test_coupled_head_topology_and_conservation(coupled):
    entries=sum(len(nodes) for nodes in coupled.part_nodes.values())
    # Bonded graphite parts share unknowns; contact/vacuum interfaces keep two sides.
    assert coupled.n_dofs<entries
    assert len(coupled.pair_a)>0 and np.all(coupled.pair_a!=coupled.pair_b)
    assert coupled.fixed.sum()>0
    assert all(abs(scale-1)<.05 for scale in coupled.measure_scale.values())
    equilibrium=coupled.solve(0.,duration=.02,dt=.01)
    np.testing.assert_allclose(equilibrium.temperature,300.,atol=1e-9)
    heated=coupled.solve(1e7,duration=.3,dt=.01)
    assert np.all(heated.temperature[:,coupled.fixed]==300.)
    assert heated.energy_in[-1]==pytest.approx(1e7*coupled.heated_area.sum()*.3)
    assert abs(heated.balance_error_J[-1])<1e-6*heated.energy_in[-1]
    assert heated.energy_fixed[-1]>0
    assert heated.part_max["center_head"][-1]>300.


def test_coupled_head_reduces_to_prescribed_graphite_when_graphite_cannot_heat(mesh):
    # A graphite with enormous heat capacity stays at 300 K; the square insert then
    # sees exactly the reservoir model of CADPartSolver (flat faces, same laws).
    reservoir=Material("graphite_reservoir",1.8e9,100.,700.,emissivity=.85,melting_point=3800.)
    parts={name:replace(part,material=reservoir if name.endswith("head") else part.material)
           for name,part in mesh.assembly.parts.items()}
    frozen=replace(mesh,assembly=CADAssembly(mesh.assembly.step_path,parts))
    coupled=CADAssemblySolver(frozen).solve(5e7,duration=.1,dt=.01)
    prescribed=CADPartSolver(mesh,"square_sample").solve(5e7,duration=.1,dt=.01)
    assert prescribed.surface_max[-1]>1000.
    assert max(coupled.part_max["center_head"].max(),coupled.part_max["outer_head"].max())<300.1
    np.testing.assert_allclose(coupled.surface_max["square_sample"],prescribed.surface_max,atol=2e-3)


def test_coupled_interface_needs_matching_laws(external_step):
    parts=CADAssembly.from_step(external_step,manifest=False).parts
    block,insert=sorted(parts.values(),key=lambda p:-p.volume_mm3)
    for part in (block,insert):
        part.assign_material(Tungsten)
        part.set_boundary(lambda s:True,"vacuum")
    insert.set_boundary(lambda s:abs(s.center_mm[2])<1e-6,"heated")
    insert.set_boundary(lambda s:bool(s.neighbors),"side_contact")
    meshed=mesh_assembly(CADAssembly(external_step,parts),MeshOptions(sample_size_mm=1.,head_size_mm=2.))
    with pytest.raises(ValueError,match="same law on both sides"):
        CADAssemblySolver(meshed)
