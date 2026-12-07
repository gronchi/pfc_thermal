"""Shared CAD, contact topology, flux and OpenFOAM runner checks."""
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from pfc_thermal import DiMESHeadGeometry, DiMESHeadSolver
from pfc_thermal.dimes_head.openfoam import FoamButtonSettings, generate_button_case, face_metrics, perpendicular_patch_flux
from pfc_thermal.dimes_head.openfoam_mesh import mesh_topology


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    pytest.importorskip("gmsh")
    g = DiMESHeadGeometry(head_diameter_mm=14.0, head_depth_mm=8.0)
    settings = FoamButtonSettings(end_time=.01, pulse_time=.005, h_side=0.,
                                   G_ta=.01, G_ceramic=.02, G_thermocouple=.001)
    case = tmp_path_factory.mktemp("foam_button")/"case"
    summary = generate_button_case(case, g, settings, sample_size=.001, holder_size=.002)
    with np.load(case/"mesh_arrays.npz") as data:
        points, cells, material = data["points"], data["cells"], data["material"]
    internal, patches, centers, volumes = mesh_topology(points, cells, material, g)
    return case,g,settings,summary,points,cells,material,internal,patches,centers,volumes


def test_cad_volume_and_conformal_contacts(generated):
    case,g,s,summary,points,cells,material,internal,patches,centers,volumes = generated
    assert summary["sample_volume_m3"] == pytest.approx(g.sample_volume, rel=.02)
    assert volumes.min() > 0
    assert set(np.unique(material)) == {0,1}
    for part in ("side", "lip"):
        left, right = patches[f"{part}_tungsten"], patches[f"{part}_graphite"]
        assert {tuple(sorted(f)) for f,_ in left} == {tuple(sorted(f)) for f,_ in right}
        c1,n1,a1 = face_metrics(points,left)
        c2,n2,a2 = face_metrics(points,right)
        # Match face centers before comparing orientation/area.
        from scipy.spatial import cKDTree
        distance,idx = cKDTree(c2).query(c1)
        assert distance.max() < 1e-12
        np.testing.assert_allclose(n1, -n2[idx], atol=1e-10)
        np.testing.assert_allclose(a1, a2[idx], atol=1e-15)
    assert summary["patches"]["lip_tungsten"]["area_m2"] == pytest.approx(g.lip_contact_area, rel=.03)
    rear = np.asarray([f for f,_ in patches["rear_tungsten"]])
    np.testing.assert_allclose(points[rear,2], -g.sample_depth)
    assert all(material[c] == 0 for _,c in patches["rear_tungsten"])
    assert "pocketBottom_graphite" not in patches


def test_flux_shadow_and_support_boundaries(generated):
    case,g,s,summary,points,_,_,_,patches,_,_ = generated
    for name in ("top_graphite", "top_tungsten"):
        centers,normals,area = face_metrics(points,patches[name])
        flux = perpendicular_patch_flux(g,s,centers,normals,name)
        assert flux.max() > 0
        if name == "top_graphite":
            assert np.any(flux == 0)
    field = (case/"0/T").read_text()
    side_block = field.split("side_tungsten\n{")[1].split("}")[0]
    assert "zeroGradient" in side_block
    assert "turbulentTemperatureRadCoupledMixed" in field
    assert "time() <= 0.005" in field
    assert "readFields" in (case/"system/controlDict").read_text()
    # Effective rear h is total G / actual mesh area, not a graphite contact.
    rear_h = .031/summary["patches"]["rear_tungsten"]["area_m2"]
    assert f"{rear_h:.16g}*(T-300)" in field
    with pytest.raises(FileExistsError):
        generate_button_case(case,g,s)


def test_settings_validation_and_matched_python_properties():
    with pytest.raises(ValueError):
        FoamButtonSettings(end_time=.011)
    with pytest.raises(ValueError):
        FoamButtonSettings(h_side=-1.)
    settings = FoamButtonSettings()
    w,c = settings.materials()
    g = DiMESHeadGeometry(head_diameter_mm=14.0,head_depth_mm=8.0)
    s = DiMESHeadSolver(g,spacing_mm=1.0,dz_mm=1.0,sample_material=w,holder_material=c)
    values = s._property("cp", np.full(len(s.volumes),500.))
    np.testing.assert_array_equal(values[s.is_sample], settings.sample_cp)
    np.testing.assert_array_equal(values[~s.is_sample], settings.holder_cp)


def test_runner_stops_on_zero_exit_with_failed_mesh_report(tmp_path,monkeypatch):
    from pfc_thermal.dimes_head import openfoam_run as runner
    binary = tmp_path/"bin"
    case = tmp_path/"case"
    binary.mkdir()
    case.mkdir()
    suffix = ".exe" if os.name == "nt" else ""
    for command in ("checkMesh", "solidFoam"):
        (binary/(command+suffix)).touch()
    monkeypatch.setattr(runner,"openfoam_environment",lambda _: (binary,{}))
    called = []
    def fake_run(command,**kwargs):
        called.append(command)
        kwargs["stdout"].write(b"Failed 2 mesh checks.\n")
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(runner.subprocess,"run",fake_run)
    with pytest.raises(RuntimeError,match="Failed 2 mesh checks"):
        runner.run_openfoam_case(case,strict_mesh=True)
    assert len(called) == 1
    assert "-allGeometry" in called[0]
    assert (case/"log.checkMesh.strict").exists()
