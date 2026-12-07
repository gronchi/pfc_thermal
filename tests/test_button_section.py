"""Section geometry matches the stepped solid and caps the ramp at its junction."""
import argparse
import json
from dataclasses import asdict
import numpy as np
import pytest
from pfc_thermal import DiMESHeadGeometry, button_section_vertices
from pfc_thermal.dimes_head.cli import add_geometry_arguments, geometry_from_args


def test_section_has_correct_step_and_cap():
    g = DiMESHeadGeometry()
    outline = button_section_vertices(g)
    assert np.max(outline[:, 1]) == pytest.approx(.00119)
    assert np.min(outline[:, 1]) == pytest.approx(-.006)
    assert np.max(abs(outline[:, 0])) == pytest.approx(.004)
    assert np.any(np.all(np.isclose(outline, [.004, -.0015]), axis=1))
    junction = outline[1]
    assert junction[0] == pytest.approx(-.003+.00119/np.tan(np.radians(15)))
    assert junction[1] == pytest.approx(.00119)


def test_uncapped_and_flush_sections():
    g = DiMESHeadGeometry(tilt_deg=5., protrusion_mm=3.0, sample_diameter_mm=5.0)
    outline = button_section_vertices(g)
    assert outline[:, 1].max() == pytest.approx(.005*np.tan(np.radians(5)))
    assert len(outline) == 8
    flat = button_section_vertices(DiMESHeadGeometry(protrusion_mm=0.0))
    assert flat[:, 1].max() == 0.


def test_shared_cli_loads_geometry_and_overrides(tmp_path):
    saved = DiMESHeadGeometry(sample_diameter_mm=5.0, tilt_deg=12.)
    path = tmp_path/"geometry.json"
    path.write_text(json.dumps(asdict(saved)))
    parser = argparse.ArgumentParser()
    add_geometry_arguments(parser)
    args = parser.parse_args(["--geometry-json", str(path), "--tilt-deg", "20", "--sample-depth-mm", "7"])
    g = geometry_from_args(args)
    assert g.sample_diameter == .005
    assert g.tilt_deg == 20.
    assert g.sample_depth == .007
    assert g.sample_body_depth == pytest.approx(.0055)
