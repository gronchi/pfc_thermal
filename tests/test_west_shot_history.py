"""Measured history projection, gap handling and exact bin selection."""
import numpy as np
import pytest
from pfc_thermal.diiid.processing import BinnedFlux
from pfc_thermal.dimes_head.west import WestSampleGeometry, prepare_west_shot_load as prepare_load


def raw_history():
    t = np.arange(100.4, 160., .2)
    raw = dict(field_time_ms=np.array([100., 160.]), B_R_phi_Z_T=np.array([[0., 2., 0.]]*2))
    for k, radius, q in (("S-6", 1.48447, 1e6), ("S-7", 1.50128, 2e6)):
        raw[k+"_time_ms"] = t.copy()
        raw[k+"_q_parallel_W_m2"] = np.full(len(t), q)
        raw[k+"_RZ"] = [radius, -1.249]
    return raw


def test_measured_load_uses_signed_field_and_radial_bracketing():
    raw = raw_history()
    edges, parallel, perpendicular, gaps = prepare_load(raw, WestSampleGeometry())
    expected = 1e6+(1.486-1.48447)/(1.50128-1.48447)*1e6
    np.testing.assert_allclose(parallel, expected)
    np.testing.assert_allclose(perpendicular, expected*np.sin(np.deg2rad(5)))
    assert edges[[0, -1]] == pytest.approx([.1, .16])
    assert gaps["S-6"]["interpolated_bin_count"] == 0
    raw["B_R_phi_Z_T"] *= -1
    assert np.all(prepare_load(raw, WestSampleGeometry())[2] == 0.)


def test_missing_probe_bins_are_recorded_and_interpolated():
    raw = raw_history()
    keep = (raw["S-6_time_ms"] < 120.) | (raw["S-6_time_ms"] >= 140.)
    raw["S-6_time_ms"] = raw["S-6_time_ms"][keep]
    raw["S-6_q_parallel_W_m2"] = raw["S-6_q_parallel_W_m2"][keep]
    edges, parallel, perpendicular, gaps = prepare_load(raw, WestSampleGeometry())
    assert gaps["S-6"]["interpolated_bin_count"] == 2
    assert np.all(np.isfinite(perpendicular))
    np.testing.assert_allclose(parallel, parallel[0])


def test_nonzero_heating_without_field_coverage_is_rejected():
    raw = raw_history()
    raw["field_time_ms"][-1] = 140.
    with pytest.raises(ValueError, match="outside EFIT"):
        prepare_load(raw, WestSampleGeometry())


def test_zero_tail_does_not_receive_interpolated_positive_heat():
    raw = raw_history()
    raw["field_time_ms"][-1] = 130.
    for k in ("S-6", "S-7"):
        t = raw[k+"_time_ms"]
        raw[k+"_q_parallel_W_m2"][t >= 130.] = 0.
    keep = (raw["S-6_time_ms"] < 130.) | (raw["S-6_time_ms"] >= 150.)
    raw["S-6_time_ms"] = raw["S-6_time_ms"][keep]
    raw["S-6_q_parallel_W_m2"] = raw["S-6_q_parallel_W_m2"][keep]
    edges, parallel, perpendicular, gaps = prepare_load(raw, WestSampleGeometry())
    assert np.all(perpendicular[edges[:-1] >= .13-1e-12] == 0.)
    assert gaps["S-6"]["zero_tail_filled_bin_count"] == 2


def test_bin_flux_uses_elapsed_time_and_retains_integrated_energy():
    flux = BinnedFlux([.1, .11, .12], [1e6, 3e6], relative=True)
    assert flux(.005) == 1e6
    assert flux(.015) == 3e6
    assert sum(flux(t)*.01 for t in (.005, .015)) == pytest.approx(40000.)
