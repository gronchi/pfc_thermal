"""Unit conversion and validation for measured time-series input."""

from io import StringIO
import numpy as np
import pytest
from pfc_thermal import load_langmuir_time_series, load_spatiotemporal_profile


def test_current_csv_requires_area_including_legacy_column_override():
    content = "time,Te,Isat\n0,10,0.01\n1,10,0.01\n"
    for kwargs in ({}, {"jsat_col": "Isat"}, {"isat_col": "Isat"}):
        with pytest.raises(ValueError, match="probe_area_m2"):
            load_langmuir_time_series(StringIO(content), jsat_convention="floor_normal", **kwargs)
        p = load_langmuir_time_series(StringIO(content), probe_area_m2=1e-6,
                                      jsat_convention="floor_normal", **kwargs)
        assert p.get_q_parallel(.5)*np.sin(np.radians(2)) == pytest.approx(7e5)
    density = load_langmuir_time_series(StringIO("time,Te,Jsat\n0,10,10000\n1,10,10000\n"),
                                        jsat_convention="floor_normal")
    assert density.get_q_parallel(.5) == pytest.approx(p.get_q_parallel(.5))


def test_invalid_csv_time_order_is_rejected():
    with pytest.raises(ValueError, match="increasing"):
        load_langmuir_time_series(StringIO("time,q_parallel\n1,100\n0,100\n"))


def test_explicit_total_current_overrides_detected_density():
    source = load_langmuir_time_series(
        StringIO("time,Te,Jsat,Isat\n0,10,1,0.01\n1,10,1,0.01\n"),
        isat_col="isat", probe_area_m2=1e-6, jsat_convention="parallel",
    )
    assert source.get_q_parallel(.5) == pytest.approx(7e5)


def test_jsat_convention_is_explicit_and_changes_projection():
    content = "time,Te,Jsat\n0,10,10000\n1,10,10000\n"
    with pytest.warns(UserWarning, match="jsat_convention"):
        normal = load_langmuir_time_series(StringIO(content))
    parallel = load_langmuir_time_series(StringIO(content), jsat_convention="parallel")
    assert parallel.get_q_parallel(.5) == pytest.approx(7e5)
    assert normal.get_q_parallel(.5) == pytest.approx(7e5/np.sin(np.radians(2.)))


def test_unit_suffixed_columns_and_grazing_angle_series_are_converted():
    content = ("time_ms,q_parallel_MW_m2,alpha_B_deg\n"
               "0,10,1.0\n500,20,2.0\n1000,30,3.0\n")
    p = load_langmuir_time_series(StringIO(content))
    np.testing.assert_allclose(p.time_array, [0., .5, 1.])
    assert p.get_q_parallel(.5) == pytest.approx(2e7)
    assert p.get_alpha_B(.25) == pytest.approx(1.5)
    assert p.calculate_surface_heat_flux(.5, 5.) == pytest.approx(2e7*np.sin(np.radians(7.)))
    jsat = load_langmuir_time_series(
        StringIO("time_s,Te_eV,Jsat_A_cm2\n0,20,10\n1,20,10\n"), jsat_convention="parallel")
    assert jsat.get_q_parallel(.5) == pytest.approx(7*20*1e5)


def test_spatiotemporal_profile_csv_is_normalized_at_reference():
    content = "time_s,x_m=-0.01,x_m=0.0,x_m=0.01\n0,1,2,4\n1,0,0,0\n"
    prof = load_spatiotemporal_profile(StringIO(content))
    np.testing.assert_allclose(prof.evaluate_at(np.array([-.01, 0., .01]), t=0.), [.5, 1., 2.])
    # Reference flux vanishes at t=1: the factor falls back to uniform.
    np.testing.assert_allclose(prof.evaluate_at(np.array([-.01, .01]), t=1.), [1., 1.])
