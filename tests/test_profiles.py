"""Unit tests for spatial radial heat flux profiles."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

from pfc_thermal.profiles import (
    UniformProfile,
    GaussianProfile,
    ExponentialSOLProfile,
    EichProfile,
    InterpolatedProfile
)


def test_uniform_profile():
    prof = UniformProfile()
    x = np.linspace(-0.01, 0.01, 20)
    vals = prof.evaluate(x)
    assert np.all(vals == 1.0)


def test_gaussian_profile():
    prof = GaussianProfile(x_peak=0.0, sigma=0.005)
    x = np.array([-0.01, 0.0, 0.01])
    vals = prof.evaluate(x)
    assert vals[1] == 1.0
    assert vals[0] < 1.0
    assert np.isclose(vals[0], vals[2])  # symmetric around 0


def test_exponential_sol_profile():
    prof = ExponentialSOLProfile(lambda_q=0.010, x_sep=0.0)
    x = np.array([0.0, 0.010, 0.020])
    vals = prof.evaluate(x)
    assert np.isclose(vals[0], 1.0)
    assert np.isclose(vals[1], np.exp(-1.0))
    assert np.isclose(vals[2], np.exp(-2.0))


def test_eich_profile():
    prof = EichProfile(lambda_q=0.008, S=0.002, x_sep=0.0)
    x = np.linspace(-0.01, 0.02, 50)
    vals = prof.evaluate(x)
    assert np.isclose(np.max(vals), 1.0, rtol=1e-3)
    assert np.all(vals >= 0.0)


def test_interpolated_profile():
    x_probes = np.array([-0.01, 0.0, 0.01])
    q_probes = np.array([5.0, 10.0, 2.0])
    prof = InterpolatedProfile(x_points=x_probes, q_values=q_probes)
    assert np.isclose(prof.evaluate(0.0), 1.0)
    assert np.isclose(prof.evaluate(-0.01), 0.5)
    assert np.isclose(prof.evaluate(0.01), 0.2)


@pytest.mark.parametrize("ratio", [.01, 1., 15., 100.])
def test_eich_matches_direct_convolution(ratio):
    length, spread = .001, ratio*.001
    p = EichProfile(lambda_q=length, S=spread)

    def convolution(s):
        # Integrate over exponential coordinate u: exp(-u) du, independent of erfc formula.
        # Add narrow-peak breakpoints for small S/lambda.
        center = s/length
        points = [u for u in (center-5*ratio, center, center+5*ratio) if 0 < u < 50]
        return quad(lambda u: np.exp(-u-((s-length*u)/spread)**2)*length/(np.sqrt(np.pi)*spread),
                    0, 50, points=points, epsabs=1e-12)[0]

    peak = minimize_scalar(lambda s: -convolution(s), bounds=(0, 10*max(length, spread)),
                           method="bounded", options={"xatol": 1e-12})
    for x in (-spread, 0., spread):
        assert p.evaluate(x) == pytest.approx(convolution(x)/(-peak.fun), rel=2e-6, abs=1e-10)
    assert np.all(np.isfinite(p.evaluate(np.array([-1., 0., 1.]))))


def test_spatiotemporal_profile_interpolates_in_space_and_time():
    from pfc_thermal import SpatioTemporalProfile
    p = SpatioTemporalProfile([-.01, 0., .01], [0., 2.], [[1., 2., 3.], [3., 4., 5.]])
    assert p.time_dependent
    assert p.evaluate_at(0., t=1.) == pytest.approx(3.)
    np.testing.assert_allclose(p.evaluate_at(np.array([-.005, .02]), t=0.), [1.5, 3.])
    assert p.evaluate_at(0., t=5.) == pytest.approx(4.)  # held after the last time
    assert p.evaluate(0.) == pytest.approx(2.)  # static evaluation uses the first time
    with pytest.raises(ValueError, match="shape"):
        SpatioTemporalProfile([0., 1.], [0.], [[1.]])
    with pytest.raises(ValueError, match="nonnegative"):
        SpatioTemporalProfile([0., 1.], [0.], [[1., -1.]])
