"""Unit tests for material thermal properties."""

import numpy as np
import pytest
from scipy.integrate import quad

from pfc_thermal.materials import get_material, Tungsten, Graphite, Material


def test_material_registry():
    w = get_material("W")
    assert w.name == "Tungsten"
    assert w.melting_point > 3600.0

    g = get_material("graphite")
    assert g.name == "Graphite"

    mo = get_material("molybdenum")
    assert mo.name == "Molybdenum"


def test_temperature_dependent_properties():
    T_arr = np.array([300.0, 1000.0, 2000.0])

    # Tungsten conductivity falls with T
    k_w = Tungsten.k(T_arr)
    assert k_w[0] > k_w[1] > k_w[2]
    assert np.all(k_w > 50.0)

    # Specific heat rises with T
    cp_w = Tungsten.cp(T_arr)
    assert cp_w[0] < cp_w[1] < cp_w[2]

    # Emissivity is between 0 and 1
    eps_w = Tungsten.eps(T_arr)
    assert np.all((eps_w > 0.0) & (eps_w < 1.0))

    # Diffusivity is positive
    diff_w = Tungsten.thermal_diffusivity(T_arr)
    assert np.all(diff_w > 0.0)


def test_custom_material():
    mat = Material(
        name="CustomAlloy",
        density=8000.0,
        thermal_conductivity=50.0,
        specific_heat=500.0,
        emissivity=0.4,
        melting_point=1800.0
    )
    assert mat.k(300.0) == 50.0
    assert mat.cp(500.0) == 500.0
    assert mat.rho(300.0) == 8000.0
    assert mat.eps(300.0) == 0.4


@pytest.mark.parametrize("mat", [Tungsten, Graphite])
def test_builtin_enthalpy_matches_independent_adaptive_quadrature(mat):
    for start, end in [(300., 2900.), (300., 3900.), (3900., 250.)]:
        reference = quad(lambda t: mat.cp(t), start, end,
                         points=[p for p in mat.specific_heat_breakpoints
                                 if min(start, end) < p < max(start, end)],
                         epsabs=1e-6)[0]
        assert mat.enthalpy_change(end, start) == pytest.approx(reference, rel=1e-9)


@pytest.mark.parametrize("mat", [Tungsten, Graphite])
def test_exact_enthalpy_vector_references_and_fit_endpoints(mat):
    starts = np.array([[200., 300.], [3080., 4100.]])
    ends = np.array([250., 3695.])
    values = mat.enthalpy_change(ends, starts)
    for i in range(2):
        for j in range(2):
            a, b = starts[i, j], ends[j]
            expected = quad(lambda t: mat.cp(t), a, b,
                            points=[v for v in mat.specific_heat_breakpoints if min(a,b) < v < max(a,b)],
                            epsabs=1e-7)[0]
            assert values[i, j] == pytest.approx(expected, rel=1e-10, abs=1e-7)


def test_custom_and_apparent_cp_do_not_use_builtin_primitive():
    from dataclasses import asdict, replace
    custom = replace(Tungsten, specific_heat=lambda T: 100.+np.asarray(T))
    assert custom.enthalpy_change(900., 300.) == pytest.approx(100.*600.+(900.**2-300.**2)/2)
    class ExtraHeatCapacity(Material):
        def cp(self, T):
            return super().cp(T)+10.
    extra = ExtraHeatCapacity(**asdict(Tungsten))
    assert extra.enthalpy_change(900., 300.) == pytest.approx(Tungsten.enthalpy_change(900.,300.)+6000.)
