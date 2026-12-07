"""Check insert topology, vacuum boundaries and conservative heat integration."""
import numpy as np
import pytest
from pfc_thermal.dimes_head import SteppedButtonSolver, WestSampleGeometry
from pfc_thermal.solver_3d import Solver3D
from pfc_thermal.thermal_system import VACUUM_FACE as VACUUM
from pfc_thermal import PFCSimulation


def SideContactSquareSolver(*args, **kwargs):
    kwargs.setdefault("rear_bc", "vacuum")
    return Solver3D(*args, **kwargs)


def test_stepped_button_exact_volume_and_contact_areas():
    solver = SteppedButtonSolver(WestSampleGeometry(), T_graphite=600., T_vessel=300.)
    system = solver.system
    assert solver.volumes.sum()*1e9 == pytest.approx(77.5*np.pi)
    assert system.areas[solver.top].sum()*1e6 == pytest.approx(9*np.pi)
    assert system.areas[solver.side].sum()*1e6 == pytest.approx(41*np.pi)
    assert system.areas[solver.vacuum].sum()*1e6 == pytest.approx(23*np.pi)
    assert set(system.kinds) == {0, 2, VACUUM}
    assert np.all(system.environment[solver.vacuum] == 300.)
    assert np.all(system.environment[solver.side] == 600.)
    side_radii = solver.face_locations[solver.side, 0]
    assert np.all(np.isclose(side_radii, .003) | np.isclose(side_radii, .004))
    # Shoulder and rear radiate to the vessel even when the graphite is hotter.
    face = np.full(len(system.cells), 400.)
    loss = system._loss(face, np.full(len(face), 1e9))
    expected = solver.boundary.linearized_top_radiation_coeff(
        face[solver.vacuum], system.mat.eps(face[solver.vacuum]), 300.)*100.
    np.testing.assert_allclose(loss[solver.vacuum], expected)


def test_square_rear_is_vacuum_not_graphite():
    sim = PFCSimulation(material="tungsten", cross_section="square", width_mm=11.8,
        length_mm=11.8, thickness_mm=5.0, nx=5, ny=5, nz=4,
        T_graphite=600., T_vessel=300., h_contact_side=750., h_contact_bottom=0.,
        jsat_convention="parallel", evaporation=False)
    solver = SideContactSquareSolver(sim.geometry, sim.material, sim.plasma, sim.profile, sim.boundary)
    system = solver.system
    rear = system.kinds == VACUUM
    assert rear.sum() == solver.bot_face_mask.sum()
    assert np.all(rear == solver.bot_face_mask)
    assert system.areas[rear].sum() == pytest.approx(.0118**2)
    assert np.all(system.environment[rear] == 300.)
    assert np.all(system.environment[system.kinds == 2] == 600.)
    assert not np.any(system.kinds == 1)


def test_button_energy_balance_and_side_contact_cooling():
    g = WestSampleGeometry()
    contact = SteppedButtonSolver(g).solve(1e6, duration=.02, dt=.01)
    free = SteppedButtonSolver(g, h_side=0.).solve(1e6, duration=.02, dt=.01)
    assert contact.energy_in[-1] == pytest.approx(1e6*np.pi*.003**2*.02)
    assert abs(contact.energy_balance_error[-1]) < 1e-8
    assert contact.energy_side_exchange[-1] > free.energy_side_exchange[-1]
    assert contact.peak_surface < free.peak_surface
    equilibrium = SteppedButtonSolver(g).solve(0., duration=.02, dt=.01)
    np.testing.assert_allclose(equilibrium.temperatures, 300., atol=1e-9)


def test_button_time_dependent_load_uses_step_midpoints():
    times = []
    def flux(t):
        times.append(t)
        return 1e6 if t < .01 else 2e6
    result = SteppedButtonSolver(WestSampleGeometry()).solve(flux, duration=.02, dt=.01)
    np.testing.assert_allclose(times, [0., .005, .015])
    assert result.energy_in[-1] == pytest.approx(np.pi*.003**2*(1e6+2e6)*.01)
    assert abs(result.energy_balance_error[-1]) < 1e-8
