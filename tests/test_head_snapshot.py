"""Offline checks for measured-time selection, proxy provenance and field sign."""
import sys
import types
import numpy as np
import pytest
from pfc_thermal.diiid import head_snapshot as module
from pfc_thermal.diiid.processing import ProbeCoverageError


@pytest.fixture
def shot_sources(monkeypatch):
    class Lang:
        def __init__(self, *args, **kwargs):
            self.data = {}

        def fetch_probes(self, **kwargs):
            self.data = {"S-1": dict(r=1.503, z=-1.249, mds_index=12,
                                     time_ms=np.array([3399., 3400., 3401.]),
                                     q_parallel_W_m2=np.array([1e6, 25e6, 2e6]),
                                     q_source="computed")}

    class Efit:
        gtime = np.array([3380., 3400., 3420.])

        def __init__(self, *args, **kwargs):
            pass

        def fetch(self):
            return self

        def calculate_bfield(self, *args):
            return dict(BR=-.04, Bt=-2.4, BZ=.075, time_ms=3400., alpha_B_deg=1.79)

        def helicity(self, time):
            return -1

    class Connection:
        def __init__(self, server):
            pass

        def openTree(self, *args):
            pass

        def get(self, expr):
            value = (np.array([3380., 3400., 3420.]) if "dim_of" in expr else
                     np.array([1.47, 1.469, 1.468]) if "RVSOUT" in expr else
                     np.full(3, -1.245))
            return types.SimpleNamespace(data=lambda: value)

        def closeAllTrees(self):
            pass

    monkeypatch.setattr(module, "LangmuirFetcher", Lang)
    monkeypatch.setattr(module, "EFITFetcher", Efit)
    monkeypatch.setitem(sys.modules, "MDSplus", types.SimpleNamespace(Connection=Connection))


def test_snapshot_selects_window_and_marks_nearest_proxy(shot_sources, tmp_path):
    with pytest.warns(UserWarning, match="extrapolated"):
        snapshot = module.fetch_head_snapshot(server="mock", allow_distant_probes=True)
    assert snapshot["load"]["q_parallel_W_m2"] == 25e6
    assert snapshot["load"]["extrapolated"]
    assert snapshot["load"]["source_probes"] == "S-1"
    assert snapshot["source_samples"] == [dict(probe="S-1", time_ms=3400., q_parallel_W_m2=25e6)]
    field = snapshot["field"]
    np.testing.assert_allclose(field["incoming_direction"], -np.array(field["B_R_phi_Z_T"])/np.linalg.norm(field["B_R_phi_Z_T"]))
    assert snapshot["outer_strike_point"]["radius_offset_m"] == pytest.approx(-.017)
    module.save_head_snapshot(snapshot, tmp_path/"inputs.json")
    assert (tmp_path/"inputs.json").is_file()


def test_snapshot_rejects_distant_data_and_empty_time_window(shot_sources):
    with pytest.raises(ProbeCoverageError):
        module.fetch_head_snapshot(server="mock")
    with pytest.raises(RuntimeError, match="No finite"):
        module.fetch_head_snapshot(server="mock", time_ms=3410., allow_distant_probes=True)
