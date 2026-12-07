"""
Offline tests of the DIII-D pipeline (pfc_thermal.diiid) against a fake MDSplus server.

The fake trees follow the conventions measured on shot 207742: TEMP [eV], JSAT
[A/cm²] field-aligned, DENS stored in cm^-3, HEATFLUX [kW/cm²] = 7*Te*JSAT, 1 ms
sampling, plus a timestamp glitch and trailing digitizer dead time.
"""

import json
import sys
import types
import warnings

import numpy as np
import pandas as pd
import pytest

from pfc_thermal.diiid import (
    DIMES_R_NOMINAL,
    DIMES_Z_NOMINAL,
    DIVERTOR_FLOOR_Z,
    EFITFetcher,
    LangmuirFetcher,
    ProbeCoverageError,
    bevel_check,
    bin_average,
    center_band,
    clean_time_series,
    get_dimes_exposure_profile,
    probe_coverage,
)
from pfc_thermal.diiid.analyze_shot import run_shot_analysis
from pfc_thermal.diiid.run_shot_thermal import run_shot_thermal
from pfc_thermal import load_langmuir_time_series, load_spatiotemporal_profile

SHOT = 999001
TE = 20.0                       # eV
JSAT = {"S-4": 3.0, "S-6": 10.0, "S-7": 6.0, "S-8": 4.0, "F-5": 8.0}  # A/cm², field-aligned
PROBES = {  # label: (index, R, Z)
    "S-4": (11, 1.4568, -1.249), "S-6": (17, 1.4845, -1.249), "S-7": (18, 1.5013, -1.249),
    "S-8": (19, 1.5285, -1.249), "F-5": (5, 1.2645, -1.362),
}
F_EDGE = 3.4                    # T m
PSI_C = 0.057                   # psi = PSI_C * R * Z -> B_Z = PSI_C*Z/R, B_R = -PSI_C


def elm_factor(t_ms):
    """1 ms ELM spikes (x10) every 50 ms, offset so 10 ms point sampling misses them."""
    return np.where(np.mod(np.round(t_ms), 50.) == 3., 10., 1.)


def make_langmuir_tree():
    tree = {}
    t = np.arange(0., 5000., 1.)
    t_raw = t.copy()
    t_raw[3000] = 9999.      # isolated forward timestamp glitch
    t_raw = np.concatenate((t_raw, np.zeros(20)))  # trailing dead time
    for label, (idx, r, z) in PROBES.items():
        p = f"\\LANGMUIR::TOP.PROBE_{idx:03d}"
        jsat = np.concatenate((JSAT[label]*elm_factor(t), np.zeros(20)))
        te = np.full_like(t_raw, TE)
        tree.update({
            f"{p}:LABEL": label.encode("ascii"), f"{p}:PNUM": idx, f"{p}:R": r, f"{p}:Z": z,
            f"{p}:TIME": t_raw, f"{p}:TEMP": te, f"{p}:JSAT": jsat,
            f"{p}:DENS": np.full_like(t_raw, 1.5e13), f"{p}:POT": np.zeros_like(t_raw),
            f"{p}:ANGLE": np.full_like(t_raw, 1.2), f"{p}:HEATFLUX": 7*te*jsat/1e3,
        })
    # A probe with only the tree heat flux
    p = "\\LANGMUIR::TOP.PROBE_030"
    tree.update({f"{p}:LABEL": "S-9", f"{p}:R": 1.5417, f"{p}:Z": -1.249, f"{p}:TIME": t,
                 f"{p}:HEATFLUX": np.full_like(t, 7*TE*2.0/1e3)})
    return {k.upper(): v for k, v in tree.items()}


def make_efit_tree():
    R = np.linspace(1.0, 2.0, 51)
    Z = np.linspace(-1.6, -0.9, 71)
    RR, ZZ = np.meshgrid(R, Z)
    gtime = np.arange(100., 5001., 20.)
    nt = len(gtime)
    path = r"\TOP.RESULTS.GEQDSK:"
    tree = {"GTIME": gtime, "R": R, "Z": Z,
            "PSIRZ": np.repeat((PSI_C*RR*ZZ)[None], nt, axis=0),
            "BCENTR": np.full(nt, F_EDGE/1.6955), "FPOL": np.full((nt, 65), F_EDGE),
            "SSIBRY": np.zeros(nt), "SSIMAG": np.zeros(nt), "CPASMA": np.full(nt, 1e6),
            "RZERO": np.array([1.6955])}
    return {(path + k).upper(): v for k, v in tree.items()}


class FakeConnection:
    def __init__(self, server, trees):
        self.trees, self.tree = trees, None

    def openTree(self, name, shot):
        if (name.upper(), shot) not in self.trees:
            raise RuntimeError("no such tree")
        self.tree = self.trees[(name.upper(), shot)]

    def closeTree(self, name, shot):
        self.tree = None

    def get(self, expr):
        value = self.tree[expr.upper()]
        return types.SimpleNamespace(data=lambda: value)


@pytest.fixture
def fake_mds(monkeypatch, tmp_path):
    settings = tmp_path / "local_settings.py"
    settings.write_text('MDS_SERVER = "mock"\n')
    monkeypatch.delenv("MDS_SERVER", raising=False)
    monkeypatch.delenv("EFIT_TREE", raising=False)
    monkeypatch.setattr("pfc_thermal.diiid.configuration.SETTINGS_PATH", settings)
    monkeypatch.setattr("pfc_thermal.diiid.configuration.USER_SETTINGS_PATH", tmp_path / "missing_user_settings.py")
    trees = {("LANGMUIR", SHOT): make_langmuir_tree(), ("EFIT01", SHOT): make_efit_tree()}
    module = types.ModuleType("MDSplus")
    module.Connection = lambda server: FakeConnection(server, trees)
    monkeypatch.setitem(sys.modules, "MDSplus", module)
    return trees


def analytic_alpha(r, z):
    bz, br, bt = PSI_C*z/r, -PSI_C, F_EDGE/r
    return np.degrees(np.arcsin(abs(bz)/np.sqrt(bz**2 + br**2 + bt**2)))


# ==============================================================================
# Langmuir fetcher
# ==============================================================================

def test_fetch_converts_units_and_uses_requested_gamma(fake_mds):
    lang = LangmuirFetcher(SHOT, gamma_sheath=5.0)
    data = lang.fetch_probes(probes=list(PROBES) + ["S-9"])
    d = data["S-6"]
    quiet = elm_factor(d["time_ms"]) == 1.
    np.testing.assert_allclose(d["ne_m3"], 1.5e19)                    # cm^-3 -> m^-3
    np.testing.assert_allclose(d["Jsat_A_m2"][quiet], 1e5)              # A/cm² -> A/m²
    np.testing.assert_allclose(d["q_parallel_W_m2"][quiet], 5*TE*1e5)    # gamma = 5, not tree's 7
    np.testing.assert_allclose(d["q_parallel_tree_W_m2"][quiet], 7*TE*1e5)
    np.testing.assert_allclose(d["angle_tree_deg"], 1.2)
    assert d["q_source"] == "computed"
    # Heat-flux-only probe: tree value rescaled from gamma 7 to 5
    assert data["S-9"]["q_source"] == "tree_heatflux_scaled"
    np.testing.assert_allclose(data["S-9"]["q_parallel_W_m2"], 5*TE*2e4)


def test_tree_heatflux_source_and_consistency_check(fake_mds):
    d = LangmuirFetcher(SHOT, q_source="tree").fetch_probes(probes=["S-6"])["S-6"]
    assert d["q_source"] == "tree_heatflux" and d["gamma"] == 7.
    assert d["tree_gamma"] == pytest.approx(7.)
    np.testing.assert_allclose(d["q_parallel_W_m2"], d["q_parallel_tree_W_m2"])
    computed = LangmuirFetcher(SHOT).fetch_probes(probes=["S-6"])["S-6"]
    np.testing.assert_allclose(d["q_parallel_W_m2"], computed["q_parallel_W_m2"], rtol=1e-12)
    with pytest.raises(ValueError, match="gamma"):
        LangmuirFetcher(SHOT, gamma_sheath=5.0, q_source="tree")
    with pytest.raises(ValueError, match="q_source"):
        LangmuirFetcher(SHOT, q_source="heatflux")
    # A tree whose HEATFLUX is not 7*TEMP*JSAT is reported in either mode.
    tree = fake_mds[("LANGMUIR", SHOT)]
    tree["\\LANGMUIR::TOP.PROBE_017:HEATFLUX"] = tree["\\LANGMUIR::TOP.PROBE_017:HEATFLUX"]*6/7
    with pytest.warns(UserWarning, match="HEATFLUX = 6"):
        LangmuirFetcher(SHOT).fetch_probes(probes=["S-6"])


def test_glitch_does_not_truncate_and_dead_time_is_removed(fake_mds):
    d = LangmuirFetcher(SHOT).fetch_probes(probes=["S-6"])["S-6"]
    assert len(d["time_ms"]) == 4999
    assert d["time_ms"][-1] == 4999. and 3000. not in d["time_ms"]
    assert np.all(np.diff(d["time_ms"]) > 0)
    t, y = clean_time_series(np.array([0., 1., 2., 0., 4., 5.]), np.arange(6.))
    np.testing.assert_array_equal(t, [0., 1., 2., 4., 5.])
    np.testing.assert_array_equal(y, [0., 1., 2., 4., 5.])


# ==============================================================================
# EFIT
# ==============================================================================

def test_efit_field_uses_edge_f_and_reports_helicity(fake_mds):
    efit = EFITFetcher(SHOT).fetch()
    b = efit.calculate_bfield(r=1.5, z=-1.25, time_ms=2000.)
    assert b["Bt"] == pytest.approx(F_EDGE/1.5)
    assert b["BZ"] == pytest.approx(PSI_C*-1.25/1.5, rel=1e-6)
    assert b["BR"] == pytest.approx(-PSI_C, rel=1e-6)
    assert b["alpha_B_deg"] == pytest.approx(analytic_alpha(1.5, -1.25), rel=1e-6)
    assert efit.helicity(2000.) == 1
    efit.cpasma = -efit.cpasma
    assert efit.helicity(2000.) == -1


# ==============================================================================
# Processing
# ==============================================================================

def test_bin_average_conserves_energy_where_point_sampling_does_not():
    t = np.arange(0., 1000., 1.)
    q = elm_factor(t)
    edges = np.arange(0., 1001., 10.)
    assert np.mean(bin_average(t, q, edges)) == pytest.approx(np.mean(q))
    assert np.mean(np.interp(edges[:-1] + 5., t, q)) == pytest.approx(1.)  # misses every ELM
    assert np.mean(q) == pytest.approx(1.18)


def test_coverage_brackets_rejects_distant_and_other_surface():
    labels = ["F-5", "S-6", "S-7"]
    r, z = [1.2645, 1.4845, 1.5013], [-1.362, -1.249, -1.249]
    cov = probe_coverage(r, z, labels, DIMES_R_NOMINAL, DIMES_Z_NOMINAL)
    assert cov.bracketed and cov.source_probes == "S-6+S-7" and not cov.extrapolated
    with pytest.raises(ProbeCoverageError, match="allow_distant"):
        probe_coverage(r[:1], z[:1], labels[:1], DIMES_R_NOMINAL, DIMES_Z_NOMINAL)
    with pytest.warns(UserWarning):
        far = probe_coverage(r[:1], z[:1], labels[:1], DIMES_R_NOMINAL, DIMES_Z_NOMINAL,
                             allow_distant=True)
    assert far.extrapolated and far.source_probes == "F-5"
    with pytest.raises(ProbeCoverageError, match="mm from the target"):
        probe_coverage([1.53], [-1.249], ["S-8"], DIMES_R_NOMINAL, DIMES_Z_NOMINAL)


def test_center_band_recovers_an_eich_profile():
    from pfc_thermal import EichProfile
    x = np.array([-.068, -.057, -.041, -.029, -.0015, .015, .043, .056, .070, .083, .098])
    truth = EichProfile(lambda_q=.03, S=.006, x_sep=-.004)
    q = 6.*truth.evaluate(x) + .2
    cov = probe_coverage(x + DIMES_R_NOMINAL, np.full_like(x, DIMES_Z_NOMINAL),
                         [str(i) for i in range(len(x))], DIMES_R_NOMINAL, DIMES_Z_NOMINAL)
    band = center_band(x, q, cov)
    # The fit reproduces every probe, yet S and x_sep are not identifiable from probes
    # 17 mm apart at the peak: the band, not the fit, carries the center uncertainty.
    assert band["eich_rms"] < 1e-4*q.max()
    assert band["low"] <= 6.*truth.evaluate(0.) + .2 <= band["high"]
    assert band["low"] <= band["interpolated"] <= band["high"]


def test_bevel_check_flags_reversed_helicity():
    assert bevel_check(1, None, 5.)["status"] == "unchecked"
    assert bevel_check(1, 1, 5.)["effective_tilt_deg"] == 5.
    with pytest.warns(UserWarning, match="faces away"):
        reversed_ = bevel_check(-1, 1, 5.)
    assert reversed_["status"] == "reversed" and reversed_["effective_tilt_deg"] == -5.


# ==============================================================================
# Unified profile and shot analysis
# ==============================================================================

def test_profile_uses_dimes_height_and_bracketing_probes(fake_mds):
    res = get_dimes_exposure_profile(SHOT, 2500., 3500., probes=list(PROBES))
    assert res.z_dimes == DIMES_Z_NOMINAL and res.source_probes == "S-6+S-7"
    expected_alpha = analytic_alpha(DIMES_R_NOMINAL, DIMES_Z_NOMINAL)
    assert res.alpha_B_dimes_deg == pytest.approx(expected_alpha, rel=1e-6)
    assert analytic_alpha(DIMES_R_NOMINAL, DIVERTOR_FLOOR_Z) > 1.05*expected_alpha
    tt = res.df_timetrace_dimes
    np.testing.assert_allclose(tt["alpha_B_deg"], expected_alpha, rtol=1e-6)
    # Linear interpolation of window means between S-6 and S-7
    w = (DIMES_R_NOMINAL - 1.4845)/(1.5013 - 1.4845)
    jsat = ((1 - w)*10. + w*6.)*1.18
    assert res.q_parallel_dimes_MW_m2 == pytest.approx(7*TE*jsat*1e4/1e6, rel=2e-3)
    assert tt["q_parallel_MW_m2"].mean() == pytest.approx(res.q_parallel_dimes_MW_m2, rel=2e-3)
    assert res.ne_dimes_m3 == pytest.approx(1.5e19)
    assert "Z = -1.249 m" in res.summary() and "S-6+S-7" in res.summary()


def test_profile_refuses_distant_probes_unless_allowed(fake_mds):
    with pytest.raises(ProbeCoverageError):
        get_dimes_exposure_profile(SHOT, 2500., 3500., probes=["F-5"])
    with pytest.warns(UserWarning):
        res = get_dimes_exposure_profile(SHOT, 2500., 3500., probes=["F-5"],
                                         allow_distant_probes=True)
    assert res.extrapolated and "EXTRAPOLATED" in res.summary()


def test_analysis_exports_round_trip_into_pfc_thermal(fake_mds, tmp_path):
    out = run_shot_analysis(SHOT, t_exposure_ms=(1500., 4200.), t_range_ms=(500., 4600.),
                            output_dir=str(tmp_path), probes=[p for p in PROBES if p.startswith("S")],
                            make_plot=False)
    summary = json.loads(out["summary_json"].read_text())
    assert summary["dimes"]["source_probes"] == "S-6+S-7"
    assert summary["jsat_convention"] == "parallel"
    band = summary["center_q_perp_tilted_band_MW_m2"]
    assert band["low"] <= band["interpolated"] <= band["high"]

    # The exported input carries field-aligned q_parallel: no convention warning, and
    # pfc_thermal reproduces the script's tilted flux exactly.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        source = load_langmuir_time_series(out["input_csv"])
    center = out["center"]
    row = center.iloc[len(center)//2]
    t = float(row["time_s"])
    t_bins = (source.time_array > t - .005) & (source.time_array < t + .005)
    q_pkg = np.mean([source.calculate_surface_heat_flux(tb, 5.) for tb in source.time_array[t_bins]])
    assert q_pkg/1e6 == pytest.approx(row["q_perp_tilted_MW_m2"], rel=1e-6)

    profile = load_spatiotemporal_profile(out["matrix_csv"])
    assert profile.evaluate_at(0., t=t) == pytest.approx(1., rel=1e-9)
    assert profile.evaluate_at(.017, t=t) == pytest.approx(6./((1 - .1)*10. + .1*6.), rel=.05)


def test_thermal_driver_conserves_the_measured_energy(fake_mds, tmp_path):
    out = run_shot_analysis(SHOT, t_exposure_ms=(1500., 2000.), t_range_ms=(1500., 2000.),
                            output_dir=str(tmp_path), probes=["S-6", "S-7"], make_plot=False)
    table = run_shot_thermal(str(out["input_csv"]), summary_json=str(out["summary_json"]), band=True,
                             t_total=2.2, dt=.01,
                             sim_kwargs=dict(nx=3, ny=3, nz=2, toroidal_tilt_deg=5.))
    data = pd.read_csv(out["input_csv"])
    flux = data["q_parallel_W_m2"]*np.sin(np.radians(data["alpha_B_deg"] + 5.))
    expected = float(np.sum(flux)*1e-3)*0.0118**2  # 1 ms bins
    nominal = table.set_index("case").loc["nominal"]
    assert nominal["energy_in_J"] == pytest.approx(expected, rel=2e-3)
    assert set(table["case"]) == {"nominal", "low", "high"}
    assert nominal["max_energy_error_pct"] < 1e-4


def test_thermal_driver_uses_the_analysis_effective_tilt(tmp_path):
    t = np.arange(0., 0.5, 1e-3)
    pd.DataFrame({"time_s": t, "q_parallel_W_m2": np.full_like(t, 5e7),
                  "alpha_B_deg": np.full_like(t, 1.2)}).to_csv(tmp_path / "in.csv", index=False)
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"effective_tilt_deg": -5.0, "bevel_status": "reversed"}))
    small = dict(nx=3, ny=3, nz=2)
    # A reversed bevel is shadowed at alpha_B = 1.2 deg: no deposited energy.
    table = run_shot_thermal(str(tmp_path / "in.csv"), summary_json=str(summary), t_total=0.6,
                             dt=.02, sim_kwargs=small)
    assert table.loc[0, "energy_in_J"] == 0.
    with pytest.warns(UserWarning, match="effective tilt"):
        table = run_shot_thermal(str(tmp_path / "in.csv"), summary_json=str(summary), t_total=0.6,
                                 dt=.02, sim_kwargs=dict(small, toroidal_tilt_deg=5.))
    assert table.loc[0, "energy_in_J"] > 0.
