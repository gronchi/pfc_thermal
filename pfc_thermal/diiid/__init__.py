"""
pfc_thermal.diiid: DIII-D data pipeline for DiMES thermal modeling
=============================================================
Tools to query DIII-D diagnostic databases through MDSplus:
- Langmuir floor (F) and shelf (S) probes; tree JSAT is field-aligned
- EFIT magnetic equilibria, grazing angles and field helicity
- Heat flux at the DiMES position from bracketing probes, with coverage checks
- Exports that pfc_thermal loads directly

MDSplus is imported only when data are fetched. Names are imported lazily so the
modules also run cleanly as `python -m pfc_thermal.diiid.<module>`.
"""

from importlib import import_module

_EXPORTS = {
    "diagnostics.efit": ("DEFAULT_EFIT_TREE", "DIMES_R_NOMINAL", "DIMES_Z_NOMINAL",
                   "DIVERTOR_FLOOR_Z", "DIVERTOR_SHELF_Z", "EFITFetcher"),
    "diagnostics.langmuir": ("DEFAULT_DIMES_PROBES", "DEFAULT_FLOOR_PROBES", "DEFAULT_SHELF_PROBES",
                       "JSAT_CONVENTION", "LangmuirFetcher", "clean_time_series"),
    "fetch_dimes_profile": ("DiMESProfileResult", "get_dimes_exposure_profile", "plot_dimes_profile"),
    "processing": ("BinnedFlux", "ProbeCoverageError", "bevel_check", "bin_average", "center_band",
                   "fit_eich", "normalize_downward_bfield", "piecewise_linear_bin_average",
                   "probe_coverage", "reconstruct_eich_profile"),
    "shot_history": ("fetch_shot_history",),
    "export": ("write_profile_matrix", "write_thermal_input"),
}
_LOCATION = {name: module for module, names in _EXPORTS.items() for name in names}

__all__ = sorted(_LOCATION)


def __getattr__(name):
    if name in _LOCATION:
        return getattr(import_module(f".{_LOCATION[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return __all__
