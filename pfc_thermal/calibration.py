"""
Calibration and parameter estimation module for DiMES samples.

Provides utilities to calibrate and fit:
- Effective contact conductance h_contact between sample and graphite holder
using experimental thermocouple or infrared (IR) pyrometer surface temperature traces.
"""

from dataclasses import dataclass
from typing import Optional, Dict, Any, Union, Literal
import numpy as np
from scipy.optimize import minimize_scalar

from .materials import Material
from .simulation import PFCSimulation


@dataclass
class FitResult:
    """Result of an experimental calibration fit."""
    parameter_name: str
    best_value: float
    rms_error_kelvin: float
    max_error_kelvin: float
    time: np.ndarray
    T_measured: np.ndarray
    T_fitted: np.ndarray
    iterations: int


def fit_contact_conductance(time_exp: np.ndarray,
                            T_measured: np.ndarray,
                            measurement_location: Literal["surface", "bottom"] = "surface",
                            material: Union[str, Material] = "tungsten",
                            diameter_mm: float = 25.4,
                            thickness_mm: float = 5.0,
                            toroidal_tilt_deg: float = 5.0,
                            Te_eV: float = 15.0,
                            Jsat: float = 2.0e4,
                            gamma: float = 7.0,
                            alpha_B_deg: float = 2.0,
                            jsat_convention: Optional[str] = None,
                            h_bounds: tuple = (0.0, 5000.0),
                            sim_kwargs: Optional[Dict[str, Any]] = None,
                            T_initial: float = 300.0,
                            dt: Optional[float] = None) -> FitResult:
    """
    Fit the effective contact conductance h_contact [W/(m^2*K)] to match
    experimental surface or bottom temperature measurements.

    Parameters:
    -----------
    time_exp : Array of experimental time points [s]
    T_measured : Array of measured temperature values [K]
    measurement_location : 'surface' (e.g. IR pyrometer) or 'bottom' (e.g. thermocouple)
    jsat_convention : 'floor_normal' or 'parallel' for Te/Jsat input (see PFCSimulation)
    h_bounds : (h_min, h_max) search range [W/(m^2*K)]
    sim_kwargs : Additional keyword arguments passed to PFCSimulation

    Returns:
    --------
    FitResult with calibrated h_contact and residual metrics.

    The fitted h absorbs every error in the boundary model, notably the holder
    temperature. With the default constant T_graphite=300 K, holder heating by the
    plasma and by the sample biases h low. Pass a measured or modeled holder
    history as sim_kwargs={"T_graphite": callable} where available.
    """
    time_exp, T_measured = np.asarray(time_exp, float), np.asarray(T_measured, float)
    if (time_exp.ndim != 1 or len(time_exp) < 2 or T_measured.shape != time_exp.shape
            or np.any(~np.isfinite(time_exp)) or np.any(~np.isfinite(T_measured))
            or np.any(np.diff(time_exp) <= 0) or time_exp[0] < 0 or time_exp[-1] <= 0):
        raise ValueError("Provide matching finite temperature/time arrays with increasing nonnegative times")
    if measurement_location not in ("surface", "bottom"):
        raise ValueError("measurement_location must be surface or bottom")
    if len(h_bounds) != 2 or not (0 <= h_bounds[0] < h_bounds[1]) or not np.all(np.isfinite(h_bounds)):
        raise ValueError("h_bounds must be finite, nonnegative and increasing")
    t_total = float(time_exp[-1])
    dt = float(min(.02, np.min(np.diff(time_exp))) if dt is None else dt)
    extra_kwargs = dict(sim_kwargs or {})
    if any(key in extra_kwargs for key in ("h_contact", "h_contact_side", "h_contact_bottom")):
        raise ValueError("sim_kwargs cannot override the contact conductance being fitted")

    eval_count = 0

    def build_sim(h_val: float) -> PFCSimulation:
        sim_params = {
            "material": material,
            "diameter_mm": diameter_mm,
            "thickness_mm": thickness_mm,
            "toroidal_tilt_deg": toroidal_tilt_deg,
            "Te_eV": Te_eV,
            "Jsat": Jsat,
            "gamma": gamma,
            "alpha_B_deg": alpha_B_deg,
            "jsat_convention": jsat_convention,
            "h_contact": h_val,
            "nx": 21,
            "ny": 21,
            "nz": 15,
        }
        sim_params.update(extra_kwargs)
        return PFCSimulation(**sim_params)

    def objective(h_val: float) -> float:
        nonlocal eval_count
        eval_count += 1
        sim = build_sim(h_val)
        res = sim.run(t_total=t_total, dt=dt, T_initial=T_initial)
        T_sim_track = res.T_max_surface if measurement_location == "surface" else res.T_bottom_center
        # Interpolate simulation to experimental time points
        T_sim_interp = np.interp(time_exp, res.time, T_sim_track)
        rms = float(np.sqrt(np.mean((T_sim_interp - T_measured)**2)))
        return rms

    opt_res = minimize_scalar(objective, bounds=h_bounds, method="bounded", options={"xatol": 5.0})
    if not opt_res.success:
        raise RuntimeError(f"Contact-conductance fit failed: {opt_res.message}")
    best_h = float(opt_res.x)

    # Final run with best_h
    sim_best = build_sim(best_h)
    res_best = sim_best.run(t_total=t_total, dt=dt, T_initial=T_initial)
    T_best_track = res_best.T_max_surface if measurement_location == "surface" else res_best.T_bottom_center
    T_best_interp = np.interp(time_exp, res_best.time, T_best_track)
    rms_final = float(np.sqrt(np.mean((T_best_interp - T_measured)**2)))
    max_err = float(np.max(np.abs(T_best_interp - T_measured)))

    return FitResult(
        parameter_name="h_contact",
        best_value=best_h,
        rms_error_kelvin=rms_final,
        max_error_kelvin=max_err,
        time=time_exp,
        T_measured=T_measured,
        T_fitted=T_best_interp,
        iterations=eval_count
    )
