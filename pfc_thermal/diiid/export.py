"""
export.py
=========
Writers for files that pfc_thermal loads directly:

- write_thermal_input: time [s], q_parallel [W/m^2] and alpha_B_deg columns for
  pfc_thermal.load_langmuir_time_series. q_parallel is field-aligned, so no Jsat
  convention is involved.
- write_profile_matrix: q_parallel(x, t) with 'x_m=<meters>' columns for
  pfc_thermal.load_spatiotemporal_profile.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Union

import numpy as np
import pandas as pd


def write_thermal_input(path: Union[str, Path], time_s: Sequence[float],
                        q_parallel_W_m2: Sequence[float], alpha_B_deg: Sequence[float],
                        extra: Optional[Dict[str, Sequence[float]]] = None) -> Path:
    """Write a pfc_thermal-ready q_parallel(t), alpha_B(t) CSV; rows with NaN are dropped."""
    df = pd.DataFrame({"time_s": np.asarray(time_s, float),
                       "q_parallel_W_m2": np.asarray(q_parallel_W_m2, float),
                       "alpha_B_deg": np.asarray(alpha_B_deg, float)})
    for name, values in (extra or {}).items():
        df[name] = np.asarray(values, float)
    df = df[np.isfinite(df[["time_s", "q_parallel_W_m2", "alpha_B_deg"]]).all(axis=1)]
    df["q_parallel_W_m2"] = df["q_parallel_W_m2"].clip(lower=0.)
    path = Path(path)
    df.to_csv(path, index=False)
    return path


def write_profile_matrix(path: Union[str, Path], time_s: Sequence[float], x_m: Sequence[float],
                         q_matrix: np.ndarray) -> Path:
    """Write q(x, t) with shape (n_x, n_t) as a time_s column plus one 'x_m=<x>' column per x."""
    q = np.asarray(q_matrix, float)
    data = {"time_s": np.asarray(time_s, float)}
    for x, row in zip(x_m, q):
        data[f"x_m={x:.6f}"] = np.clip(np.nan_to_num(row, nan=0.0), 0., None)
    path = Path(path)
    pd.DataFrame(data).to_csv(path, index=False)
    return path
