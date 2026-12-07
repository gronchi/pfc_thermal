"""Machine-agnostic signal-processing and magnetic-field orientation tools."""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


def normalize_downward_bfield(b_r_phi_z: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(B_down, incoming_unit)`` with downward vertical component ``BZ < 0``.

    Preserves the physical toroidal field sign ``Bphi`` while flipping ``(BR, BZ)``
    when ``BZ > 0`` (such as EFIT outer divertor legs with ``Ip > 0, Bt < 0``) so
    field-aligned heat flows downward into the target along ``+B_down``.
    """
    raw_b = np.asarray(b_r_phi_z, dtype=float)
    if raw_b.shape != (3,) or not np.all(np.isfinite(raw_b)):
        raise ValueError("b_r_phi_z must be a finite 3-vector (BR, Bphi, BZ)")
    norm = float(np.linalg.norm(raw_b))
    if norm == 0.0 or raw_b[2] == 0.0:
        raise ValueError("Magnetic field must be nonzero with nonzero vertical component BZ")
    b_down = raw_b.copy()
    if b_down[2] > 0.0:
        b_down[0] = -b_down[0]
        b_down[2] = -b_down[2]
    incoming = b_down / norm
    return b_down, incoming


def piecewise_linear_bin_average(
    t: Sequence[float], y: Sequence[float], edges: Sequence[float]
) -> np.ndarray:
    """Exact energy-conserving step means of a piecewise-linear signal over ``[edges[i], edges[i+1]]``."""
    t_arr = np.asarray(t, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    e_arr = np.asarray(edges, dtype=float)
    if len(t_arr) < 2 or len(t_arr) != len(y_arr):
        raise ValueError("t and y must have matching lengths >= 2")
    if len(e_arr) < 2 or np.any(np.diff(e_arr) <= 0):
        raise ValueError("edges must be strictly increasing with length >= 2")
    if not (np.all(np.isfinite(t_arr)) and np.all(np.isfinite(y_arr)) and np.all(np.isfinite(e_arr))):
        raise ValueError("t, y, and edges must be finite")
    means = np.zeros(len(e_arr) - 1, dtype=float)
    t0, t1 = float(t_arr[0]), float(t_arr[-1])
    for idx, (a, b) in enumerate(zip(e_arr[:-1], e_arr[1:])):
        lo, hi = max(float(a), t0), min(float(b), t1)
        if hi <= lo:
            continue
        knots = np.r_[lo, t_arr[(t_arr > lo) & (t_arr < hi)], hi]
        vals = np.interp(knots, t_arr, y_arr)
        means[idx] = float(np.sum(np.diff(knots) * 0.5 * (vals[:-1] + vals[1:])) / (b - a))
    return means


class BinnedFlux:
    """Piecewise-constant callable lookup over strictly increasing time bin edges."""

    def __init__(self, edges: Sequence[float], values: Sequence[float], *, relative: bool = False):
        self.edges = np.asarray(edges, dtype=float)
        self.values = np.asarray(values, dtype=float)
        self.relative = bool(relative)
        if len(self.edges) != len(self.values) + 1 or np.any(np.diff(self.edges) <= 0):
            raise ValueError("edges must be strictly increasing with len(edges) == len(values) + 1")

    def __call__(self, time: float) -> float:
        query = float(time) + (float(self.edges[0]) if self.relative else 0.0)
        idx = int(np.searchsorted(self.edges, query, side="right") - 1)
        if 0 <= idx < len(self.values):
            return float(self.values[idx])
        return 0.0
