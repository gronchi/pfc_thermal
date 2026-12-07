"""Machine-agnostic Eich SOL heat-flux profile fitting and reconstruction tools."""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

from ..profiles import EichProfile


def fit_eich_decay_length(
    r_m: Sequence[float],
    q_parallel_w_m2: Sequence[float],
    r_osp_m: float,
) -> float:
    """Fit target SOL power decay length ``lambda_q`` [m] from outboard probe radii and fluxes."""
    r_arr = np.asarray(r_m, dtype=float)
    q_arr = np.asarray(q_parallel_w_m2, dtype=float)
    mask = (r_arr > float(r_osp_m)) & np.isfinite(r_arr) & np.isfinite(q_arr) & (q_arr > 0.0)
    if np.count_nonzero(mask) < 2:
        raise RuntimeError("At least two positive SOL probe points outboard of R_OSP are needed")
    slope, _ = np.polyfit(r_arr[mask] - float(r_osp_m), np.log(q_arr[mask]), 1)
    if not np.isfinite(slope) or slope >= 0.0:
        raise RuntimeError("Probes do not show radial SOL decay outboard of R_OSP")
    return float(-1.0 / slope)


def reconstruct_eich_profile(
    snapshot: Dict[str, object],
    mode: str = "eich",
    spreading_mm: float = 3.0,
) -> Tuple[object, Dict[str, object]]:
    """Reconstruct q_parallel(x_m) [W/m^2] from a snapshot (local radial offset x_m [m]).

    Parameters
    ----------
    snapshot : dict
        Snapshot dictionary containing ``load``, ``dimes`` (or target ``R_m``),
        ``outer_strike_point``, and ``probe_window``.
    mode : {'eich', 'uniform'}
        ``'eich'`` fits the target SOL decay length from probes outboard of
        ``R_OSP`` and anchors an :class:`EichProfile` at the innermost SOL probe.
        ``'uniform'`` applies ``snapshot['load']['q_parallel_W_m2']`` uniformly.
    spreading_mm : float
        Target power-spreading width S [mm] for the Eich profile (default 3.0 mm).
    """
    q_uniform = float(snapshot["load"]["q_parallel_W_m2"])
    if mode == "uniform":
        return (
            lambda x_m: np.full(np.shape(x_m), q_uniform, dtype=float),
            {
                "mode": "uniform",
                "q_parallel_uniform_MW_m2": q_uniform / 1e6,
                "source_probes": snapshot["load"]["source_probes"],
                "description": f"Uniform nearby-probe proxy ({snapshot['load']['source_probes']})",
            },
        )
    if mode != "eich":
        raise ValueError(f"Unknown profile mode {mode!r}; expected 'eich' or 'uniform'")
    if not np.isfinite(spreading_mm) or spreading_mm <= 0:
        raise ValueError("spreading_mm must be finite and positive")

    r_osp = float(snapshot["outer_strike_point"]["R_m"])
    r_target = float(snapshot["dimes"]["R_m"])
    probes = sorted(snapshot.get("probe_window", []), key=lambda row: row["R_m"])
    sol_probes = [row for row in probes if row["R_m"] > r_osp and row["q_parallel_W_m2"] > 0]
    if len(sol_probes) < 2:
        raise RuntimeError("At least two SOL probes outboard of R_OSP are needed for Eich reconstruction")

    q_max = max(row["q_parallel_W_m2"] for row in sol_probes)
    fit_rows = []
    for row in sol_probes:
        if row["q_parallel_W_m2"] >= 0.015 * q_max:
            fit_rows.append(row)
        elif len(fit_rows) >= 2:
            break
    if len(fit_rows) < 2:
        fit_rows = sol_probes[:2]

    r_fit = np.array([row["R_m"] for row in fit_rows], dtype=float)
    q_fit = np.array([row["q_parallel_W_m2"] for row in fit_rows], dtype=float)
    lambda_q = fit_eich_decay_length(r_fit, q_fit, r_osp)
    spreading = float(spreading_mm * 1e-3)
    eich = EichProfile(lambda_q=lambda_q, S=spreading, x_sep=r_osp)
    q_peak = float(q_fit[0] / eich.evaluate(r_fit[0]))

    def q_parallel_fn(x_m):
        return q_peak * eich.evaluate(r_target + np.asarray(x_m, dtype=float))

    info = {
        "mode": "eich",
        "R_osp_m": r_osp,
        "R_dimes_m": r_target,
        "lambda_q_target_mm": lambda_q * 1e3,
        "S_target_mm": float(spreading_mm),
        "q_parallel_peak_MW_m2": q_peak / 1e6,
        "fit_probes": [row["probe"] for row in fit_rows],
        "anchor_probe": fit_rows[0]["probe"],
        "anchor_q_parallel_MW_m2": float(q_fit[0] / 1e6),
        "description": (
            f"Eich radial SOL fit ({', '.join(row['probe'] for row in fit_rows)} + EFIT OSP): "
            f"lambda_q={lambda_q * 1e3:.1f} mm, S={spreading_mm:g} mm, "
            f"q_par,peak={q_peak / 1e6:.1f} MW/m2"
        ),
    }
    return q_parallel_fn, info
