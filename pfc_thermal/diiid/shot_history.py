"""Fetch and cache full-shot DIII-D Langmuir probe and EFIT magnetic-field histories."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Union

import numpy as np

from .diagnostics.efit import DIMES_R_NOMINAL, DIMES_Z_NOMINAL, EFITFetcher
from .diagnostics.langmuir import LangmuirFetcher

# Bump whenever the stored array conventions change (v2: COCOS-invariant EFIT BR/BZ).
CACHE_SCHEMA_VERSION = 2


def _cache_matches(raw, *, shot: int, probes: list[str], r_m: float, z_m: float,
                   efit_tree: Optional[str], gamma_sheath: float, q_source: str) -> bool:
    """Return True only when cached metadata matches every requested fetch parameter."""
    if "cache_metadata" not in raw.files:
        return False
    try:
        meta = json.loads(str(raw["cache_metadata"].item()))
    except (ValueError, TypeError):
        return False
    if (
        meta.get("schema_version") != CACHE_SCHEMA_VERSION
        or meta.get("shot") != int(shot)
        or list(meta.get("probes", ())) != probes
        or str(meta.get("q_source")) != str(q_source)
        or not np.isclose(float(meta.get("r_m", np.nan)), float(r_m), rtol=0.0, atol=1e-9)
        or not np.isclose(float(meta.get("z_m", np.nan)), float(z_m), rtol=0.0, atol=1e-9)
        or not np.isclose(float(meta.get("gamma_sheath", np.nan)), float(gamma_sheath), rtol=1e-9, atol=1e-12)
    ):
        return False
    cached_tree = meta.get("efit_tree")
    if efit_tree is not None and cached_tree != efit_tree and str(raw["tree"].item()) != efit_tree:
        return False
    if efit_tree is None and cached_tree is not None:
        return False
    return True


def fetch_shot_history(
    shot: int,
    probes: Sequence[str],
    r_m: float = DIMES_R_NOMINAL,
    z_m: float = DIMES_Z_NOMINAL,
    cache_path: Optional[Union[str, Path]] = None,
    refresh: bool = False,
    server: Optional[str] = None,
    efit_tree: Optional[str] = None,
    gamma_sheath: float = 7.0,
    q_source: str = "computed",
) -> Dict[str, object]:
    """Fetch or reload full-shot Langmuir probe parallel flux and EFIT B(R, Z, t).

    When ``cache_path`` exists and ``refresh`` is False, reloads the cached
    ``.npz`` archive only if its embedded ``cache_metadata`` matches the
    requested shot, probes, ``(r_m, z_m)``, ``efit_tree``, ``gamma_sheath``,
    and ``q_source``; otherwise re-fetches from MDSplus and refreshes the cache.
    """
    probe_list = list(probes)
    if not probe_list:
        raise ValueError("probes must contain at least one probe label")

    cache = Path(cache_path) if cache_path is not None else None
    if cache is not None and not refresh and cache.exists():
        with np.load(cache) as raw:
            if _cache_matches(
                raw,
                shot=shot,
                probes=probe_list,
                r_m=r_m,
                z_m=z_m,
                efit_tree=efit_tree,
                gamma_sheath=gamma_sheath,
                q_source=q_source,
            ):
                return {key: raw[key].copy() for key in raw.files}

    lang = LangmuirFetcher(shot, server=server, gamma_sheath=gamma_sheath, q_source=q_source)
    fetched = lang.fetch_probes(probes=probe_list)
    missing = [label for label in probe_list if label not in fetched]
    if missing:
        raise RuntimeError(f"Shot {shot}: requested probes not found in LANGMUIR tree: {missing}")

    efit = EFITFetcher(shot, tree=efit_tree, server=server).fetch()
    field = []
    for t_ms in efit.gtime:
        b = efit.calculate_bfield(r_m, z_m, t_ms)
        field.append([b["BR"], b["Bt"], b["BZ"]])

    metadata = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "shot": int(shot),
        "probes": probe_list,
        "r_m": float(r_m),
        "z_m": float(z_m),
        "efit_tree": efit_tree,
        "gamma_sheath": float(gamma_sheath),
        "q_source": str(q_source),
    }
    payload: Dict[str, object] = {
        "field_time": np.asarray(efit.gtime, dtype=float) * 1e-3,
        "field": np.asarray(field, dtype=float),
        "tree": str(efit.tree),
        "cache_metadata": json.dumps(metadata, sort_keys=True),
    }
    if len(probe_list) == 1:
        data = fetched[probe_list[0]]
        payload["probe_time"] = np.asarray(data["time_ms"], dtype=float) * 1e-3
        payload["parallel"] = np.asarray(data["q_parallel_W_m2"], dtype=float)
        if "r" in data and "z" in data:
            payload["probe_RZ"] = np.array([float(data["r"]), float(data["z"])], dtype=float)
    else:
        payload["probes"] = np.asarray(probe_list)
        for label in probe_list:
            data = fetched[label]
            payload[f"probe_{label}_time"] = np.asarray(data["time_ms"], dtype=float) * 1e-3
            payload[f"probe_{label}_parallel"] = np.asarray(data["q_parallel_W_m2"], dtype=float)
            if "r" in data and "z" in data:
                payload[f"probe_{label}_RZ"] = np.array([float(data["r"]), float(data["z"])], dtype=float)

    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **payload)
    return payload
