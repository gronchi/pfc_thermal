"""Measured nearby-probe load and local EFIT context for a head flux snapshot.

This is a local uniform-load estimate, independent of the thermal solver.
It does not reconstruct an IRTV/SMITER radial heat-flux profile.
"""
from pathlib import Path
import json
import numpy as np

from .diagnostics.efit import EFITFetcher, DIMES_R_NOMINAL, DIMES_Z_NOMINAL
from .diagnostics.langmuir import LangmuirFetcher, DEFAULT_SHELF_PROBES
from .processing import probe_coverage, interpolate_at_position


def fetch_head_snapshot(shot=187181, time_ms=3400., window_ms=1.,
                        server=None, tree=None,
                        gamma=7., q_source="computed", allow_distant_probes=False,
                        r_dimes=DIMES_R_NOMINAL, z_dimes=DIMES_Z_NOMINAL):
    """Fetch a centered probe sample window and nearest EFIT equilibrium.

    Empty windows and unacceptable probe coverage raise; no synthetic fallback.
    The returned JSON-compatible record includes source samples and coordinates.
    B has components (+R, +phi, +Z); power travels along its downward direction.
    """
    from .configuration import resolve_settings
    settings = resolve_settings(server=server, efit_tree=tree)
    server, tree = settings.server, settings.efit_tree
    if not np.isfinite(time_ms) or not np.isfinite(window_ms) or window_ms <= 0:
        raise ValueError("Time must be finite and window_ms must be positive")
    start, end = time_ms-window_ms/2, time_ms+window_ms/2
    lang = LangmuirFetcher(shot, server=server, gamma_sheath=gamma, q_source=q_source)
    lang.fetch_probes(probes=DEFAULT_SHELF_PROBES)
    rows, samples = [], []
    for label, data in lang.data.items():
        mask = ((data["time_ms"] >= start) & (data["time_ms"] < end)
                & np.isfinite(data["q_parallel_W_m2"]))
        if not np.any(mask):
            continue
        rows.append(dict(probe=label, R_m=float(data["r"]), Z_m=float(data["z"]),
                         q_parallel_W_m2=float(np.mean(data["q_parallel_W_m2"][mask])),
                         sample_count=int(mask.sum()), q_source=data["q_source"],
                         mds_index=int(data["mds_index"])))
        for t, q in zip(data["time_ms"][mask], data["q_parallel_W_m2"][mask]):
            samples.append(dict(probe=label, time_ms=float(t), q_parallel_W_m2=float(q)))
    rows.sort(key=lambda row: row["R_m"])
    if not rows:
        raise RuntimeError("No finite shelf-probe samples in the requested time window")
    radii = np.array([row["R_m"] for row in rows])
    coverage = probe_coverage(radii, [row["Z_m"] for row in rows],
                              [row["probe"] for row in rows], r_dimes, z_dimes,
                              allow_distant=allow_distant_probes)
    q = float(interpolate_at_position(radii, [row["q_parallel_W_m2"] for row in rows],
                                      coverage, r_dimes))
    efit = EFITFetcher(shot, tree=tree, server=server).fetch()
    if not efit.gtime.min() <= time_ms <= efit.gtime.max():
        raise ValueError("Requested time lies outside the EFIT record")
    b = efit.calculate_bfield(r_dimes, z_dimes, time_ms)
    magnetic = np.array([b["BR"], b["Bt"], b["BZ"]], dtype=float)
    if not np.all(np.isfinite(magnetic)) or magnetic[2] == 0:
        raise ValueError("EFIT field must be finite and intersect the horizontal head")
    incoming = magnetic/np.linalg.norm(magnetic)*(-np.sign(magnetic[2]))

    # AEQDSK strike data carry their own time axis, which need not equal GTIME.
    from .configuration import import_mdsplus
    MDSplus = import_mdsplus()
    conn = MDSplus.Connection(server)
    try:
        conn.openTree(tree, shot)
        path = r"\TOP.RESULTS.AEQDSK:"
        strike_time = np.asarray(conn.get(f"dim_of({path}RVSOUT)").data(), float).ravel()
        strike_r = np.asarray(conn.get(path+"RVSOUT").data(), float).ravel()
        strike_z = np.asarray(conn.get(path+"ZVSOUT").data(), float).ravel()
        if not (len(strike_time) == len(strike_r) == len(strike_z)):
            raise ValueError("Strike-point time and coordinate arrays differ in length")
        if not strike_time.min() <= time_ms <= strike_time.max():
            raise ValueError("Requested time lies outside the strike-point record")
        index = int(np.argmin(abs(strike_time-time_ms)))
        strike = dict(R_m=float(strike_r[index]), Z_m=float(strike_z[index]),
                      time_ms=float(strike_time[index]),
                      radius_offset_m=float(strike_r[index]-r_dimes),
                      nodes=[path+"RVSOUT", path+"ZVSOUT"],
                      display="Constant-R projection onto local head; not a traced separatrix")
        if not all(np.isfinite(strike[k]) for k in ("R_m", "Z_m", "time_ms")) or strike["R_m"] <= 0:
            raise ValueError("No valid outer strike-point coordinates")
    finally:
        conn.closeAllTrees()
    return dict(schema_version=1, shot=int(shot), target_time_ms=float(time_ms),
                window_ms=[float(start), float(end)], efit_tree=tree,
                dimes=dict(R_m=float(r_dimes), Z_m=float(z_dimes)),
                load=dict(q_parallel_W_m2=q, gamma=float(gamma), requested_q_source=q_source,
                          source_probes=coverage.source_probes,
                          nearest_distance_m=float(coverage.nearest_distance_m),
                          extrapolated=bool(coverage.extrapolated),
                          spatial_model="Uniform local load over head; no radial profile reconstruction"),
                field=dict(time_ms=float(b["time_ms"]), alpha_B_deg=float(b["alpha_B_deg"]),
                           B_R_phi_Z_T=magnetic.tolist(), incoming_direction=incoming.tolist(),
                           helicity=int(efit.helicity(time_ms))),
                outer_strike_point=strike, probe_window=rows, source_samples=samples)


def save_head_snapshot(snapshot, path):
    """Save the measured inputs for explicit offline reuse."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot, indent=2, allow_nan=False)+"\n", encoding="utf-8")
