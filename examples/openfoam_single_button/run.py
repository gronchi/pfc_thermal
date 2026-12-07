"""Generate/run a 3D stepped-button OpenFOAM case from shared geometry parameters."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
import re
import numpy as np
from pfc_thermal import DiMESHeadGeometry, DiMESHeadSolver, RearSupport
from pfc_thermal.dimes_head.cli import add_geometry_arguments, geometry_from_args
from pfc_thermal.dimes_head.openfoam import FoamButtonSettings, generate_button_case
from pfc_thermal.dimes_head.openfoam_run import run_openfoam_case


def read_means(case, zone):
    files = sorted((case/"postProcessing"/f"mean_{zone}").glob("*/volFieldValue.dat"))
    if not files:
        raise FileNotFoundError(f"Run solidFoam first: no mean_{zone} output")
    rows = {}
    for file in files:
        for line in file.read_text().splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                numbers = [float(v) for v in line.replace("(", " ").replace(")", " ").split()]
                rows[numbers[0]] = numbers[-1]
    return np.asarray(sorted(rows)), np.asarray([rows[t] for t in sorted(rows)])


def compare(case, g, physics):
    sample, holder = physics.materials()
    started = perf_counter()
    s = DiMESHeadSolver(g, spacing_mm=2.0, sample_spacing_mm=0.25, dz_mm=0.5, surface_dz_mm=0.125,
                         h_side=physics.h_side, h_lip=physics.h_lip,
                         T_vessel=physics.T_vessel, T_rear=physics.T_rear,
                         sample_material=sample, holder_material=holder,
                         supports=[RearSupport("Ta foil", physics.G_ta, physics.T_rear),
                                   RearSupport("ceramic", physics.G_ceramic, physics.T_rear),
                                   RearSupport("thermocouple", physics.G_thermocouple, physics.T_rear)])
    meshed = perf_counter()
    source = lambda t: physics.q_parallel if t <= physics.pulse_time else 0.
    r = s.solve(t_total=physics.end_time, dt=physics.dt, q_parallel=source,
                 alpha_deg=physics.alpha_deg, T_initial=physics.T_initial)
    solved = perf_counter()
    py_w = np.average(r.temperatures[:,s.is_sample], weights=s.volumes[s.is_sample], axis=1)
    py_g = np.average(r.temperatures[:,~s.is_sample], weights=s.volumes[~s.is_sample], axis=1)
    t, of_w = read_means(case, "tungsten")
    tg, of_g = read_means(case, "graphite")
    if t[-1] < physics.end_time-physics.dt*.1:
        raise ValueError("OpenFOAM output is incomplete")
    if t[0] < r.time[0] or t[-1] > r.time[-1]+1e-9:
        raise ValueError("OpenFOAM times do not match the generated case")
    py_w_at = np.interp(t, r.time, py_w)
    py_g_at = np.interp(t, r.time, py_g)
    of_g_at = np.interp(t, tg, of_g)
    with (case/"comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", "OpenFOAM_mean_W_K", "Python_mean_W_K", "delta_W_K",
                         "OpenFOAM_mean_C_K", "Python_mean_C_K", "delta_C_K"])
        writer.writerows(zip(t, of_w, py_w_at, py_w_at-of_w, of_g_at, py_g_at, py_g_at-of_g_at))
    manifest = json.loads((case/"case_manifest.json").read_text())
    of_power = sum(v["input_power_W"] for v in manifest["patches"].values())
    py_power = float(np.sum(s.faces[:,1]*s.incident(physics.q_parallel, physics.alpha_deg)))
    incoming = s.faces[:,1]*s.incident(physics.q_parallel, physics.alpha_deg)
    of_w_power = sum(v["input_power_W"] for name,v in manifest["patches"].items() if "tungsten" in name)
    summary = dict(max_mean_W_difference_K=float(abs(py_w_at-of_w).max()),
                    max_mean_C_difference_K=float(abs(py_g_at-of_g_at).max()),
                    OpenFOAM_input_power_W=of_power, Python_input_power_W=py_power,
                    OpenFOAM_W_input_power_W=of_w_power,
                    Python_W_input_power_W=float(incoming[s.is_sample[s.fc]].sum()),
                    Python_energy_residual_J=float(abs(r.energy_balance_error).max()),
                    physical_duration_s=physics.end_time, dt_s=physics.dt,
                    Python_cells=len(s.volumes), OpenFOAM_cells=manifest["cells"],
                    Python_mesh_s=meshed-started, Python_solve_s=solved-meshed,
                    note="Matched constants/inputs, different tetrahedral and Cartesian meshes; refine both before interpreting differences.")
    log = case/"log.solidFoam"
    if log.exists():
        timing = re.findall(r"ExecutionTime\s*=\s*([0-9.eE+-]+)\s*s\s+ClockTime\s*=\s*([0-9.eE+-]+)\s*s", log.read_text(errors="replace"))
        if timing:
            summary["OpenFOAM_execution_s"], summary["OpenFOAM_clock_s"] = map(float,timing[-1])
    (case/"comparison_summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, name, reference, python in ((axes[0], "Tungsten button", of_w, py_w_at),
                                        (axes[1], "Graphite head", of_g_at, py_g_at)):
        ax.plot(t, reference, label="OpenFOAM", color="#244b70")
        ax.plot(t, python, "--", label="Python, matched constants", color="#d97b32")
        ax.set(xlabel="Time [s]", ylabel="Volume-mean temperature [K]", title=name)
        ax.grid(alpha=.2)
        ax.legend()
    fig.tight_layout()
    fig.savefig(case/"comparison.png", dpi=180)
    plt.close(fig)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_geometry_arguments(p)
    p.add_argument("--case", type=Path, default=Path(__file__).resolve().parent / "output" / "default")
    p.add_argument("--sample-size-mm", type=float, default=None)
    p.add_argument("--holder-size-mm", type=float, default=None)
    p.add_argument("--duration", type=float)
    p.add_argument("--pulse-time", type=float)
    p.add_argument("--dt", type=float)
    p.add_argument("--q-parallel-mw-m2", type=float)
    p.add_argument("--alpha-deg", type=float)
    p.add_argument("--h-side", type=float)
    p.add_argument("--h-lip", type=float)
    p.add_argument("--ta-conductance", type=float, help="Effective total W/K, including contacts")
    p.add_argument("--ceramic-conductance", type=float)
    p.add_argument("--thermocouple-conductance", type=float)
    p.add_argument("--foam-bin", type=Path)
    p.add_argument("--run", action="store_true")
    p.add_argument("--strict-mesh", action="store_true", help="Also require extended -allGeometry checks; sharp-rim tetrahedra may fail these")
    p.add_argument("--compare", action="store_true")
    p.add_argument("--reuse", action="store_true", help="Run/compare an unchanged, already generated case")
    args = p.parse_args()
    manifest = None
    if args.reuse:
        manifest = json.loads((args.case/"case_manifest.json").read_text())
        if args.geometry_json is None:
            args.geometry_json = args.case/"geometry.json"
    try:
        g = geometry_from_args(args)
        values = dict(manifest["physics"]) if manifest else asdict(FoamButtonSettings())
        for option, field, factor in (("duration","end_time",1), ("pulse_time","pulse_time",1),
            ("dt","dt",1), ("q_parallel_mw_m2","q_parallel",1e6), ("alpha_deg","alpha_deg",1),
            ("h_side","h_side",1), ("h_lip","h_lip",1), ("ta_conductance","G_ta",1),
            ("ceramic_conductance","G_ceramic",1), ("thermocouple_conductance","G_thermocouple",1)):
            value = getattr(args, option)
            if value is not None:
                values[field] = value*factor
        settings = FoamButtonSettings(**values)
        if manifest:
            if asdict(g) != manifest["geometry"] or asdict(settings) != manifest["physics"]:
                p.error("Changed inputs require a fresh --case directory; --reuse cannot mix old results and new settings")
            for option, field in (("sample_size_mm", "sample_size_m"), ("holder_size_mm", "holder_size_m")):
                if getattr(args,option) is not None and not np.isclose(getattr(args,option)*1e-3, manifest[field]):
                    p.error("Changed mesh sizes require a fresh --case directory")
        else:
            manifest = generate_button_case(args.case, g, settings,
                sample_size=(args.sample_size_mm if args.sample_size_mm is not None else .5)*1e-3,
                holder_size=(args.holder_size_mm if args.holder_size_mm is not None else 2.)*1e-3)
    except (ValueError, TypeError, OSError) as error:
        p.error(str(error))
    print(f"Case: {args.case.resolve()}; cells: {manifest['cells']}", flush=True)
    if args.run:
        run_openfoam_case(args.case, args.foam_bin, strict_mesh=args.strict_mesh)
    if args.compare:
        compare(args.case, g, settings)


if __name__ == "__main__":
    main()
