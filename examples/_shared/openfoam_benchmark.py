"""Run a benchmark from its input template in examples/<example>/output."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from pfc_thermal.dimes_head.openfoam_run import openfoam_environment


EXAMPLES = Path(__file__).resolve().parents[1]
SOLVERS = {
    "openfoam_constant_properties": "laplacianFoam",
    "openfoam_radiation_benchmark": "laplacianFoam",
    "openfoam_dimes_holder": "solidFoam",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", choices=SOLVERS)
    args = parser.parse_args()
    source = EXAMPLES / args.example
    case = source / "output"
    solver = SOLVERS[args.example]
    directory, env = openfoam_environment(solver=solver)
    for name in ("0", "constant", "system"):
        shutil.copytree(source / name, case / name, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("polyMesh"))
    for command in ("blockMesh", solver):
        log = case / f"log.{command}"
        print(f"Running {command} in {case}", flush=True)
        with log.open("wb") as stream:
            result = subprocess.run([str(directory / command), "-case", case.as_posix()],
                                    cwd=case, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise SystemExit(f"{command} failed with exit code {result.returncode}. See {log}")
    comparison = source / "compare.py"
    subprocess.run([sys.executable, "-X", "utf8", str(comparison)], check=True)


if __name__ == "__main__":
    main()
