"""Run installed OpenFOAM binaries without changing HOME or global settings."""
import os
from pathlib import Path
import shutil
import subprocess
import re


def openfoam_environment(bin_directory=None, solver="solidFoam"):
    env = os.environ.copy()
    if bin_directory is None:
        executable = shutil.which(solver)
        if executable:
            bin_directory = Path(executable).parent
        elif os.name == "nt":
            base = Path(env.get("APPDATA", ""))/"Keysight/OpenFOAM"
            candidates = sorted(base.glob(f"v*/msys64/home/ofuser/OpenFOAM/OpenFOAM-v*/platforms/*/bin/{solver}.exe"))
            if candidates:
                bin_directory = candidates[-1].parent
    if bin_directory is None:
        raise FileNotFoundError(f"{solver} not found. Load the OpenFOAM environment.")
    directory = Path(bin_directory).resolve()
    if os.name == "nt":
        project = directory.parents[2]
        env.update(WM_PROJECT="OpenFOAM", WM_PROJECT_DIR=str(project),
                    WM_PROJECT_VERSION=project.name.replace("OpenFOAM-", ""),
                    FOAM_LIBBIN=str(directory.parent/"lib"), FOAM_ETC=str(project/"etc"))
        env["PATH"] = os.pathsep.join(map(str, [directory, directory.parent/"lib",
                                                directory.parent/"lib/mpi"]))+os.pathsep+env.get("PATH", "")
    return directory, env


def run_openfoam_case(case, bin_directory=None, strict_mesh=False):
    directory, env = openfoam_environment(bin_directory)
    case = Path(case).resolve()
    checks = ["-allTopology"]+(["-allGeometry"] if strict_mesh else [])
    for command, options in (("checkMesh", checks), ("solidFoam", [])):
        executable = directory/(command+(".exe" if os.name == "nt" else ""))
        if not executable.exists():
            raise FileNotFoundError(executable)
        log = case/(f"log.{command}.strict" if command == "checkMesh" and strict_mesh else f"log.{command}")
        print(f"Running {command}; log: {log}", flush=True)
        with log.open("wb") as stream:
            result = subprocess.run([str(executable), "-case", case.as_posix(), *options],
                                      cwd=case, env=env, stdout=stream, stderr=subprocess.STDOUT)
        contents = log.read_text(errors="replace")
        if result.returncode or (command == "checkMesh" and re.search(r"Failed\s+\d+\s+mesh checks", contents)):
            tail = "\n".join(contents.splitlines()[-35:])
            raise RuntimeError(f"{command} failed ({result.returncode}):\n{tail}")
    return case/"log.solidFoam"
