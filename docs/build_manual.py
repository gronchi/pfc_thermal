"""Generate vector figures and build the PFC Thermal PDF manual with pdfLaTeX and Biber."""

from pathlib import Path
import os
import shutil
import subprocess
DOC = Path(__file__).resolve().parent


def build():
    for name in ("pdflatex", "biber"):
        if shutil.which(name) is None:
            raise SystemExit(f"Required executable not found: {name}")
    directory = DOC / "_build"
    directory.mkdir(exist_ok=True)
    for name in ("manual.aux", "manual.bbl", "manual.bcf", "manual.blg",
                 "manual.log", "manual.out", "manual.run.xml", "manual.toc"):
        (directory / name).unlink(missing_ok=True)
    print("Generating geometry schematics", flush=True)
    subprocess.run([os.sys.executable, str(DOC / "make_figures.py")],
                   cwd=DOC, check=True)
    shutil.copy2(DOC / "references.bib", directory / "references.bib")

    environment = os.environ.copy()
    environment["TEXINPUTS"] = os.pathsep.join((
        str(directory), str(DOC), str(DOC / "figures"), environment.get("TEXINPUTS", ""),
    ))
    version = subprocess.run(["pdflatex", "--version"], capture_output=True,
                             text=True, errors="replace", check=True).stdout
    latex = ["pdflatex"]
    if "MiKTeX" in version:
        latex.append("--disable-installer")
    latex += ["-interaction=nonstopmode", "-halt-on-error", "-file-line-error",
              f"-output-directory={directory}", "manual.tex"]
    commands = [(latex, DOC), (["biber", "manual"], directory),
                (latex, DOC), (latex, DOC), (latex, DOC)]
    for command, cwd in commands:
        print(f"Running: {' '.join(command)} in {cwd}", flush=True)
        result = subprocess.run(command, cwd=cwd, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                errors="replace", env=environment)
        if result.returncode:
            print(result.stdout)
            raise SystemExit(f"Command failed with code {result.returncode}")

    log = (directory / "manual.log").read_text(errors="replace")
    unresolved = ("There were undefined references",
                  "There were undefined citations", "Please (re)run Biber",
                  "Rerun to get cross-references right")
    if any(message in log for message in unresolved):
        raise SystemExit("Unresolved references; destination PDF was not replaced.")
    for line in log.splitlines():
        if "Warning:" in line or "Overfull" in line:
            print(line)
    shutil.copyfile(directory / "manual.pdf", DOC / "manual.pdf")
    print(f"Successfully built: {DOC / 'manual.pdf'}")


if __name__ == "__main__":
    build()
