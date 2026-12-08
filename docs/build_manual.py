"""Build the standalone manual (docs/manual.pdf) with pdfLaTeX and BibTeX.

The auxiliary files go to a temporary directory, removed afterward; pass
``--keep DIR`` to keep them (e.g. to inspect the full LaTeX log).
"""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

DOCS = Path(__file__).resolve().parent


def package_version() -> str:
    """Return the package version from ``pfc_thermal.__version__`` or installed metadata."""
    try:
        import sys
        sys.path.insert(0, str(DOCS.parent))
        from pfc_thermal import __version__
        return str(__version__)
    except Exception:
        try:
            from importlib.metadata import version
            return version("pfc-thermal")
        except Exception:
            return "(development)"


def _compile(output: Path):
    for exe in ("pdflatex", "bibtex"):
        if shutil.which(exe) is None:
            raise SystemExit(f"Required executable not found: {exe}")

    shutil.copy2(DOCS / "references.bib", output / "references.bib")
    environment = os.environ.copy()
    environment["MIKTEX_CORE_USERLOGDIRECTORY"] = str(output)
    environment["TEXINPUTS"] = os.pathsep.join((str(output), str(DOCS), environment.get("TEXINPUTS", "")))
    environment["BIBINPUTS"] = os.pathsep.join((str(output), str(DOCS), environment.get("BIBINPUTS", "")))

    pdflatex = shutil.which("pdflatex")
    ver_check = subprocess.run(
        [pdflatex, "--version"], stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, errors="replace", env=environment,
    )
    latex_cmd = [pdflatex]
    if "MiKTeX-pdfTeX" in ver_check.stdout:
        latex_cmd.extend(["--miktex-disable-maintenance", "--miktex-disable-diagnose"])

    ver_str = package_version()
    safe_ver = re.sub(r"[^0-9A-Za-z.+-]", "", ver_str)
    latex_cmd.extend([
        "-interaction=nonstopmode", "-halt-on-error", "-file-line-error",
        f"-output-directory={output}", "-jobname=manual",
        rf"\def\pfcversion{{{safe_ver}}}\input{{manual.tex}}",
    ])

    steps = [
        (latex_cmd, DOCS),
        ([shutil.which("bibtex"), "manual"], output),
        (latex_cmd, DOCS),
        (latex_cmd, DOCS),
    ]
    for command, cwd in steps:
        result = subprocess.run(
            command, cwd=cwd, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, errors="replace", env=environment,
        )
        if result.returncode:
            print(result.stdout)
            raise SystemExit(result.returncode)

    log = (output / "manual.log").read_text(errors="replace")
    unresolved = ("There were undefined references", "There were undefined citations", "Rerun to get")
    if any(msg in log for msg in unresolved):
        raise SystemExit("Unresolved LaTeX references or citations; destination PDF was not replaced.")
    for line in log.splitlines():
        if "Warning:" in line or "Overfull" in line:
            print(line)

    shutil.copyfile(output / "manual.pdf", DOCS / "manual.pdf")
    print(f"Built {DOCS / 'manual.pdf'} (version {ver_str})")


def build(keep=None):
    if keep is not None:
        keep = Path(keep)
        keep.mkdir(parents=True, exist_ok=True)
        _compile(keep.resolve())
        return
    with tempfile.TemporaryDirectory(prefix="pfc-thermal-manual-") as tmp:
        _compile(Path(tmp))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--keep", metavar="DIR", help="keep the LaTeX auxiliary files in DIR")
    build(parser.parse_args().keep)
