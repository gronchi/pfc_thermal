# PFC Thermal documentation

[Read the PDF manual](manual.pdf) or [edit its TeX source](manual.tex). The manual covers the actual load projection, materials, boundary laws, finite-volume discretization, time integration, API conventions, and analytical checks.
The manual describes the development branch's current implementation.
Its coupled-head section covers the parametric stepped button, perpendicular
heat flux and shadowing, solved graphite, ceramic/Ta/thermocouple rear paths,
PyVista views, and the synchronized OpenFOAM example. Figure 4 explains the
original 3D finite-volume method in a plan view; it is not a separate 2D solver.
Its CAD chapter covers STEP import and imprinting, face laws, units (mm),
the tetrahedral finite-element discretization, interface coupling, the
fixed-temperature holder underside, and the WEST verification results; see
[examples/west_sample_cad/run.py](../examples/west_sample_cad/run.py). The
[MOOSE backend plan](moose_backend_plan.md) records why the CAD solve stays in
Python for now and how a MOOSE backend would be added and verified.
Its liquid-metal CPS section explains regularized fusion, mixture properties,
Hertz--Knudsen evaporation, empirical shielding, coupled divertlet pressure,
and local capillary dryout. It includes a runnable setup, diagnostic units,
correlation sources, and the limits of these reduced models.

The [API reference](source/api.rst) covers shot histories, multi-button and WEST models, CAD meshes and visualization.

For a first run, see the [quickstart](source/quickstart.rst). The [examples guide](../examples/README.md) lists Python scripts and OpenFOAM cases.

## Optional dependencies

| Task | Installation |
| --- | --- |
| Run the test suite | `python -m pip install -e ".[dev]"` |
| Build the HTML documentation | `python -m pip install -e ".[docs]"`. The separate PDF build also uses pdfLaTeX and Biber. |
| Use the algebraic multigrid preconditioner | `python -m pip install -e ".[accelerate]"` |
| Fetch live DIII-D data | Install the MDSplus Python client through `.[diiid]` or the MDSplus distribution. Live queries require access to the DIII-D server. |
| Render interactive 3D views | `python -m pip install -e ".[render]"` |
| Export an interactive view to HTML | `python -m pip install -e ".[render-web]"` |
| Generate the single-button OpenFOAM mesh | `python -m pip install -e ".[openfoam]"`. Running the case also requires OpenFOAM. |
| Run the WEST CAD example | `python -m pip install -e ".[cad]"` with Python 3.11 or newer. Install `.[cad,render-web]` for the example's section views. |

## Build the Sphinx site

From the repository root, install the documentation extra and build the HTML pages.

```bash
python -m pip install -e ".[docs]"
python -m sphinx -M html docs/source docs/build -W
```

Open `docs/build/html/index.html`. From this directory, `make html` on Unix or
`make.bat html` on Windows produces the same site. Edit the
[Sphinx sources](source/index.rst) to update the guides and API reference.

## Build the PDF manual

The manual entry point is [manual.tex](manual.tex), with the coupled-head chapter in
[coupled_button.tex](coupled_button.tex) and the CAD finite-element chapter in
[cad_fem.tex](cad_fem.tex).

Install the package and run this from the repository root:

```bash
python -m pip install -e .
python docs/build_manual.py
```

The build requires Matplotlib (included in the package dependencies), pdfLaTeX, and Biber. `build_manual.py` first regenerates five schematics using [make_figures.py](make_figures.py), then runs pdfLaTeX and Biber in `docs/_build/`. It checks for unresolved references before replacing `manual.pdf`. If the build fails, inspect `docs/_build/manual.log` and the console output. The build folder contains auxiliary files and can be removed after a successful build.

| Diagram | What it explains | Formats |
| --- | --- | --- |
| [Sample plan view](figures/geometry_plan.pdf) | Radial/toroidal coordinates and circular/rectangular dimensions | PDF |
| [Tilt projection](figures/tilt_projection.pdf) | Incoming-field direction, positive tilt, rooftop signs, and load projection | PDF |
| [Thermal boundaries](figures/thermal_boundaries.pdf) | Top input/radiation, side and bottom exchange, gap contact | PDF |
| [Finite volumes](figures/finite_volume.pdf) | Circular cut cells, area centroids, and face-temperature reconstruction | PDF |
| [Stepped button section](figures/button_section.pdf) | Neck/body diameters, retaining lip, embedded depths, incline and rear heat paths | PDF |

The PDF figures remain vector graphics in the compiled manual. All five figures are generated from code, so rerunning the build keeps them consistent with the TeX.

Current verification checks are in the test suite; run them with `python -m pytest -q`.

Bibliography data are in [references.bib](references.bib). The tungsten and graphite property references, plasma-boundary background, and Eich profile source were checked against primary or publisher-hosted material for this revision.
