# Examples

Install the package from the repository root with `python -m pip install -e .`,
then run a script as `python examples/heat_flux_profiles/run.py`. The standalone
Python examples write figures or tables to `examples/<example>/output/`; rerunning them
may replace those files. The sample calculations use illustrative inputs; the shot examples identify their measured inputs.

| Script | Demonstrates |
| --- | --- |
| [`dimes_tilted_head/run.py`](dimes_tilted_head/run.py) | Circular tungsten head with a 5° toroidal tilt, dimensioned geometry schematic, and 3D temperature plots. |
| [`square_vs_circular/run.py`](square_vs_circular/run.py) | Circular and rectangular thermal domains. |
| [`rectangular_tungsten_sample/run.py`](rectangular_tungsten_sample/run.py) | Rectangular coupon, radiation, fixed contact, and gap-contact variants. |
| [`heat_flux_profiles/run.py`](heat_flux_profiles/run.py) | Uniform, Gaussian, SOL exponential, and Eich radial loads. |
| [`conduction_sensitivity/run.py`](conduction_sensitivity/run.py) | Sensitivity to graphite contact conductance. |
| [`gap_closure_and_calibration/run.py`](gap_closure_and_calibration/run.py) | Gap-contact approximation and fitting a constant contact conductance. |
| [`langmuir_time_series/run.py`](langmuir_time_series/run.py) | Synthetic time-varying probe data, heating and cooling, and CSV/NPZ export. |
| [`liquid_lithium_cps/run.py`](liquid_lithium_cps/run.py) | Compare tungsten and liquid lithium columns (starting at 500 K), then plot evaporation, vapor shielding, and divertlet cavity diagnostics for a CPS composite sample. |
| [`dimes_1_button/run.py`](dimes_1_button/run.py) | Single stepped 15° tungsten button in a 50 mm graphite head: 2D dimensioned button section and coupled 3D thermal solve (Matplotlib & PyVista). |
| [`dimes_7_buttons/run.py`](dimes_7_buttons/run.py) | Shot 187181 seven-button DiMES head: surface heat flux (Eich profile + optical shadowing) and finite-volume transient thermal history. |
| [`dimes_7_buttons_cad/run.py`](dimes_7_buttons_cad/run.py) | Shot 187181 seven-button DiMES head: adaptive Gmsh tetrahedral CAD/FEM thermal simulation with 3D PyVista temperature and mesh sections. |
| [`west_sample/run.py`](west_sample/run.py) | WEST head layout (11.8 × 11.8 × 5 mm square + stepped 6/8 mm tungsten button, −5° tilt): 2D geometry inspection plot, full DIII-D shot 207739 discharge with melting-point marker and heat-flux subplot, and decoupled 3D/axisymmetric thermal solvers. |
| [`west_sample_cad/run.py`](west_sample_cad/run.py) | Coupled 4-part tetrahedral CAD/FEM simulation for the WEST head on the full shot 207739 discharge with 2D geometry inspection, melting-point and heat-flux history plot, and radial/tangential PyVista section cuts. |

The one-button, seven-button and WEST scripts use configuration constants at
the top of each `run.py`. Set the geometry, mesh sizes and rendering options
there. The seven-button examples use DIII-D probe and EFIT histories. Use
`REFRESH_DATA = True` to fetch new data and `REUSE_MESH = False` to regenerate
a CAD mesh after changing geometry or resolution.

A CSV with `time` in seconds and direct field-aligned `q_parallel` in W/m² can
be loaded directly. Save the [quickstart sample data](../docs/source/quickstart.rst#heating-and-cooldown-from-csv) as `discharge_q_parallel.csv` before running this example.

```python
from pfc_thermal import PFCSimulation, load_langmuir_time_series

source = load_langmuir_time_series(
    "discharge_q_parallel.csv",
    alpha_B_deg=2.0,
)
result = PFCSimulation(plasma_source=source).run(t_total=0.8, dt=0.01)
```

Times beyond the end of the CSV receive zero load, so extending `t_total`
past the last row models post-pulse cooling. Resolve each actual discharge
transition with the time step and check convergence.

Configure live DIII-D access before running shot examples in any of three ways:
set the `MDS_SERVER` environment variable, create `~/.config/pfc_thermal/local_settings.py`
(outside git, recommended across machines), or copy
`pfc_thermal/diiid/local_settings.example.py` to the git-ignored
`pfc_thermal/diiid/local_settings.py`. Retrieved shot data and other generated
files go under `examples/<example>/output/` and are not bundled as inputs.

## OpenFOAM comparisons

Each OpenFOAM example writes under `examples/<example-name>/output/`.
The three rectangular benchmarks put their mesh, saved times, probe data and
comparison plot directly in that folder. The single-button example groups its
default case and named geometry or mesh variants in the same example folder.

For the current **6/8 mm stepped circular button**, use the
[parametric single-button case](openfoam_single_button/README.md):

```bash
python examples/openfoam_single_button/run.py --duration 0.02 --pulse-time 0.02 --case examples/openfoam_single_button/output/short --run --compare
```

It shares the geometry JSON with the 2D drawing and PyVista, includes the 1.5 mm
lip and free rear face, and exports a conforming Gmsh mesh. Its comparison uses
matched constant material properties; it has separate mesh/validation limits.
The rectangular holder results below remain historical verification fixtures.

The three older cases below remain cross-code verification and benchmark
fixtures. Their stated agreement applies to their original geometries and inputs:

| Case | Solver | Comparison Script | Match with Python | Scope & Physics |
| :--- | :--- | :--- | :--- | :--- |
| **[Constant properties](openfoam_constant_properties/README.md)** | `laplacianFoam` | [`openfoam_constant_properties/compare.py`](openfoam_constant_properties/compare.py) | **$\Delta T \le 0.035$ K** ($< 0.002\%$) | Pure linear 3D thermal diffusion baseline (constant $k, \rho, c_p$, zero radiation). Verifies core 3D FVM discretization and Robin BCs. |
| **[Surface radiation](openfoam_radiation_benchmark/README.md)** | `laplacianFoam` (`exprMixed`) | [`openfoam_radiation_benchmark/compare.py`](openfoam_radiation_benchmark/compare.py) | **$\Delta T \le 0.464$ K** ($< 0.019\%$) | Non-linear Stefan–Boltzmann $T^4$ surface radiation ($\epsilon = 0.25$). Verifies non-linear boundary flux handling and captures $\sim 140$ K surface cooling. |
| **[Rectangular holder reference](openfoam_dimes_holder/README.md)** | `solidFoam` | [`openfoam_dimes_holder/compare.py`](openfoam_dimes_holder/compare.py) | **$\Delta T \le 0.55$ K top / $1.23$ K bot** (with $T_g(t)$) | Historical 10-block rectangular-coupon benchmark (57,645 cells), retained separately from the current stepped circular design. |

### Case Assumptions and Limitations Summary

1. **[Constant Properties](openfoam_constant_properties/README.md)**:
   - *Assumptions*: Uniform tungsten properties ($k = 135\text{ W/(m K)}$, $\rho = 19300\text{ kg/m}^3$, $c_p = 140\text{ J/(kg K)}$), zero radiation ($\epsilon = 0$), fixed 300 K sink on sides and bottom ($h = 1000\text{ W/(m}^2\text{ K)}$), uniform top flux ($q_\perp \approx 7.312\text{ MW/m}^2$).
   - *Limitations*: Pure linear benchmark; does not model temperature-dependent properties, radiative cooling, or holder heating. Intended strictly for code-to-code numerical verification.
2. **[Surface Radiation](openfoam_radiation_benchmark/README.md)**:
   - *Assumptions*: Top-surface non-linear Stefan–Boltzmann radiative loss ($\epsilon = 0.25$, $T_\text{vessel} = 300\text{ K}$) using OpenFOAM runtime `exprMixed`, constant bulk properties, fixed 300 K sink on sides and bottom.
   - *Limitations*: Omits radiation across side gaps, retains constant bulk properties, and neglects holder thermal feedback.
3. **[DiMES Holder (Flagship Realistic Case)](openfoam_dimes_holder/README.md)**:
   - *Assumptions*: Multi-material conjugate heat transfer (`turbulentTemperatureRadCoupledMixed` mapped patches) with $h = 1000\text{ W/(m}^2\text{ K)}$ interface contact, 4.2 s flattop pulse followed by cooldown to 10 s, top surface radiation to 300 K, base conduction to 300 K mount.
   - *Limitations*: Uses constant material properties ($W$ and graphite) and prescribed contact conductance $h$; does not model radiative exchange across the side gap or phase changes/ablation.

Run the corresponding OpenFOAM case before its comparison script; the scripts read OpenFOAM probe and surface field data directly from `examples/<example>/output/`. A Python-only DiMES install does not include OpenFOAM. Always compare matching cell-center or face temperatures and boundary conditions before interpreting differences between solvers.
