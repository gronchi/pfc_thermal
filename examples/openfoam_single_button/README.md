# OpenFOAM 3D stepped button

This is the current one-button DiMES design. The older
[rectangular holder case](../openfoam_dimes_holder/README.md) remains a historical
verification fixture; its previous numerical agreement does not apply to this mesh.

The generator consumes the same `DiMESHeadGeometry` and geometry JSON used by the
2D drawing, Python thermal solver and PyVista renderer:

| Part | Diameter | Height/depth |
| --- | --- | --- |
| Neck through graphite lip | 6 mm | 1.5 mm below the graphite face |
| Buried body | 8 mm | Another 4.5 mm, to 6 mm total embedded depth |
| Inclined face | 6 mm footprint | 15° incline, capped at 1.19 mm above graphite |
| Graphite head | 50 mm | 10 mm deep; configurable illustrative dimensions |

Coordinates are meters, with positive height out of the head and the graphite
face at zero. Gmsh/OpenCASCADE constructs cylinders, the inclined cutting plane,
cap, and pocket/lip. It fragments the two solids to make matching interface
triangles. The exporter writes OpenFOAM `polyMesh` directly, with tungsten and
graphite cell zones and paired mapped-wall contact faces. There is no
`blockMeshDict` with manually duplicated dimensions.

## Run

Install the optional mesher from the repository root:

```powershell
python -m pip install -e ".[openfoam]"
```

Generate inputs only (the default physical duration is 6 s at 5 ms timesteps):

```powershell
python examples/openfoam_single_button/run.py
```

For a short build/check/solve/comparison:

```powershell
python examples/openfoam_single_button/run.py --duration 0.02 --pulse-time 0.02 --case examples/openfoam_single_button/output/short --run --compare
```

To use a saved button variant:

```powershell
python examples/openfoam_single_button/run.py --geometry-json examples/dimes_1_button/output/button_geometry.json --case examples/openfoam_single_button/output/variant --run --compare
```

The shared geometry flags (`--neck-diameter-mm`, `--body-diameter-mm`,
`--sample-depth-mm`, `--lip-depth-mm`, `--tilt-deg`, `--protrusion-mm`, head
dimensions and offsets) override the JSON. `--sample-size-mm` and
`--holder-size-mm` set Gmsh element sizes, defaulting to 0.5 and 2 mm.

Generated inputs and results live under the selected `--case` directory, default
`examples/openfoam_single_button/output/default`. A changed case requires a **fresh
directory**; existing mesh/results are not deleted. `--reuse --run --compare`
reruns an unchanged generated case. `--reuse --compare` only reruns the Python
comparison. Changed inputs are rejected with `--reuse`.

The runner targets OpenCFD `solidFoam` and was exercised with native OpenFOAM
v2606 on Windows. It finds a sourced `solidFoam`, or the installed Keysight
Windows distribution; `--foam-bin` explicitly selects its binary directory.
It does not modify HOME, install OpenFOAM, or require runtime C++ compilation.
Linux users should source their OpenCFD environment first. `Allrun` and
`Allrun.bat` are convenience wrappers taking the same arguments.

## Physical boundaries

- The actual ramp, cap, exposed cylindrical rim and graphite top receive local
  **perpendicular** flux from the shared field-aligned optical model. Upstream
  ray tests include sample shadowing on downstream graphite. The static
  `0/qPerp` field is registered by `readFields` and multiplied by a pulse gate.
- The embedded cylindrical sides and annular shoulder under the lip have
  independent `--h-side` and `--h-lip` conductances, default 750 W/(m² K).
  Co-located interfaces use `compressible::turbulentTemperatureRadCoupledMixed`.
  Setting either conductance to zero insulates that interface.
- The **8 mm rear face has no graphite floor/contact**. The cavity remains
  open below the sample. Ta, ceramic and thermocouple paths are represented by
  independent effective total conductances in W/K: `--ta-conductance`,
  `--ceramic-conductance`, and `--thermocouple-conductance`. They default to
  zero because their dimensions/contact resistances are unspecified. Their
  combined conductance is divided by the actual rear mesh area.
- Exposed faces radiate to a prescribed vessel. The rear, holder exterior and
  cavity radiate to a prescribed rear reservoir. Both default to 300 K.
  Detailed support heat capacities and cavity view factors are not modeled.
- Default `q_parallel=40 MW/m²` and grazing angle 1.5° are synthetic. The
  pulse/end times must align with the timestep. `--pulse-time` can end heating
  before `--duration` to include cooling.

For this **cross-code benchmark**, both codes use matched constant properties:

| Material | Density [kg/m³] | k [W/(m K)] | cp [J/(kg K)] | Emissivity |
| --- | --- | --- | --- | --- |
| W | 19300 | 135 | 140 | 0.25 |
| Graphite | 1800 | 85 | 1200 | 0.85 |

These are not the temperature-dependent material fits used by the default
Python simulation. `FoamButtonSettings` holds all case properties and is saved
in `case_manifest.json`; the comparison builds matching Python `Material`
objects. Geometry and boundary synchronization does not establish experimental
validation or melt prediction.

## Outputs and checks

`case_manifest.json` records geometry, material constants, pulse/contact inputs,
mesh sizes, material volume, contact areas and perpendicular-flux powers.
`geometry.json` can also be used by the 2D/PyVista examples.
`button.foam` opens the actual mesh/results in ParaView or a PyVista OpenFOAM
reader. `comparison.csv`, `comparison.png` and `comparison_summary.json`
compare **volume-mean cell temperatures**, not a face temperature against a
cell-center probe. Per-material and total applied powers are reported because
the tetrahedral and Cartesian meshes discretize the circle and shadow differently.

A 0.04 s smoke test with heating until 0.02 s and nonzero rear-support paths
completed on a 51,632-cell mesh. The maximum volume-mean differences were
0.23 K for W and 0.0028 K for graphite. This is a short functional check, not
an accuracy certificate: the applied W power was 311.1 W in the conforming
OpenFOAM mesh and 322.6 W in the Cartesian Python mesh. The exposed cylindrical
rim's represented normals, areas and optical visibility differ between those
meshes. That difference must also converge before treating this as a quantitative
cross-code validation. Total incident powers were 2191.0 and 2246.0 W.
Both codes use the shared cylindrical-wall ray-origin correction to avoid
false self-shadowing from a chord or staircase face inside the analytic solid.

The runner requires standard geometry and all-topology checks to pass before
starting `solidFoam`, and checks the report as well as the process exit code.
Contact pairs have identical face geometry and opposite normals. All faces have
explicit owners and outward orientation.

**Mesh limitation:** the exact flush leading rim produces very thin boundary
triangles near the tangent point. The 0.5 mm tetrahedral mesh passes standard
`checkMesh -allTopology`, but extended `-allGeometry` reports 10 cells below
its default determinant threshold and 6 low interpolation-weight faces.
These warnings are not resolved by simply decreasing all element sizes.
Use `--strict-mesh` to require those additional checks; the runner then stops
before the solve on a failed report and saves `log.checkMesh.strict`. Further
mesh design/convergence work is needed for quantitative long-pulse predictions.

The current source uses `exprMixed`, supported but deprecated in the tested
OpenCFD release. Foundation/OpenCFD releases with different thermophysical or
boundary-condition registrations may need adaptation.

Meshing API reference: [Gmsh manual](https://gmsh.info/doc/texinfo/).
The extended determinant metric is documented in the
[OpenFOAM mesh-check source](https://api.openfoam.com/2306/primitiveMeshTools_8C_source.html).
