# MOOSE backend: assessment and implementation plan

PFC Thermal v0.1.0 ships the Python CAD solver. Face classification still lives inside `CADAssemblySolver`. The Exodus writer, MOOSE input generator, runner and result reader are proposed work. The local shell has no `moose-opt` on PATH. The earlier workstation assessment was made in October 2026. Identify a runnable installation and record its version before attempting the cross-code tests. [MOOSE installation options](https://mooseframework.inl.gov/getting_started/installation/index.html)

The object list below comes from the October source review. The input sketch has not been run. Validate the generated case with the chosen executable's `--check-input` and then run the numerical checks in Phase 4.

## Recommendation

Add MOOSE as an optional second backend that the Python code drives. Do not
replace the Python solvers; keep them as the reference implementation and for
Windows use. This is how the OpenFOAM cases already work. Python keeps the CAD
import, meshing, plasma load and post-processing. MOOSE only solves the heat
equation on the exported mesh.

- **Worth doing for:** thermomechanics (expansion, gap closure, contact pressure),
  geometric view factors, refined or second-order meshes, and independent code
  verification.

## Reference point: what the Python backend does

[`pfc_thermal/cad/thermal.py`](../pfc_thermal/cad/thermal.py),
`CADAssemblySolver`; the theory is in [`cad_fem.tex`](cad_fem.tex):

- **Discretization:** P1 tetrahedra on one conformal Gmsh mesh. Each part has
  its own nodal temperatures, so interface nodes are duplicated per part.
- **Bonded faces:** merge those duplicates into shared unknowns.
- **Side-contact faces:** link coincident node pairs with
  g = A(h_c + Fσ(T_a+T_b)(T_a²+T_b²)), where F = 1/(1/ε_a+1/ε_b−1).
- **Coincident vacuum faces:** the same link with h_c = 0 (gap radiation only).
- **External boundaries:**
  - Heated faces receive q_⊥(t) and radiate εσ(T⁴−T_v⁴).
  - Vacuum faces radiate only.
  - Fixed-temperature faces are Dirichlet.
- **Properties:** k is evaluated at the element's mean nodal temperature; c_p(T) enters as a secant enthalpy;
  ρ and ε(T) are per part.
- **Lumping and measures:**
  - Capacity and boundary areas are lumped.
  - With `exact_measures=True`, volumes and areas are rescaled to the exact
    B-rep measures.
- **Time stepping:** backward Euler with Picard iterations and Jacobi-CG.
  - The flux is evaluated at mid-step, t − Δt/2.
  - The default melting guard stops a solid calculation at the threshold. The seven-button example explicitly enables `allow_above_melting=True`; values above the threshold extrapolate solid physics.
- **Units:** CAD geometry and mesh sizes use mm. The thermal inputs use SI, including W/m² for incident flux and W for assembled nodal power.

**Current reference cases.** The WEST example applies a uniform normal flux from shot 207739 at 3500 ms for 0.20 s and writes `summary.json`. The seven-button example uses shot 187181, an evolving field direction and a spatial load assembled by `make_directional_flux_callback`. It writes `thermal_summary.json`. Generate matched Python baselines for each comparison using the same mesh, saved load, timestep, material data and face laws. [WEST case](../examples/west_sample_cad/run.py) · [Seven-button case](../examples/dimes_7_buttons_cad/run.py)

**Historical whole-shot WEST results.** The October plan transcribed the table below from an earlier `benchmark.json` for shot 207739, with a 0.7 mm sample mesh, h_c = 750 W/(m² K), and 300 K vessel and underside temperatures. The current WEST example has a different exposure. Reproducing these values requires the original whole-shot waveform and setup.

| Quantity | Python value |
| --- | ---: |
| Square sample peak | 3496.41 K at 4.03 s |
| Button peak | 2783.40 K at 4.03 s |
| Center head peak | 3004.36 K at 3.46 s |
| Outer head peak | 2783.41 K at 3.46 s |
| Energy in | 107 664 J |
| Energy to the fixed underside | 87 778 J |
| Energy radiated | 10 621 J |
| Balance error | 2.6e-9 J |

## Mapping onto MOOSE

| Python law or term | MOOSE object(s) | Notes |
| --- | --- | --- |
| Conduction, k(T) | `ADHeatConduction` | Property `thermal_conductivity` |
| Storage, ρ c_p(T) ∂T/∂t | `ADHeatConductionTimeDerivative` | Properties `specific_heat`, `density_name` |
| k(T), c_p(T) per part | `ADHeatConductionMaterial` (block-restricted) | See note 1 below the table |
| ρ per part | `ADGenericConstantMaterial`, property `density` | Python fixes nodal mass at ρ(T_initial); match that value |
| Heated face q_⊥(t) | `FunctionNeumannBC` with a `PiecewiseConstant` function from CSV | See [Flux timing](#flux-timing) |
| Radiation to vessel with ε(T) | `ADConvectiveHeatFluxBC` | See note 2 below the table |
| Fixed-temperature underside | `DirichletBC`, `value = 300` | |
| Bonded faces | Nothing: nodes stay shared | Leave these block pairs out of `block_pairs` |
| Side-contact and vacuum-gap interfaces | `BreakMeshByBlockGenerator`, then `SideSetHeatTransferKernel` with `SideSetHeatTransferMaterial` | See note 3 below the table |
| Energy bookkeeping | Python post-processing of the Exodus T fields | See note 4 below the table |

1. **k(T) and c_p(T).** Use `thermal_conductivity_temperature_function` and
   `specific_heat_temperature_function`, given as `PiecewiseLinear` functions
   evaluated with T as the abscissa. Pass `temperature = T`; the older `temp`
   parameter is deprecated as of 01/12/2027 in the source.
2. **Radiation with ε(T).** Set `heat_transfer_coefficient = h_rad` and
   `T_infinity = T_vessel`, both as material properties:
   - h_rad = ε(T)σ(T+T_v)(T²+T_v²) comes from an `ADParsedMaterial`, fed by an
     `ADPiecewiseLinearInterpolationMaterial` with `variable = T` that supplies ε.
   - AD gives an exact Jacobian, and no C++ is needed.
   - `FunctionRadiativeBC` is not suitable: its `emissivity_function` depends
     only on time and position.
3. **Interfaces.**
   - With `conductivity = h_c` and `gap_length = 1`, the conductance is k/δ = h_c.
   - The radiation term is `emissivity_eff`·(T_p⁴ − T_n⁴). Its effective
     emissivity is σε_p(1−ρ_n)/(1−ρ_pρ_n) with ρ = 1−ε, which equals σF with the dimensionless exchange factor defined above.
   - **Limitation:** the emissivities are `Function`s of (t, x), not of T.
4. **Energy bookkeeping.** Compute stored enthalpy in Python from part-resolved Exodus temperatures. Integrate the boundary powers on the accepted time grid. As a MOOSE-side cross-check,
   use `FunctionSideIntegral` for the input, and `extra_vector_tags` with
   `TagVectorAux` and `NodalSum` for the heat removed at the Dirichlet nodes.

### Interfaces in detail

- **Splitting.** `BreakMeshByBlockGenerator` duplicates nodes only between the
  listed `block_pairs`.
  - With `split_interface = true`, it creates sidesets named
    `<blockA>_<blockB>` and `<blockB>_<blockA>`.
  - It registers them with `add_disjoint_neighbor_boundary_pairs`, so interface
    kernels still find the element across the gap.
  - Export a **conformal** mesh with shared nodes and let MOOSE split it. If the
    mesh is split in Python, the neighbor links are lost on read.
- **Mixed laws in one block pair.** One pair can carry two laws. In the WEST
  head, button and `center_head` share two side faces (side contact) and the
  shoulder face (vacuum gap). The exporter must therefore also write one sideset per
  (pair, law), on part A's element sides. Each such sideset is a subset of
  MOOSE's `<A>_<B>` interface, and each gets its own
  `SideSetHeatTransferMaterial` and kernel.
  - **Risk:** that interface kernels accept such subset sidesets is unverified;
    it is the first smoke test in Phase 3.
  - **Fallback:** `ParsedGenerateSideset` with `included_subdomains`,
    `included_neighbors` and a normal criterion.
- **Tungsten ε(T) across gaps.** Tungsten emissivity runs from 0.20 at 300 K to
  its 0.45 cap at about 3400 K. A constant value is acceptable for a
  matched-physics verification but not for production. Options:
  - Write a small C++ subclass of `SideSetHeatTransferMaterial` that evaluates
    ε(T). This needs a compiled MOOSE app (conda `moose-dev`).
  - Use a constant representative ε, and report how much the result depends on
    that choice.

  `ModularGapConductanceConstraint` with `GapFluxModelRadiation` does not fix
  this: it also takes constant `primary_emissivity` and `secondary_emissivity`.
  It is the right tool for non-matching meshes or a real gap width, but it
  needs lower-dimensional mortar blocks.
- **Edges where splits meet.** `center_head` is split from both inserts but
  bonded to `outer_head`. Check that the bonded graphite stays connected after
  splitting, including along edges where these interfaces meet. The Python solver raises an error if a node
  is both bonded and contact-linked with the same part.

### Flux timing

- Python applies `flux(t − Δt/2)`; MOOSE's backward Euler evaluates functions
  at t_{n+1}.
- With the binned shot flux (`BinnedFlux`, Δt = bin width), a naive
  `PiecewiseConstant` would shift the load by one bin.
- For fixed steps aligned to the bins, tabulate each bin mean at its right edge and use `direction = right_inclusive`. At an interior tabulated time this returns the value for the step just completed. Use unequal successive fluxes in the endpoint test so a one-bin shift is visible. [MOOSE PiecewiseConstant](https://mooseframework.inl.gov/source/functions/PiecewiseConstant.html)
- Check both per-step and cumulative incident energy against the Python load. For a spatial field, integrate over the heated triangles, Σ qᵢ Aᵢ Δt. Compare per-part power as well as the total so swapping two button loads is detectable.

### Expected differences with matched physics

These are discretization differences, not bugs. They should shrink when the
mesh and the time step are refined:

- Consistent capacity and quadrature boundary areas in MOOSE, versus lumped in
  Python.
- k(T) at quadrature points versus k evaluated at the element-mean temperature.
- ρ c_p(T^{n+1}) ΔT versus the secant enthalpy ΔH. Compare the resulting enthalpy discrepancy under timestep refinement and record each solver’s residual and convergence tolerances.
- B-rep exact-measure rescaling: compare against Python with
  `exact_measures=False`.

## What MOOSE would add

- **Thermomechanics** (`solid_mechanics` module):
  - Thermal expansion via `ComputeThermalExpansionEigenstrain`.
  - Mechanical contact coupled to `ModularGapConductanceConstraint`, with
    `GapFluxModelPressureDependentConduction` and `GapFluxModelRadiation`.
  - This replaces the current mean-temperature clearance approximation.
- **Geometric view factors** across gaps and recesses:
  - `ViewFactorRayStudy` or `UnobstructedPlanarViewFactor`.
  - `ViewFactorObjectSurfaceRadiation` with `GrayLambertNeumannBC`.
  - This replaces the current parallel-plate gray-factor approximation.
- **Numerics:**
  - Newton with AD Jacobians, adaptive time steps (`IterationAdaptiveDT`) and
    higher-order time integrators.
  - TET10 elements and mesh adaptivity.
  - PETSc preconditioners and MPI.

## What stays in Python

- **CAD and meshing:** CAD generation, STEP import, imprinting, face-law
  classification, Gmsh meshing and the mm user interface.
- **Plasma load:** q_∥ to q_⊥ projection, tilt, shadowing, Eich and SOL
  profiles, Langmuir processing and registration of supplied IR-derived normal flux. Raw IR temperatures require external flux reconstruction. MOOSE receives the prescribed normal flux.
- **Other solvers:** the 1D and finite-volume solvers, the coupled-button
  OpenFOAM path, and the liquid-metal CPS models (evaporation, shielding,
  dryout). Moving the CPS models would require a compiled MOOSE app; there is
  no case for it now.
- **Melting.** The CAD backends model solids only. If melting is needed later,
  MOOSE's c_p(T) kernel needs a smoothed latent-heat peak and small steps, or a
  custom enthalpy kernel.

## Platform options

| Option | Notes |
| --- | --- |
| Docker image `idaholab/moose:latest` | Ships `moose-opt` with all modules in `/opt/moose`. No build is needed for stock objects. Run with `docker run -it -v <case>:/case idaholab/moose:latest`. |
| Apptainer on a Linux cluster | The same images; the usual HPC route. |
| conda `moose-dev` | Needed only to compile a custom app, e.g. for ε(T) across gaps. |
| WSL on Windows | Confirm a working distribution and executable before selecting this route. |
| Elmer FEM | A Windows-native alternative with a heat solver, view-factor radiation and Gmsh import. Not evaluated further. |

Record the external executable version or container digest with the case.

## Implementation plan

Phases 0–2 can be built and tested on this Windows machine; Phases 3–5 need a
MOOSE executable. Sizes: S ≈ under a day, M ≈ 1–3 days.

### Phase 0 — shared face classification (S, Windows, optional now)

- Move the face/interface classification out of `CADAssemblySolver.__init__`
  (the `groups`/`stacked`/`counts` block in `thermal.py`) into a function, e.g.
  `classify_faces(mesh) -> (external, interfaces)`.
  - `external`: (part, law, triangles).
  - `interfaces`: (part A, part B, law, triangles on A).
- The Python solver and every exporter then share one definition of the face
  laws and cannot disagree. This is useful even without MOOSE (Elmer, OpenFOAM).
- **Test:** `CADAssemblySolver` results unchanged to ≤ 1e-12 K, and the
  existing error messages still raised.

### Phase 1 — Exodus writer (M, Windows)

- New `pfc_thermal/cad/exodus.py`: writes the conformal mesh as Exodus II
  through `netCDF4`.
  - **Units:** coordinates in **meters**, since SI holds inside solvers; convert
    from `points_mm` only here.
  - **Element blocks:** one block per part, named after it.
  - **External sidesets:** `<part>__<law>`.
  - **Interface sidesets:** `<partA>__<partB>__<law>`, on A's side.
  - **Naming:** no `/` in names.
- Gmsh `.msh` is not suitable for interfaces. libMesh does read v2 and v4 and
  maps `PhysicalNames` to block and sideset names. But a shared Gmsh surface
  belongs to two physical groups, so which element side receives each id is
  ambiguous. Exodus side sets state (element, local side) explicitly.
- **Risk:** check the Exodus TET4 local face numbering against the SEACAS
  documentation.
- **Tests:**
  - Round trip: read back with `netCDF4`, rebuild the triangles and compare
    them with `CADMesh.triangles`.
  - Each block's element count equals that part's count.
  - Side numbering reproduces the face nodes.

### Phase 2 — input generator (M, Windows)

- New `pfc_thermal/cad/moose.py`, with
  `write_moose_case(mesh, case_dir, *, q_perp=None, face_flux=None, h_contact, T_vessel, T_fixed, T_initial, dt, duration, gap_emissivity="constant")`.
  Supply one load representation: uniform incident flux (`q_perp`) or normal flux per heated triangle (`face_flux`). The proposed writer produces:
  - `mesh.e`.
  - `tables/<material>.csv`: k, c_p and ε sampled on a temperature grid that
    includes every `specific_heat_breakpoints` value. Tungsten has kinks at
    3080 K and 3695 K.
  - `flux.csv` for uniform loads, with right bin edges in seconds and incident flux in W/m².
  - For seven-button verification, also export the midpoint normal flux per heated triangle, keyed to its part and Exodus element side. Preserve shadows and radial gradients. An assembled nodal vector in W cannot uniquely recover the original face fluxes. Capture the triangle loads before Python scatters them to nodes, and verify the MOOSE spatial boundary input on a two-face case before using shot data.
  - `input.i`, following the skeleton below.
  - `case.json`: the part → block and law → sideset maps, units and the
    software version.
- **Interface emissivities:** constant values, chosen per pair at a stated
  representative temperature and recorded in `case.json`.
- **Tests:**
  - A golden-file comparison of `input.i` for a small two-part assembly.
  - Table interpolation error below 0.1% against the `Material` callables.
  - Integrated incident energy in joules equals the area- and time-weighted sum on the exported mesh.

### Phase 3 — run and read back (M, Linux)

- `run_moose(case_dir, executable="moose-opt", mpi=1, docker_image=None)`:
  calls `--check-input` first, then runs, and captures the log.
- `read_moose_result(case_dir, solver) -> AssemblyResult`:
  - After the split, map each MOOSE node to the Python (part, node) entry by
    block and coordinates, with a KD-tree and a 1e-9 m tolerance.
  - Store per-step histories on `AssemblyResult.time` and saved nodal fields on `snapshot_time`. Record applied power, radiated power and the fixed-boundary reaction at each accepted step. Sparse display snapshots alone cannot recover the cumulative heat removed at the underside.
  - Compare part peaks and energy residuals with the Python result. Retain part-local nodal fields so `save_snapshot` and `render_cad_snapshot` can show matched radial and tangential cuts.
- **First smoke tests:**
  1. Subset interface sidesets are accepted.
  2. Bonded graphite stays connected after `BreakMeshByBlockGenerator`.
  3. The flux timing is right.

### Phase 4 — verification ladder (M, Linux)

Each step must pass before the next:

1. **Single block, constant properties, uniform flux and Dirichlet base:**
   MOOSE, Python and the analytic 1D solution agree.
2. **Two blocks with one side-contact interface, constant ε:** MOOSE matches
   Python `exact_measures=False` on the same mesh. Repeat on two finer meshes;
   the difference must shrink.
3. **Coupled WEST head, current 0.2 s reference case,** in
   matched-physics mode: identical constant interface ε in both codes and
   `exact_measures=False`. Proposed acceptance on the same mesh:
   - Part peaks within 1%.
   - Energy-in, underside and radiated energies each within 1%.
   - Both differences decreasing under refinement.
4. **Spatial load:** verify a two-face case with unequal fluxes, then compare the seven-button shot on matching meshes. Check each button’s deposited energy, peak temperature and section at the same saved time.
5. **Production physics:** tungsten ε(T) on external faces in both codes.
   Report the remaining interface-ε difference separately.

### Phase 5 — integration and docs (S)

- Follow the manual's six stages in the existing example scripts. Select the optional backend through top-level configuration constants. Share geometry, face assignments, material settings and measured loads across backends. Change the compute stage to invoke the chosen solver, then reuse the Python visualization stage for temperature histories and section views.
- `tests/test_cad_moose.py`:
  - Phases 0–2 tests always run.
  - Run tests are skipped when `shutil.which("moose-opt")` is `None`.
- `pyproject.toml`: new extra `moose = ["netCDF4>=1.6"]`. MOOSE itself stays an
  external executable.
- `pfc_thermal/cad/__init__.py`: lazy imports, so that `netCDF4` is never
  required at package import.
- Docs:
  - A "MOOSE backend" subsection in `cad_fem.tex` with the verification table.
  - A row in the manual's solver table.
  - Notes in the CAD example README and the root README.

### Phase 6 — physics beyond the Python backend (L, optional)

- ε(T) across gaps: custom interface material in a small compiled app.
- View-factor radiation in the insert–head gaps and the recess.
- Thermal expansion and contact closure.

Each is a separate study and needs its own verification. It should only start
once Phase 4 passes.

## Skeleton input (illustrative)

Proposed output of `write_moose_case`. The names follow the exporter conventions
above. SI units; the mesh is in meters.

```
[Mesh]
  [file]
    type = FileMeshGenerator
    file = mesh.e
  []
  [split]
    type = BreakMeshByBlockGenerator
    input = file
    block_pairs = 'square_sample center_head; button center_head'   # not the bonded center/outer head pair
  []
[]

[Variables]
  [T]
    initial_condition = 300
  []
[]

[Kernels]
  [conduction]
    type = ADHeatConduction
    variable = T
  []
  [storage]
    type = ADHeatConductionTimeDerivative
    variable = T
  []
[]

[Functions]
  [k_tungsten]
    type = PiecewiseLinear
    data_file = tables/tungsten.csv
    format = columns
    x_index_in_file = 0
    y_index_in_file = 1
  []
  [cp_tungsten]
    type = PiecewiseLinear
    data_file = tables/tungsten.csv
    format = columns
    x_index_in_file = 0
    y_index_in_file = 2
  []
  [q_perp]
    type = PiecewiseConstant
    data_file = flux.csv        # right bin edge [s], q_perp [W/m2]
    format = columns
    direction = right_inclusive
  []
[]

[Materials]
  [tungsten]
    type = ADHeatConductionMaterial
    block = 'square_sample button'
    temperature = T
    thermal_conductivity_temperature_function = k_tungsten
    specific_heat_temperature_function = cp_tungsten
  []
  [tungsten_density]
    type = ADGenericConstantMaterial
    block = 'square_sample button'
    prop_names = density
    prop_values = 19300
  []
  [tungsten_emissivity]
    type = ADPiecewiseLinearInterpolationMaterial
    boundary = 'square_sample__heated button__heated'
    property = emissivity
    variable = T
    xy_data = '300 0.20  3425 0.45  4000 0.45'
  []
  [radiation_coefficient]
    type = ADParsedMaterial
    boundary = 'square_sample__heated button__heated'
    property_name = h_rad
    coupled_variables = T
    material_property_names = emissivity
    expression = 'emissivity*5.670374419e-8*(T+300)*(T*T+300*300)'
  []
  [vessel]
    type = ADGenericConstantMaterial
    boundary = 'square_sample__heated button__heated'
    prop_names = T_vessel
    prop_values = 300
  []
  [square_side_contact]
    type = SideSetHeatTransferMaterial
    boundary = square_sample__center_head__side_contact
    conductivity = 750          # with gap_length = 1 m: conductance 750 W/(m2 K)
    gap_length = 1
    emissivity_primary = 0.30   # constant: Functions of (t, x) only
    emissivity_neighbor = 0.85
  []
[]

[InterfaceKernels]
  [square_side_contact]
    type = SideSetHeatTransferKernel
    variable = T
    neighbor_var = T
    boundary = square_sample__center_head__side_contact
  []
[]

[BCs]
  [plasma]
    type = FunctionNeumannBC
    variable = T
    boundary = 'square_sample__heated button__heated'
    function = q_perp
  []
  [radiation]
    type = ADConvectiveHeatFluxBC
    variable = T
    boundary = 'square_sample__heated button__heated'
    heat_transfer_coefficient = h_rad
    T_infinity = T_vessel
  []
  [underside]
    type = DirichletBC
    variable = T
    boundary = 'center_head__fixed_temperature outer_head__fixed_temperature'
    value = 300
  []
[]

[Executioner]
  type = Transient
  solve_type = NEWTON
  petsc_options_iname = '-pc_type'
  petsc_options_value = 'lu'    # hypre/boomeramg for larger meshes
  dt = 0.01
  end_time = 0.2
  nl_abs_tol = 1e-8
[]

[Outputs]
  exodus = true
  csv = true
[]
```

The real input repeats the material, radiation and interface blocks for every
part, law and pair. Graphite uses constant ε = 0.85. Vacuum-gap interfaces use
`conductivity = 0`.

## Open modeling questions

The current WEST builder marks the top faces as heated and the shared button shoulder as a vacuum interface. Both backends should reproduce these assignments in the matched comparison. Whether the measured exposure justifies equal graphite and insert flux, and whether the actual shoulder exchanges radiation only with graphite, remain experimental questions. The seven-button example uses a different default, with contact on the retaining lip. [WEST face assignments](../pfc_thermal/dimes_head/west.py) · [DiMES face assignments](../pfc_thermal/cad/builders.py)

## Sources

- MOOSE source (`idaholab/moose`, `master`, checked 28 October 2026):
  - `modules/heat_transfer/src/`:
    - `interfacekernels/SideSetHeatTransferKernel.C`
    - `materials/SideSetHeatTransferMaterial.C`
    - `materials/HeatConductionMaterial.C`
    - `bcs/FunctionRadiativeBC.C`
    - `bcs/ADConvectiveHeatFluxBC.C`
    - `constraints/ModularGapConductanceConstraint.C`
    - `userobjects/GapFluxModelRadiationBase.C`
    - `kernels/ADHeatConductionTimeDerivative.C`
  - `framework/src/`:
    - `meshgenerators/BreakMeshByBlockGenerator.C`
    - `functions/PiecewiseConstant.C`
    - `materials/ADPiecewiseLinearInterpolationMaterial.C`
    - `materials/ParsedMaterial.C`
- MOOSE installation docs: `modules/doc/content/getting_started/installation/`
  (`index_content.md` lists Linux/macOS via conda and Windows via WSL;
  `docker.md` describes `idaholab/moose` with `moose-opt`).
- libMesh `src/mesh/gmsh_io.C` (`devel`): Gmsh v2/v4 reader and
  `PhysicalNames` handling.
