# OpenFOAM holder case: Rectangular Tungsten Sample in a Coupled DiMES Graphite Holder

For the current 6/8 mm stepped circular button and 1.5 mm retaining lip, use the
[parametric single-button case](../openfoam_single_button/README.md). This
directory retains the rectangular benchmark and its historical results.

This directory contains a 3D OpenFOAM `solidFoam` case for a rectangular
tungsten coupon in a graphite holder. Sample and holder are thermally coupled:
heat conducted out of the sample heats the holder, and the holder temperature
feeds back on the sample. The case is a model-development and code-to-code
calculation, not an experimental DiMES validation: no IR data or engineering
drawing is supplied in this repository. Confirm the geometry, load, material
properties, and boundary conditions against the intended experiment before
interpreting its temperatures quantitatively.

1. **Sample**: Rectangular pure Tungsten ($W$) coupon, $11.8\text{ mm} \times 11.8\text{ mm} \times 5.0\text{ mm}$.
2. **Toroidal Tilt**: $5.0^\circ$ toroidal tilt into the magnetic field ($\alpha_B = 2.0^\circ$), giving an incidence angle of $7.0^\circ$ and $q_\perp \approx 7.312\text{ MW/m}^2$.
3. **DiMES Holder**: Cylindrical graphite holder, $42\text{ mm}$ diameter ($R = 21\text{ mm}$), $50\text{ mm}$ tall. The dimensions have no stated source; check them against the hardware drawing.
4. **Interface**: The sample sides and bottom are coupled to the facing pocket walls and floor with a contact conductance $h = 1000\text{ W/(m}^2\cdot\text{K)}$. There is no radiation across the interface.
5. **Plasma Pulse**: A $4.2\text{ s}$ flattop pulse, then cooldown to $t = 10.0\text{ s}$.
6. **Exposed Faces**: The W top receives $q_\perp$ and the holder top receives the flat-floor flux $q_\parallel \sin\alpha_B \approx 2.094\text{ MW/m}^2$. Both radiate to a $300\text{ K}$ vessel. The outer cylindrical wall radiates to $300\text{ K}$, and the holder base conducts to a $300\text{ K}$ mount.

---

## 1. Physical & Numerical Parameters

| Parameter | Value | Solver Implementation |
| :--- | :--- | :--- |
| **Solver** | `solidFoam` | Single-region solid energy solver with mapped, coupled contact patches |
| **Thermodynamics** | `heSolidThermo` with `pureZoneMixture` | Tungsten and graphite cell zones |
| **Tungsten Sample** | $11.8\text{ mm} \times 11.8\text{ mm} \times 5.0\text{ mm}$ | $\rho = 19300\text{ kg/m}^3$, $k = 135\text{ W/m}\cdot\text{K}$, $c_p = 140\text{ J/kg}\cdot\text{K}$ (constant) |
| **Graphite Holder** | $D = 42\text{ mm}$, $H = 50\text{ mm}$ | $\rho = 1800\text{ kg/m}^3$, $k = 85\text{ W/m}\cdot\text{K}$, $c_p = 1200\text{ J/kg}\cdot\text{K}$ (constant) |
| **Interface Contact** | $h = 1000\text{ W/m}^2\text{K}$ | `turbulentTemperatureRadCoupledMixed` on `mappedWall` patches; resistance layer $1\text{ mm}/(1\text{ W/m K}) = 10^{-3}\text{ m}^2\text{K/W}$ |
| **Mesh Resolution** | 10 blocks, 57,645 hexahedral cells | 6,615 cells ($21 \times 21 \times 15$) in the W coupon; 51,030 in the holder |
| **Plasma Exposure** | $q_\perp \approx 7.312\text{ MW/m}^2$ on W for $t \le 4.2\text{ s}$ | $q = 0$ for $t > 4.2\text{ s}$ |
| **Top Radiation** | $\epsilon_W = 0.25$, $\epsilon_G = 0.85$ | `exprMixed` with $q_{\mathrm{rad}} = \epsilon \sigma (T^4 - 300^4)$ |
| **Holder Base ($z = 50\text{ mm}$)** | $h = 1000\text{ W/m}^2\text{K}$ to $300\text{ K}$ | `externalWallHeatFluxTemperature` |
| **Simulation Time** | $10.0\text{ s}$, $\Delta t = 0.02\text{ s}$ | 500 time steps |

The constant W properties differ from the Tolias correlations used by
`pfc_thermal` (near $1900\text{ K}$: $k \approx 102\text{ W/m K}$,
$c_p \approx 169\text{ J/kg K}$). The comparison below therefore runs
`pfc_thermal` with the same constant properties.

---

## 2. 10-Block Mesh Topology (`system/blockMeshDict`)

A 10-block cylindrical O-grid joins the rectangular sample to the surrounding circular cylinder:
- **Layer 1 ($z \in [0, 5\text{ mm}]$)**:
  - Block 0 (`tungsten`): Central rectangular core ($11.8\text{ mm} \times 11.8\text{ mm} \times 5\text{ mm}$, $21 \times 21 \times 15$ cells).
  - Blocks 1–4 (`graphite`): Four collar blocks transitioning from the rectangular edges to circular arcs ($R = 21\text{ mm}$).
- **Layer 2 ($z \in [5\text{ mm}, 50\text{ mm}]$)**:
  - Blocks 5–9 (`graphite`): Five base blocks forming the $45\text{ mm}$ thick graphite body beneath the sample and collar.

The sample faces (`sideFaces_tungsten`, `bottomFace_tungsten`) and the pocket
faces (`pocketSides_graphite`, `pocketBottom_graphite`) are co-located
`mappedWall` patches that sample each other. The function objects
`pocketSidesStats` and `pocketBottomStats` record the area-mean pocket-face
temperatures, which are the holder temperatures the sample sees.

---

## 3. How to Run

From this directory, run `Allrun.bat` on Windows or `sh Allrun` in a configured OpenFOAM shell. The launcher copies the case inputs into `examples/openfoam_dimes_holder/output/`, where it writes the mesh, time directories, probe histories, logs and comparison plot. Run standalone Python comparison commands from the repository root.

```cmd
Allrun.bat
```

`Allrun.bat` runs `blockMesh`, `solidFoam`, and then the comparison script.
To rerun only the comparison (about one minute; it runs `pfc_thermal` three times):

```cmd
python examples/openfoam_dimes_holder/compare.py
```

---

## 4. Coupled OpenFOAM Results

Probe values are cell-center temperatures in kelvin.

| Time (s) | Phase | W top center ($z = 0.17\text{ mm}$) | W bottom center ($z = 4.83\text{ mm}$) | Graphite collar top ($r = 14\text{ mm}$) | Graphite ($z = 10\text{ mm}$) | Graphite ($z = 25\text{ mm}$) | Holder base ($z = 48.5\text{ mm}$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.50 | Heating | 645.87 | 516.43 | 418.91 | 302.93 | 300.00 | 300.00 |
| 1.00 | Heating | 891.24 | 758.16 | 470.46 | 317.45 | 300.27 | 300.00 |
| 2.00 | Heating | 1325.29 | 1186.50 | 544.40 | 361.16 | 304.71 | 300.02 |
| 3.00 | Heating | 1690.95 | 1548.20 | 603.25 | 407.82 | 315.31 | 300.27 |
| 4.00 | Heating | 1996.17 | 1851.03 | 654.75 | 452.82 | 330.17 | 301.34 |
| **4.20** | **Plasma off** | **2050.62** (peak) | 1905.17 | **664.43** (peak) | 461.54 | 333.49 | 301.70 |
| 5.00 | Cooldown | 1762.19 | 1744.04 | 550.01 | 484.94 | 347.56 | 303.75 |
| 6.00 | Cooldown | 1541.79 | 1526.13 | 514.47 | 484.12 | 363.45 | 307.78 |
| 8.00 | Cooldown | 1206.02 | 1194.60 | 480.91 | 467.48 | 380.90 | 319.85 |
| 10.00 | Cooldown | 972.04 | 963.86 | 461.39 | 452.41 | 388.21 | 333.10 |

The W bottom peaks at $1914\text{ K}$ ($t = 4.26\text{ s}$) and the graphite at
$z = 10\text{ mm}$ at $487\text{ K}$ ($t = 5.4\text{ s}$). The pocket wall
reaches $655\text{ K}$ and the pocket floor $559\text{ K}$.

An earlier, uncoupled version of this case held every pocket face at a fixed
$300\text{ K}$. It gave $1948\text{ K}$ at $4.2\text{ s}$ and $794\text{ K}$ at
$10\text{ s}$; those values described a sample cooled by a $300\text{ K}$ sink,
not a heating holder.

---

## 5. Comparison with `pfc_thermal`

`compare.py` runs `pfc_thermal` with the
OpenFOAM coupon, mesh, constant W properties, $\epsilon_W = 0.25$, load,
pulse, and $h = 1000\text{ W/m}^2\text{K}$, with gap radiation disabled.
`pfc_thermal` treats the holder as a prescribed reservoir, so three holder
treatments are compared at the OpenFOAM probe cells:

| `pfc_thermal` holder | W top at 4.2 s (K) | W top at 10 s (K) | Max \|ΔT\| from OpenFOAM, top / bottom (K) | Energy to holder by 10 s (kJ) |
| :--- | :---: | :---: | :---: | :---: |
| OpenFOAM pocket temperature $T_g(t)$ (area-weighted side/bottom mean) | 2050.1 | 972.1 | 0.55 / 1.23 | 2.935 |
| Fixed $300\text{ K}$ (package default) | 1947.3 | 794.1 | 178.0 / 178.1 | 3.293 |
| Insulated, $h = 0$ | 2597.7 | 2313.2 | 1341 / 1356 | 0 |
| *OpenFOAM, coupled* | *2050.6* | *972.0* | — | — |

- **Code-to-code agreement.** Given the same holder temperature history, the
  two solvers agree to within $1.3\text{ K}$ over the whole run. The contact
  loss is linear in the reservoir temperature, so the area-weighted mean
  conserves the total side-plus-bottom contact power.
- **Fixed-holder bias.** A $300\text{ K}$ holder runs $103\text{ K}$ cold at
  the end of the pulse and $178\text{ K}$ cold at $10\text{ s}$. It conducts
  12% more energy into the holder. Fitting $h$ to these coupled temperatures
  with a fixed $300\text{ K}$ holder would therefore return too low a
  conductance. Pass a measured or modeled holder history as
  `PFCSimulation(T_graphite=callable)` when the holder heats appreciably.
- **Interface sensitivity.** Without contact the coupon reaches
  $2598\text{ K}$ and stays above $2300\text{ K}$, because top radiation at
  $\epsilon = 0.25$ removes little energy.

![pfc_thermal vs OpenFOAM holder benchmark](openfoam_dimes_holder_benchmark.png)

---

## 6. Physical Assumptions & Limitations

### Physical Assumptions
1. **Conjugate Thermal Coupling**: Thermal communication across the sample sides and floor into the graphite holder is modeled via OpenFOAM `turbulentTemperatureRadCoupledMixed` mapped patches with a contact resistance layer corresponding to $h = 1000\text{ W/(m}^2\cdot\text{K)}$.
2. **Realistic Tokamak Pulse Duration**: Applied heat load follows a 4.2 s plasma flat-top pulse ($q_\perp \approx 7.312\text{ MW/m}^2$ on tungsten, $2.094\text{ MW/m}^2$ grazing flux on holder top) followed by post-pulse cooling to 10.0 s.
3. **Thermophysical Properties**: Constant bulk properties are used for both the tungsten coupon ($k = 135\text{ W/(m K)}$, $\rho = 19300\text{ kg/m}^3$, $c_p = 140\text{ J/(kg K)}$) and graphite holder ($k = 85\text{ W/(m K)}$, $\rho = 1800\text{ kg/m}^3$, $c_p = 1200\text{ J/(kg K)}$) to enable direct, rigorous code-to-code verification.
4. **Top Surface Radiation**: Both exposed tungsten and graphite top faces radiate to a $300\text{ K}$ vacuum vessel wall ($\epsilon_W = 0.25$, $\epsilon_G = 0.85$). The holder base conducts to a $300\text{ K}$ lower mount ($h = 1000\text{ W/(m}^2\cdot\text{K)}$).

### Limitations & Key Insights
- **Prescribed Contact Conductance**: The contact conductance $h = 1000\text{ W/(m}^2\cdot\text{K)}$ is prescribed uniformly. In an actual DiMES probe, contact conductance varies locally with mechanical tolerances, clamping, and thermal expansion gap dynamics.
- **Side Cavity Radiation Omitted**: Radiative exchange across the narrow gap between the coupon sidewalls and holder pocket walls is omitted in both codes.
- **Uncoupled Model Bias**: When comparing coupled OpenFOAM against standard uncoupled solvers (which assume a fixed $300\text{ K}$ reservoir), this benchmark proves that assuming a cold $300\text{ K}$ holder creates a **$103\text{ K}$ cold bias at pulse end and $178\text{ K}$ at 10 s**. For accurate thermal analysis, users should pass measured or modeled holder temperature histories (`T_graphite(t)`) to `pfc_thermal`.
- **Engineering Benchmark vs Validation**: Geometry and pulse shapes are representative of DIII-D DiMES exposures, but no experimental IR data or specific hardware drawings are fitted in this case.

