# OpenFOAM Benchmark Case: Constant Properties and Zero Radiation

This directory contains the second OpenFOAM benchmark case for the **1.18 cm × 1.18 cm × 5 mm rectangular tungsten sample**, configured with:
1. **Disabled Top-Surface Stefan-Boltzmann Radiation Loss** ($\epsilon = 0.0$, $\epsilon_{\mathrm{graphite}} = 0.0$).
2. **Constant Thermophysical Properties** ($k = 135.0\text{ W/m}\cdot\text{K}$, $\rho = 19300.0\text{ kg/m}^3$, $c_p = 140.0\text{ J/kg}\cdot\text{K}$, $D_T = 4.996299\times 10^{-5}\text{ m}^2/\text{s}$).

This creates a pure linear 3D thermal diffusion test to achieve code-to-code verification between `pfc-thermal` and `OpenFOAM (laplacianFoam)`.

---

## 1. Physical & Numerical Parameters

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| **Material** | Tungsten (Constant) | $\rho = 19300\text{ kg/m}^3$, $k = 135\text{ W/m}\cdot\text{K}$, $c_p = 140\text{ J/kg}\cdot\text{K}$ |
| **Thermal Diffusivity ($D_T$)** | $4.996299 \times 10^{-5}\text{ m}^2/\text{s}$ | Specified directly in `constant/transportProperties` |
| **Geometry** | $1.18\text{ cm} \times 1.18\text{ cm} \times 5.0\text{ mm}$ | Rectangular DiMES coupon |
| **Mesh Resolution** | $21 \times 21 \times 15$ cells | 6,615 identical hexahedral cells in both solvers |
| **Incident Heat Flux** | $q_\perp \approx 7.312\text{ MW/m}^2$ | Top face ($z = 0$), applied via `fixedGradient` $\nabla T = q_\perp / k$ |
| **Surface Radiation** | $\epsilon = 0.0$ | Completely disabled |
| **Contact Conduction** | $h = 1000\text{ W/m}^2\text{K}$ | 4 sides and bottom face to $T_{\infty} = 300\text{ K}$ |
| **Side Boundary Condition** | Robin `mixed` | $T_{\mathrm{ref}} = 300\text{ K}$, $\text{valueFraction} = 0.0020768$ |
| **Bottom Boundary Condition**| Robin `mixed` | $T_{\mathrm{ref}} = 300\text{ K}$, $\text{valueFraction} = 0.0012330$ |
| **Simulation Time** | $10.0\text{ s}$, $\Delta t = 0.02\text{ s}$ | 500 time steps |

---

## 2. Directory Structure

```
openfoam_constant_properties/
├── 0/
│   └── T                          # Initial condition (300 K) and exact Robin/Neumann BCs
├── constant/
│   └── transportProperties        # Exact thermal diffusivity DT = 4.996299e-5 m2/s
├── system/
│   ├── blockMeshDict              # 21 x 21 x 15 mesh on 1.18cm x 1.18cm x 5mm coupon
│   ├── controlDict                # Solver control and probe sampling at top & bottom cell centers
│   ├── fvSchemes                  # Euler ddt, Gauss linear laplacian
│   └── fvSolution                 # PCG solver with DIC preconditioner
├── Allrun                         # Linux/WSL execution script
├── Allrun.bat                     # Windows batch runner
└── openfoam_vs_dimes_constant_properties.png # Verification comparison plot
```

---

## 3. How to Run the Benchmark

From this directory, run `Allrun.bat` on Windows or `sh Allrun` in a configured OpenFOAM shell. The launcher copies the case inputs into `examples/openfoam_constant_properties/output/`, where it writes the mesh, time directories, probe histories, logs and comparison plot. Run standalone Python comparison commands from the repository root.

### On Windows
Run the automated batch script:
```cmd
Allrun.bat
```
This loads the OpenFOAM environment, executes `blockMesh`, runs `laplacianFoam`, and executes `examples/openfoam_constant_properties/compare.py` to compare and plot the results.

### Or Manually via Python
```cmd
python examples/openfoam_constant_properties/compare.py
```

---

## 4. Verification Results: `pfc-thermal` vs `OpenFOAM`

Across 500 time steps ($10.0\text{ s}$ simulation), both finite-volume solvers demonstrate **near-machine-precision code-to-code agreement**:

| Time (s) | `dimes` Top (K) | OpenFOAM Top (K) | $\Delta T_{\mathrm{top}}$ (K) | `dimes` Bot (K) | OpenFOAM Bot (K) | $\Delta T_{\mathrm{bot}}$ (K) | Rel Error (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.50 | 644.22 | 644.21 | +0.01 | 514.68 | 514.67 | 0.00 | 0.002% |
| 1.00 | 883.66 | 883.65 | +0.01 | 750.02 | 750.01 | +0.01 | 0.001% |
| 2.00 | 1297.44 | 1297.42 | +0.02 | 1156.76 | 1156.74 | +0.02 | 0.001% |
| 4.00 | 1916.84 | 1916.81 | +0.03 | 1765.61 | 1765.59 | +0.02 | 0.001% |
| 6.00 | 2335.06 | 2335.03 | +0.03 | 2176.72 | 2176.69 | +0.03 | 0.001% |
| 8.00 | 2617.45 | 2617.42 | +0.03 | 2454.29 | 2454.27 | +0.02 | 0.001% |
| 10.00 | 2808.12 | 2808.09 | +0.03 | 2641.72 | 2641.69 | +0.03 | 0.001% |

- **Maximum Top Temperature Difference**: $\mathbf{0.035\text{ K}}$ (at $T \approx 2808\text{ K}$)
- **Maximum Bottom Temperature Difference**: $\mathbf{0.030\text{ K}}$ (at $T \approx 2642\text{ K}$)
- **Maximum Relative Error**: $\mathbf{0.0019\%}$

---

## 5. Physical Assumptions & Limitations

### Physical Assumptions
1. **Constant Thermophysical Properties**: Thermal conductivity $k = 135.0\text{ W/(m}\cdot\text{K)}$, density $\rho = 19300.0\text{ kg/m}^3$, and specific heat capacity $c_p = 140.0\text{ J/(kg}\cdot\text{K)}$ are held strictly temperature-independent. In reality, tungsten's conductivity decreases and heat capacity increases with temperature.
2. **Zero Radiative Losses**: Top-surface Stefan–Boltzmann radiation ($\epsilon = 0$) and side cavity radiation are disabled to isolate pure conductive transport.
3. **Uncoupled 300 K Boundary Reservoir**: The 4 coupon sides and bottom interface conduct to an ideal, infinite $300\text{ K}$ heat sink with constant contact conductance $h = 1000\text{ W/(m}^2\cdot\text{K)}$. In an actual tokamak discharge, the surrounding graphite pocket heats up significantly.
4. **Idealized Uniform Plasma Heating**: The incident heat flux $q_\perp \approx 7.312\text{ MW/m}^2$ is uniform across the entire top surface with an abrupt step-on and constant 10 s duration.

### Numerical Limitations & Purpose
- **Strictly Code-to-Code Verification**: This case is not an experimental model; its purpose is rigorous numerical verification of the 3D finite-volume discretization, implicit time stepping, and Robin boundary condition formulations between `pfc_thermal` and OpenFOAM (`laplacianFoam`).
- **Linear Diffusion Baseline**: Because all governing equations and boundary conditions are strictly linear, this case isolates numerical spatial/temporal discretization accuracy without non-linear iteration or property-fit discrepancies.

