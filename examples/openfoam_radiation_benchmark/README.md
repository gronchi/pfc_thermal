# OpenFOAM Benchmark Case: Non-Linear Stefan-Boltzmann Radiation

This directory contains the third OpenFOAM benchmark case for the **1.18 cm × 1.18 cm × 5 mm rectangular tungsten sample**, adding **Top-Surface Stefan-Boltzmann Radiation Loss**:

$$q_{\mathrm{rad}} = \epsilon \sigma \left(T_{\mathrm{top}}^4 - T_{\mathrm{vessel}}^4\right), \quad \epsilon = 0.25, \quad T_{\mathrm{vessel}} = 300\text{ K}$$

This is implemented directly in OpenFOAM using the built-in runtime expression boundary condition `exprMixed`.

---

## 1. Physical & Numerical Parameters

| Parameter | Value | Solver Implementation |
| :--- | :--- | :--- |
| **Material** | Tungsten (W) | $\rho = 19300\text{ kg/m}^3$, $k = 135\text{ W/m}\cdot\text{K}$, $c_p = 140\text{ J/kg}\cdot\text{K}$ |
| **Geometry** | $1.18\text{ cm} \times 1.18\text{ cm} \times 5.0\text{ mm}$ | Rectangular DiMES coupon |
| **Mesh Resolution** | $21 \times 21 \times 15$ cells | 6,615 hexahedral cells |
| **Incident Plasma Flux** | $q_\perp \approx 7.31216\text{ MW/m}^2$ | Toroidal tilt $5^\circ$, $\alpha_B = 2.0^\circ$ |
| **Top Radiation** | $\epsilon = 0.25$, $T_{\mathrm{vessel}} = 300\text{ K}$ | OpenFOAM runtime `exprMixed` with $q_{\mathrm{net}} = q_\perp - \epsilon \sigma (T^4 - T_{\mathrm{vessel}}^4)$ |
| **Contact Conduction** | $h = 1000\text{ W/m}^2\text{K}$ | Robin `mixed` condition on side & bottom faces to $300\text{ K}$ graphite |
| **Simulation Time** | $10.0\text{ s}$, $\Delta t = 0.02\text{ s}$ | 500 time steps |

---

## 2. OpenFOAM Boundary Condition (`0/T`)

```cpp
topFace
{
    // Incident plasma flux with Stefan-Boltzmann radiation loss (eps = 0.25)
    type            exprMixed;
    valueExpr       "300.0";
    gradientExpr    "(7312160.604308848 - 0.25 * 5.670374419e-8 * (pow(T, 4) - 8.1e9)) / 135.0";
    fractionExpr    "0.0";
    value           uniform 300.0;
}
```

---

## 3. How to Run the Benchmark

From this directory, run `Allrun.bat` on Windows or `sh Allrun` in a configured OpenFOAM shell. The launcher copies the case inputs into `examples/openfoam_radiation_benchmark/output/`, where it writes the mesh, time directories, probe histories, logs and comparison plot. Run standalone Python comparison commands from the repository root.

### Windows Automated Runner
```cmd
Allrun.bat
```
This script executes `blockMesh`, runs `laplacianFoam` for 500 time steps, and executes `examples/openfoam_radiation_benchmark/compare.py` to compare against `pfc-thermal`.

### Python Direct Execution
```cmd
python examples/openfoam_radiation_benchmark/compare.py
```

---

## 4. Verification Results: `pfc-thermal` vs `OpenFOAM`

| Time (s) | `dimes` Top (K) | OpenFOAM Top (K) | $\Delta T_{\mathrm{top}}$ (K) | `dimes` Bot (K) | OpenFOAM Bot (K) | $\Delta T_{\mathrm{bot}}$ (K) | Rel Error (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.10 | 424.96 | 424.96 | -0.001 | 319.21 | 319.21 | -0.000 | < 0.001% |
| 0.50 | 644.15 | 644.16 | -0.005 | 514.65 | 514.65 | -0.002 | 0.001% |
| 1.00 | 883.34 | 883.36 | -0.017 | 749.84 | 749.85 | -0.011 | 0.002% |
| 2.00 | 1295.27 | 1295.33 | -0.060 | 1155.27 | 1155.32 | -0.046 | 0.005% |
| 4.00 | 1900.16 | 1900.40 | -0.239 | 1752.29 | 1752.49 | -0.202 | 0.013% |
| 6.00 | 2285.29 | 2285.69 | -0.395 | 2134.26 | 2134.63 | -0.367 | 0.017% |
| 8.00 | 2520.89 | 2521.35 | -0.464 | 2368.98 | 2369.42 | -0.435 | 0.018% |
| 10.00 | 2660.43 | 2660.86 | -0.430 | 2508.48 | 2508.90 | -0.416 | 0.016% |

- **Maximum Top Temperature Residual**: $\mathbf{0.464\text{ K}}$ ($0.0185\%$)
- **Maximum Bottom Temperature Residual**: $\mathbf{0.438\text{ K}}$ ($0.0184\%$)
- **Surface Cooling from Radiation**: **$139.55\text{ K}$ reduction** (dropping peak top temperature from $2808.12\text{ K}$ without radiation to $2668.57\text{ K}$ with radiation).

---

## 5. Physical Assumptions & Limitations

### Physical Assumptions
1. **Top Surface Stefan–Boltzmann Radiation**: Net radiative loss is modeled as $q_\mathrm{rad} = \epsilon \sigma (T_\mathrm{top}^4 - T_\mathrm{vessel}^4)$ with a constant gray-body emissivity $\epsilon = 0.25$ and ambient vessel wall temperature $T_\mathrm{vessel} = 300\text{ K}$. In reality, tungsten's surface emissivity increases with temperature and plasma-induced surface roughening.
2. **No Gap Radiation**: Radiation across the narrow side and bottom gaps between the coupon and surrounding graphite pocket is omitted ($\epsilon_\mathrm{graphite} = 0$), isolating the top surface radiative loss.
3. **Constant Bulk Thermophysical Properties**: The coupon bulk uses constant properties ($k = 135.0\text{ W/(m}\cdot\text{K)}$, $\rho = 19300.0\text{ kg/m}^3$, $c_p = 140.0\text{ J/(kg}\cdot\text{K)}$).
4. **Uncoupled 300 K Boundary Reservoir**: Side and bottom faces conduct to a fixed $300\text{ K}$ heat sink ($h = 1000\text{ W/(m}^2\cdot\text{K)}$).

### Numerical Limitations & Purpose
- **Non-Linear Boundary Verification**: Tests the non-linear Newton boundary flux linearization in `pfc_thermal` against OpenFOAM's runtime expression boundary condition `exprMixed`.
- **Radiative Impact Quantification**: Quantifies the cooling effect of top-surface radiation ($\sim 140\text{ K}$ lower peak temperature at 10 s compared to the non-radiating case).
- **Residual Characteristics**: The small sub-Kelvin residual ($\le 0.464\text{ K}$, $< 0.019\%$) arises from differing discrete linearization updates of the fourth-order temperature term in OpenFOAM `exprMixed` versus the Newton face equation in `pfc_thermal`.

