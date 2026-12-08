# TODO / Roadmap

Planned features beyond v0.2.0:

## Active Cooling & Steady-State Studies
- [ ] **Stationary (steady-state) study mode** (`solve_steady()` / `PFCSimulation.run_steady(...)`):
  - Direct nonlinear Newton steady-state solver ($K(T)\,T + q_{\mathrm{rad}}(T) + q_{\mathrm{conv}}(T) = q_{\mathrm{in}}$) for `CADAssemblySolver` and structured solvers.
  - Report steady-state peak surface temperature, coolant wall temperature, and peak coolant heat flux (CHF margin).
- [ ] **Actively cooled tungsten monoblock CAD builder**:
  - Parametric tungsten armor + Cu interlayer + CuCrZr cooling tube assembly with `bonded` solid interfaces and `convective` inner bore wall.
  - Built-in water/coolant HTC correlations (Sieder–Tate forced convection + Thom/Bergles–Rohsenow subcooled nucleate boiling) for `ConvectiveCooling`.

## Workflow & Studies
- [ ] **Parametric sweep helper** reusing a single cached geometry/mesh across material, contact conductance, or heat-flux sweeps.
- [ ] **Post-run picklability** for `SampleSimulation` (replace the local lambda in `Solver3D._setup_indexing` or exclude the solver instance in `__getstate__`).
