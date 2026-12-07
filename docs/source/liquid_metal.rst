Liquid-metal CPS, evaporation, and divertlet physics
====================================================

``pfc_thermal`` includes coupled surface and bulk models for liquid-metal
plasma-facing components (lithium, tin, gallium) and capillary porous systems
(``CPSComposite``).

Physical models
---------------

- **Regularized fusion enthalpy**: Liquid-metal materials integrate latent heat
  of fusion smoothly across the melting transition inside the conservative
  enthalpy solver.
- **CPS effective properties** (``CPSComposite``): Combines solid tungsten
  matrix and liquid metal properties with user-specified porosity, pore radius,
  and Bruggeman/parallel/series thermal conductivity closures.
- **Hertz--Knudsen evaporation** (``evaporation=True``): Computes temperature-
  and back-pressure-dependent evaporative mass flux :math:`\dot{m}_{\mathrm{evap}}`
  and latent cooling flux :math:`q_{\mathrm{evap}}` on heated top faces.
- **Vapor shielding** (``vapor_shielding="sigmoid"`` or ``"density"``):
  Attenuates incident plasma flux by an empirical shielding fraction
  :math:`\eta_{\mathrm{vs}} \in [0, \eta_{\max}]`.
- **Divertlet cavity** (``divertlet=True``): Solves particle balance in a
  recessed vapor cavity to couple local vapor pressure :math:`P_{\mathrm{vapor}}(t)`
  and column density back into evaporation and shielding.
- **Capillary hydraulics** (``CPSHydraulics``): Tracks film thickness and
  capillary dryout onset across heated faces.

Example (starting liquid at 500 K)
----------------------------------

.. code-block:: python

   from pfc_thermal import PFCSimulation
   from pfc_thermal.visualization import plot_evaporation_history

   sim = PFCSimulation(
       material="cps_w_lithium",
       cross_section="circular",
       diameter_mm=25.4, thickness_mm=5.0,
       nx=15, ny=15, nz=8,
       q_parallel=1.2e7, alpha_B_deg=5.0,
       evaporation=True,
       vapor_shielding="sigmoid",
       vapor_shielding_kwargs={"eta_max": 0.75, "m_dot_crit": 2.0e-4},
       divertlet=True,
       divertlet_kwargs={"recess_depth_m": 0.010, "T_wall": 450.0},
   )
   res = sim.run(t_total=0.2, dt=0.01, T_initial=500.0)
   plot_evaporation_history(res, save_path="cps_evaporation_evolution.png")

See ``examples/liquid_lithium_cps/run.py`` for the full tungsten vs. liquid
lithium comparison and CPS diagnostic plots.
