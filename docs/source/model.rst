Geometry, physics, and discretization
=====================================

Unit convention
---------------

``pfc_thermal`` follows a strict unit split:

- **Geometry and mesh inputs** use explicit millimeters (``*_mm``):
  ``diameter_mm``, ``width_mm``, ``length_mm``, ``thickness_mm``,
  ``spacing_mm``, ``dz_mm``, ``sample_size_mm``, ``head_size_mm``.
- **Physics, plasma loads, materials, and solver internals** use SI units:
  meters, seconds, kelvin, watts, $\mathrm{W\,m^{-2}}$, and $\mathrm{W\,m^{-2}\,K^{-1}}$.

Sample geometry
---------------

The sample solver represents an extruded circular button or rectangular coupon
centered at $(x, y) = (0, 0)$, with $x$ radial, $y$ toroidal, and $z$ depth into
the sample. Circular cut cells retain their exact physical intersection areas
and boundary arc lengths.

.. figure:: _generated/geometry_plan.png
   :width: 92%
   :align: center

   Plan views of the circular button ($D = 2R$) and rectangular coupon ($W \times L$).

Incidence and load projection
-----------------------------

For a spatial profile factor $f(x, y, t)$, magnetic grazing angle $\alpha_B$,
and local surface tilt $\beta(y)$, the incident perpendicular heat flux is

.. math::

   q_\perp = q_\parallel \, f(x, y, t) \, \max\bigl(0, \sin(\alpha_B + \beta(y))\bigr).

A flat surface uses $\beta = 0$, a uniform bevel uses $\beta = \theta_{\mathrm{tilt}}$,
and a rooftop bevel uses $+\theta_{\mathrm{tilt}}$ on $y < 0$ and
$-\theta_{\mathrm{tilt}}$ on $y \ge 0$.

.. figure:: _generated/tilt_projection.png
   :width: 95%
   :align: center

   Local toroidal tilt projection and rooftop incidence convention.

Prescribed Eich SOL load
------------------------

Select ``profile="eich"`` in ``PFCSimulation`` for a peak-normalized Eich
scrape-off-layer profile :math:`q(x)` parameterized by decay length
:math:`\lambda_q` and target spreading width :math:`S` (in meters), or fit an
Eich profile directly from probe measurements using
``pfc_thermal.tools.fit_eich_decay_length`` and
``pfc_thermal.tools.reconstruct_eich_profile``.

Boundary laws
-------------

- **Top face**: Receives incident plasma flux $q_\perp$, radiates to
  $T_{\mathrm{vessel}}(t)$ via $\varepsilon(T)\sigma(T^4 - T_{\mathrm{vessel}}^4)$,
  and optionally includes liquid-metal evaporation and vapor shielding.
- **Side and bottom faces**: Exchange heat with a prescribed graphite holder
  at $T_{\mathrm{graphite}}(t)$ by parallel-plate gap radiation plus contact
  conductance $h_c$ (constant or temperature-dependent dynamic gap closure).
- **Vacuum rear face**: Pass ``rear_bc="vacuum"`` to ``Solver3D`` when the
  insert underside radiates directly to the vessel across an open cavity with
  zero contact conduction. Vacuum-rear radiation is tracked separately in
  ``SimulationResult.energy_radiated_vacuum`` and is never lumped into
  ``energy_lost_graphite``.

.. figure:: _generated/thermal_boundaries.png
   :width: 92%
   :align: center

   Boundary heat exchange on the extruded sample.

Finite-volume discretization and enthalpy conservation
------------------------------------------------------

All finite-volume solvers advance cell enthalpy conservatively with fixed cell
masses (evaluated at $T_{\mathrm{initial}}$) and temperature-dependent
$k(T)$, $c_p(T)$, and $\varepsilon(T)$. Boundary face temperatures $T_f$ are
reconstructed implicitly from half-cell conduction and the nonlinear surface
loss law:

.. math::

   T_f = T_i - \frac{d_f}{k(T_i)}\,(q_{\mathrm{loss}}(T_f) - q_{\mathrm{incident}}).

.. figure:: _generated/finite_volume.png
   :width: 94%
   :align: center

   Circular cut cells with physical area centroids (left) and boundary face
   temperature reconstruction (right).

Built-in materials
------------------

``pfc_thermal.materials`` provides temperature-dependent solid and liquid-metal
properties: ``Tungsten`` (Tolias 2017 solid fits), ``Graphite`` (ATJ / NIST
Butland--Maddison), ``Molybdenum``, ``Beryllium``, ``CuCrZr``, ``SS316L``,
``Lithium``, ``Tin``, ``Gallium``, and ``CPSComposite`` porous tungsten--liquid
metal mixtures.
