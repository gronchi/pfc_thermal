Geometry, heat loads and results
================================

Sample geometry
---------------

The sample solver represents an extruded circular button or rectangular coupon.
Radial position is *x*, toroidal position is *y*, and depth increases from the
top face into the sample. Circular cut cells use their physical area and
boundary arcs. For strongly nonuniform circular loads, check mesh convergence:
the two-point flux approximation can incur local errors where adjacent cut-cell
centroids are offset along a face.

:download:`Circular and rectangular sample plans (PDF) <../figures/geometry_plan.pdf>`

Incidence and boundaries
------------------------

For a spatial factor :math:`f`, field grazing angle :math:`\alpha_B`, and local
surface tilt :math:`\beta`, the incident heat flux on the sample is

.. math::

   q_\perp = q_\parallel f\,\max(0,\sin(\alpha_B+\beta)).

A flat surface uses zero tilt. A rooftop surface has opposite tilts on the
two flanks. The top radiates to the vessel. The sides and bottom exchange heat
with the graphite through radiation and optional contact conduction. In
``PFCSimulation``, the holder temperature is prescribed. The coupled head
example solves for graphite heating and includes optical shadowing.

Prescribed Eich load
--------------------

Set ``profile="eich"`` in ``PFCSimulation`` to prescribe a peak-normalized
radial shape. In ``profile_kwargs``, specify the decay length ``lambda_q``,
spreading width ``S`` and separatrix position ``x_sep`` in target-plane meters.
The simulation evaluates this shape offline. For fitting a measured radial
profile, see :doc:`shot_data`.

Reading a result
----------------

``T_max_surface`` records the hottest reconstructed top-face temperature at
each output time. ``T_final`` and ``snapshots_3d`` hold cell-center
temperatures. Use ``energy_in`` for the time-integrated incident energy.
The signed energy residual checks discrete conservation. Check spatial
and time-step convergence separately before interpreting a temperature peak.

For liquid metals and saturated capillary porous systems (CPS), the model
includes regularized fusion and evaporative cooling. Vapor shielding and
cavity pressure have additional closures. Dryout records depletion of a
liquid overlayer while the material properties assume continued saturation.
See the :download:`manual <../manual.pdf>` for the assumptions and diagnostic units.
