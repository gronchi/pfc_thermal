PFC Thermal
===========

Transient thermal modeling for tokamak plasma-facing components (PFCs) in
Python — from a 1D depth column and 3D structured finite-volume tiles to
coupled multi-button DiMES heads, adaptive CadQuery/Gmsh tetrahedral finite
elements, and liquid-metal CPS targets with evaporation and vapor shielding.

.. figure:: ../figures/synthetic_7button_flux.png
   :width: 88%
   :align: center

   Illustrative 3D PyVista perpendicular heat-flux map for a seven-button DiMES
   head under a synthetic Eich SOL load.

Start with the :doc:`quickstart`, explore the :doc:`examples`, or download the
complete :download:`thermal model and user guide (PDF) <../manual.pdf>`.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   quickstart
   usage
   examples

.. toctree::
   :maxdepth: 2
   :caption: Physics and solvers

   model
   coupled_head
   cad_fem
   liquid_metal

.. toctree::
   :maxdepth: 2
   :caption: Diagnostics and visualization

   shot_data
   visualization

.. toctree::
   :maxdepth: 2
   :caption: API reference

   api
