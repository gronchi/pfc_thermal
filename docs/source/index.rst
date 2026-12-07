PFC Thermal
===========

Model the temperature of a divertor sample during plasma exposure and cooldown.
Use the local 1D solver for a depth history, the 3D finite-volume solver for
spatially varying loads and side contact, or the coupled button model when the
graphite holder temperature is also an unknown.

The :doc:`quickstart` runs a synthetic tungsten exposure. The
:download:`thermal model and user guide (PDF) <../manual.pdf>` gives the
governing equations, numerical methods and verification cases.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   quickstart

.. toctree::
   :maxdepth: 2
   :caption: User guide

   model
   shot_data
   examples

.. toctree::
   :maxdepth: 2
   :caption: API reference

   api
