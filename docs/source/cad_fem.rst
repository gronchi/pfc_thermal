CAD geometry and tetrahedral finite elements
============================================

For exact 3D B-rep geometry (inclined ramps, flattops, retaining lips, tilted
holders, open rear cavities, and actively cooled tiles), ``pfc_thermal.cad``
provides a CadQuery/Gmsh OpenCASCADE + P1 Galerkin tetrahedral finite-element
backend. When CadQuery/OCP is unavailable (for example on Python 3.15), the
builders automatically fall back to Gmsh's built-in OpenCASCADE kernel
(``gmsh.model.occ``).

Install the optional dependencies:

.. code-block:: console

   python -m pip install -e ".[cad,accelerate,render-web]"

CAD generation, imprinting, and face laws
-----------------------------------------

Parametric B-rep builders (``build_dimes_head_cad`` and ``build_tilted_head_cad``)
export millimeter STEP assemblies, imprint shared part interfaces via Gmsh,
classify every face as ``heated``, ``side_contact``, ``bonded``, ``vacuum``,
``fixed_temperature``, or ``convective`` (active coolant bore via
``ConvectiveCooling(h_coolant, T_coolant)``), mirror interface laws
automatically with ``CADAssembly.mirror_interface_laws``, and write a companion
JSON manifest.

Adaptive tetrahedral meshing
----------------------------

``load_or_mesh_assembly`` builds or reloads a cached conformal tetrahedral mesh
(``MeshOptions(sample_size_mm=..., head_size_mm=..., threads=...)``), applies
``material_overrides`` consistently on both fresh and cached runs, and verifies
volume/area fidelity with ``CADMesh.validate_measures()``.

.. figure:: ../figures/cad_mesh_section.png
   :width: 98%
   :align: center

   Adaptive conformal Gmsh tetrahedral mesh for a seven-button DiMES head
   (``sample_size_mm=0.5``, ``head_size_mm=2.5``). Left: 3D cutaway (:math:`y \le 0`)
   showing fine tungsten elements graded into coarse graphite. Right: toroidal
   planar cross-section through an angled 15° button.

P1 Galerkin FEM and interface coupling
--------------------------------------

``CADAssemblySolver`` assembles the exact constant-gradient P1 conduction
stiffness matrix per part, lumps heat capacity and boundary areas to nodes
(rescaled to exact CAD B-rep measures when ``exact_measures=True``), merges
shared DOFs on ``bonded`` faces, couples coincident interface pairs on
``side_contact`` and ``vacuum`` faces via contact conductance plus parallel-plate
radiation, and applies active convective cooling
:math:`q_{\mathrm{cool}} = h_{\mathrm{cool}}(T_{\mathrm{wall}}, t)\,(T_{\mathrm{wall}} - T_{\mathrm{cool}}(t))`
on ``convective`` faces via ``ConvectiveCooling``.

.. figure:: ../figures/seven_button_temperature_mesh.png
   :width: 92%
   :align: center

   Tetrahedral finite-element temperature field and mesh cross-section on the
   seven-button DiMES assembly.

Example workflow
----------------

.. code-block:: python

   from pfc_thermal.cad import MeshOptions, build_dimes_head_cad, load_or_mesh_assembly
   from pfc_thermal.cad.thermal import CADAssemblySolver
   from pfc_thermal.dimes_head import hexagonal_button_layout
   from pfc_thermal.materials import Graphite, Tungsten

   buttons = hexagonal_button_layout(pitch_mm=10.92, tilted=(1, 2, 3, 4), flow_sign=-1)
   materials = {0: Graphite, **{i: Tungsten for i in range(1, 7)}}
   assembly, mesh, _ = load_or_mesh_assembly(
       "head.step", "head.vtu",
       MeshOptions(sample_size_mm=0.5, head_size_mm=2.5),
       builder_fn=lambda p: build_dimes_head_cad(buttons, p, button_materials=materials),
       reuse=True,
       material_overrides={**{f"button_{i}": m for i, m in materials.items()}, "graphite_head": Graphite},
   )
   solver = CADAssemblySolver(mesh, h_contact=750.0, T_vessel=300.0, T_fixed=300.0)

See ``examples/dimes_7_buttons_cad/run.py`` and
``examples/west_sample_cad/run.py`` for complete single-file scripts.
