"""Optional CAD workflow; importing this package does not import CAD/FEM engines.

Existing structured, axisymmetric and OpenFOAM solvers are unaffected.
"""
from .model import CADAssembly, CADPart, CADSurface
from .meshing import MeshOptions, CADMesh, mesh_assembly, load_or_mesh_assembly
from .builders import (
    make_stepped_button_solid,
    build_dimes_head_solids,
    export_step_assembly,
    build_dimes_head_cad,
)

__all__ = [
    "CADAssembly",
    "CADPart",
    "CADSurface",
    "MeshOptions",
    "CADMesh",
    "mesh_assembly",
    "load_or_mesh_assembly",
    "make_stepped_button_solid",
    "build_dimes_head_solids",
    "export_step_assembly",
    "build_dimes_head_cad",
]
