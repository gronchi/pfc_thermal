"""Optional CAD workflow; importing this package does not import CAD/FEM engines.

Existing structured, axisymmetric and OpenFOAM solvers are unaffected.
"""
from .model import CADAssembly, CADPart, CADSurface
from .meshing import MeshOptions, CADMesh, mesh_assembly, load_or_mesh_assembly, tessellate_assembly_surfaces
from .builders import (
    make_stepped_button_solid,
    build_dimes_head_solids,
    export_step_assembly,
    build_dimes_head_cad,
)
from .raytrace import (
    AnalyticTokamakField,
    EFITFieldAdapter,
    RayTraceResult,
    SurfaceOccluder,
    TokamakFrame,
    trace_efit_field_lines,
)

__all__ = [
    "CADAssembly",
    "CADPart",
    "CADSurface",
    "MeshOptions",
    "CADMesh",
    "mesh_assembly",
    "load_or_mesh_assembly",
    "tessellate_assembly_surfaces",
    "make_stepped_button_solid",
    "build_dimes_head_solids",
    "export_step_assembly",
    "build_dimes_head_cad",
    "AnalyticTokamakField",
    "EFITFieldAdapter",
    "RayTraceResult",
    "SurfaceOccluder",
    "TokamakFrame",
    "trace_efit_field_lines",
]
