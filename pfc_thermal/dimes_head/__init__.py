"""Geometry, thermal solvers, and visualization for the DiMES sample head."""
from .geometry import (
    DiMESHeadGeometry,
    DiMESMultiButtonGeometry,
    PFCHeadGeometry,
    hexagonal_button_layout,
)
from .axisymmetric import ButtonResult, SteppedButtonSolver
from .flux import compute_multi_button_flux, render_multi_button_flux_3d, triangulate_multi_button_surfaces
from .west import (
    WestSampleGeometry,
    build_west_cad,
    build_west_cad_solids,
    plot_west_geometry,
    prepare_west_shot_load,
    strike_segments,
    surface_meshes,
    west_shot_load,
)

__all__ = [
    "ButtonResult",
    "DiMESHeadGeometry",
    "DiMESMultiButtonGeometry",
    "PFCHeadGeometry",
    "SteppedButtonSolver",
    "WestSampleGeometry",
    "build_west_cad",
    "build_west_cad_solids",
    "hexagonal_button_layout",
    "plot_west_geometry",
    "prepare_west_shot_load",
    "strike_segments",
    "surface_meshes",
    "west_shot_load",
]
