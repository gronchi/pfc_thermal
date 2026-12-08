"""Geometry, thermal solvers, and visualization for the DiMES sample head."""
from .geometry import (
    DiMESHeadGeometry,
    DiMESMultiButtonGeometry,
    PFCHeadGeometry,
    hexagonal_button_layout,
)
from .axisymmetric import ButtonResult, SteppedButtonSolver
from .flux import compute_multi_button_flux, render_multi_button_flux_3d, triangulate_multi_button_surfaces
from .tilted_head import (
    TiltedInsertHeadGeometry,
    WestSampleGeometry,
    build_tilted_head_cad,
    build_tilted_head_solids,
    build_west_cad,
    build_west_cad_solids,
    plot_tilted_head_geometry,
    plot_west_geometry,
    prepare_tilted_head_shot_load,
    prepare_west_shot_load,
    project_tilted_head_load,
    require_exposed_inserts,
    require_exposed_west_inserts,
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
    "TiltedInsertHeadGeometry",
    "WestSampleGeometry",
    "build_tilted_head_cad",
    "build_tilted_head_solids",
    "build_west_cad",
    "build_west_cad_solids",
    "hexagonal_button_layout",
    "plot_tilted_head_geometry",
    "plot_west_geometry",
    "prepare_tilted_head_shot_load",
    "prepare_west_shot_load",
    "project_tilted_head_load",
    "require_exposed_inserts",
    "require_exposed_west_inserts",
    "strike_segments",
    "surface_meshes",
    "west_shot_load",
]
