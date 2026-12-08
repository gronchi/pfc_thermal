"""Backwards-compatible re-export of :mod:`pfc_thermal.dimes_head.tilted_head`."""
from .tilted_head import *  # noqa: F401,F403
from .tilted_head import _build_tilted_head_step_gmsh as _build_west_step_gmsh  # noqa: F401
