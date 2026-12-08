"""Sample geometry module for tokamak divertor materials (DiMES).

:class:`SampleGeometry` is a convenience dataclass that combines
:class:`~pfc_thermal.mesh.SampleSpec` (physical dimensions in millimeters) and
:class:`~pfc_thermal.mesh.StructuredMesh` (3D finite-volume discretization in SI
meters) into a single object for backwards compatibility.
"""

from dataclasses import dataclass
from typing import Literal, Optional

from .mesh import SampleSpec, StructuredMesh


@dataclass
class SampleGeometry(StructuredMesh):
    """3D geometric representation and discretization of a DiMES material sample.

    User-facing geometry dimensions are in millimeters (``*_mm``). Internal
    finite-volume grid coordinates (``x``, ``y``, ``z``, ``dx``, ``dy``, ``dz``,
    ``cell_area``, ``cell_volumes``) are stored in SI meters for the physics
    solvers.
    """

    cross_section: Literal["circular", "square"] = "circular"
    thickness_mm: float = 5.0
    diameter_mm: float = 25.4
    width_mm: Optional[float] = None
    length_mm: Optional[float] = None
    toroidal_tilt_deg: float = 0.0
    bevel_type: Literal["uniform", "rooftop", "flat"] = "uniform"
    nx: int = 41
    ny: int = 41
    nz: int = 30

    def __post_init__(self):
        spec = SampleSpec(
            cross_section=self.cross_section,
            thickness_mm=self.thickness_mm,
            diameter_mm=self.diameter_mm,
            width_mm=self.width_mm,
            length_mm=self.length_mm,
            toroidal_tilt_deg=self.toroidal_tilt_deg,
            bevel_type=self.bevel_type,
        )
        StructuredMesh.__init__(self, spec=spec, nx=self.nx, ny=self.ny, nz=self.nz)

    @property
    def mesh(self) -> StructuredMesh:
        return self
