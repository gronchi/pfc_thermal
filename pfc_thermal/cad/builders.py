"""Parametric CadQuery B-rep solid builders for DiMES multi-button heads and stepped inserts.

All CAD geometry coordinates are in millimeters. CadQuery is imported lazily
only when a builder function is called.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Union

import numpy as np

from ..materials import Graphite, Tungsten
from .model import CADAssembly


def _cadquery():
    try:
        import cadquery
    except ImportError as exc:
        raise ImportError("CAD B-rep generation requires CadQuery (optional cad dependencies)") from exc
    return cadquery


def make_stepped_button_solid(button):
    """Build an exact CadQuery stepped circular button solid in millimeters.

    Supports both flush (``tilt_deg == 0``) and inclined capped-ramp buttons
    with either ``ramp_sign = +1`` or ``-1``.
    """
    cq = _cadquery()
    bx, by = button.sample_x * 1e3, button.sample_y * 1e3
    rn = button.sample_diameter * 500.0
    rb = button.sample_body_diameter * 500.0
    lip = button.lip_depth * 1e3
    depth = button.sample_depth * 1e3
    prot = button.protrusion * 1e3

    body = cq.Solid.makeCylinder(rb, depth - lip, cq.Vector(bx, by, -depth))
    top_h = lip + (prot if button.tilt_deg else 0.0)
    neck = cq.Solid.makeCylinder(rn, top_h, cq.Vector(bx, by, -lip))
    solid = body.fuse(neck).clean()

    if button.tilt_deg and prot > 0:
        t_rad = np.radians(button.tilt_deg)
        y_edge = by - button.ramp_sign * rn
        normal = (0.0, float(-button.ramp_sign * np.sin(t_rad)), float(np.cos(t_rad)))
        plane = cq.Plane(origin=(bx, y_edge, 0.0), xDir=(1.0, 0.0, 0.0), normal=normal)
        cutter = cq.Workplane(plane).rect(20.0, 20.0).extrude(20.0).val()
        solid = solid.cut(cutter).clean()
    return solid


def build_dimes_head_solids(buttons: Sequence[object]) -> Dict[str, object]:
    """Build world-placed CadQuery solids (mm) for a graphite head with stepped button inserts."""
    cq = _cadquery()
    if not buttons:
        raise ValueError("buttons must contain at least one DiMESHeadGeometry")
    head_r = buttons[0].head_diameter * 500.0
    head_depth = buttons[0].head_depth * 1e3
    head = cq.Solid.makeCylinder(head_r, head_depth, cq.Vector(0.0, 0.0, -head_depth))

    solids: Dict[str, object] = {}
    for idx, b in enumerate(buttons):
        bx, by = b.sample_x * 1e3, b.sample_y * 1e3
        rn = b.sample_diameter * 500.0
        rb = b.sample_body_diameter * 500.0
        lip = b.lip_depth * 1e3
        head = head.cut(cq.Solid.makeCylinder(rn, lip, cq.Vector(bx, by, -lip)))
        head = head.cut(cq.Solid.makeCylinder(rb, head_depth - lip, cq.Vector(bx, by, -head_depth)))
        solids[f"button_{idx}"] = make_stepped_button_solid(b)

    solids["graphite_head"] = head.clean()
    return solids


def export_step_assembly(
    solids: Dict[str, object],
    step_path: Union[str, Path],
    assembly_name: str = "pfc_head",
    colors: Optional[Dict[str, tuple]] = None,
) -> CADAssembly:
    """Export named solids to a millimeter STEP file and verify round-trip part names."""
    cq = _cadquery()
    path = Path(step_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    assy = cq.Assembly(name=assembly_name)
    color_map = colors or {}
    for name, solid in solids.items():
        rgb = color_map.get(name, (0.28, 0.34, 0.40) if "graphite" in name or "head" in name else (0.78, 0.82, 0.88))
        assy.add(solid, name=name, color=cq.Color(*rgb))
    assy.export(str(path))

    assembly = CADAssembly.from_step(path, manifest=False)
    if set(assembly.parts) != set(solids):
        raise ValueError("STEP part names did not round-trip")
    return assembly


def build_dimes_head_cad(
    buttons: Sequence[object],
    step_path: Union[str, Path],
    *,
    button_materials: Optional[Sequence[object]] = None,
    contact_mode: str = "lip",
    assembly_name: str = "dimes_head",
    metadata: Optional[Dict[str, object]] = None,
) -> CADAssembly:
    """Build, export, classify, and save a DiMES multi-button CAD assembly.

    Parameters
    ----------
    buttons : sequence of DiMESHeadGeometry
        Button geometries sharing a common head diameter and depth.
    step_path : str or Path
        Destination STEP file path (companion ``.json`` manifest saved beside it).
    button_materials : sequence of Material or str, optional
        Material per button; defaults to ``Tungsten`` for every button.
    contact_mode : {'lip', 'all'}
        ``'lip'`` applies ``side_contact`` on the annular retaining lip only and
        ``vacuum`` on cylindrical sidewalls; ``'all'`` applies ``side_contact``
        on both lip and cylindrical sidewalls.
    """
    if contact_mode not in ("lip", "all"):
        raise ValueError("contact_mode must be 'lip' or 'all'")
    solids = build_dimes_head_solids(buttons)
    assembly = export_step_assembly(solids, step_path, assembly_name=assembly_name)

    if button_materials is None:
        materials = [Tungsten] * len(buttons)
    elif isinstance(button_materials, dict):
        materials = [button_materials.get(i, Tungsten) for i in range(len(buttons))]
    else:
        materials = list(button_materials)
    if len(materials) != len(buttons):
        raise ValueError("button_materials must match the number of buttons")

    lip_mm = buttons[0].lip_depth * 1e3
    button_names = []
    for idx, mat in enumerate(materials):
        name = f"button_{idx}"
        button_names.append(name)
        part = assembly.parts[name]
        part.assign_material(mat)
        for surf in part.surfaces:
            z_mm = surf.center_mm[2]
            if "graphite_head" in surf.neighbors:
                is_lip = surf.geometry_type == "Plane" and abs(z_mm + lip_mm) < 1e-3
                if contact_mode == "lip":
                    surf.kind = "side_contact" if is_lip else "vacuum"
                else:
                    surf.kind = "side_contact"
            elif z_mm >= -1e-4:
                surf.kind = "heated"
            else:
                surf.kind = "vacuum"

    head_part = assembly.parts["graphite_head"]
    head_part.assign_material(Graphite)
    assembly.mirror_interface_laws("graphite_head", button_names)
    for surf in head_part.surfaces:
        if surf.kind == "unassigned":
            surf.kind = "heated" if abs(surf.center_mm[2]) < 1e-4 else "vacuum"

    assembly.auto_name_surfaces()
    assembly.metadata = dict(metadata or {"contact_mode": contact_mode, "button_count": len(buttons)})
    assembly.save_manifest()
    return CADAssembly.from_step(step_path)
