"""Shared geometry options (millimeters and degrees) for drawings and CLI tools."""
from dataclasses import asdict
import json
from pathlib import Path
from .geometry import DiMESHeadGeometry


_OPTIONS = {
    "neck_diameter_mm": "sample_diameter_mm",
    "body_diameter_mm": "sample_body_diameter_mm",
    "sample_depth_mm": "sample_depth_mm",
    "lip_depth_mm": "lip_depth_mm",
    "tilt_deg": "tilt_deg",
    "protrusion_mm": "protrusion_mm",
    "head_diameter_mm": "head_diameter_mm",
    "head_depth_mm": "head_depth_mm",
    "sample_x_mm": "sample_x_mm",
    "sample_y_mm": "sample_y_mm",
}


def add_geometry_arguments(parser):
    parser.add_argument("--geometry-json", type=Path,
                        help="Geometry JSON: dataclass names in millimeters and degrees; CLI values override it")
    defaults = DiMESHeadGeometry()
    for option, field in _OPTIONS.items():
        parser.add_argument("--" + option.replace("_", "-"), type=float,
                            help=f"Default: {getattr(defaults, field):g}")


def geometry_from_args(args):
    values = asdict(DiMESHeadGeometry())
    if args.geometry_json:
        with args.geometry_json.open(encoding="utf-8") as stream:
            values.update(json.load(stream))
    for option, field in _OPTIONS.items():
        value = getattr(args, option)
        if value is not None:
            values[field] = value
    return DiMESHeadGeometry(**values)
