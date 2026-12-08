"""STEP inspection in millimeters, persistent part/material/boundary mapping.

CAD, meshes and manifests use mm (mm2, mm3); only the thermal solvers convert
to SI internally.
"""
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import numpy as np
from ..materials import MATERIAL_REGISTRY, get_material

BOUNDARIES = {"heated", "side_contact", "vacuum", "bonded", "fixed_temperature", "convective", "unassigned"}
MANIFEST_SCHEMA = 2


@contextmanager
def gmsh_session():
    try:
        import gmsh
    except ImportError as exc:
        raise ImportError('CAD meshing requires the optional "cad" dependencies') from exc
    if gmsh.isInitialized():
        raise RuntimeError("CAD operations require an inactive Gmsh session")
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        yield gmsh
    finally:
        gmsh.finalize()


def fingerprint(gmsh, dim, tag):
    """Volume [mm3] or area [mm2] and centroid [mm] of one CAD entity."""
    key = "volume_mm3" if dim == 3 else "area_mm2"
    return {key: float(gmsh.model.occ.getMass(dim, tag)), "center_mm": list(gmsh.model.occ.getCenterOfMass(dim, tag))}


def matches(actual, expected):
    key = "volume_mm3" if "volume_mm3" in actual else "area_mm2"
    return (np.isclose(actual[key], expected[key], rtol=1e-6, atol=1e-10)
            and np.allclose(actual["center_mm"], expected["center_mm"], rtol=0., atol=1e-5))


def import_solids(gmsh, path):
    """Import STEP solids and imprint touching interfaces exactly as the mesher does.

    Returns each input solid's STEP label and its volume tag after fragmentation,
    so faces inspected for assignment are the faces that will be meshed.
    """
    gmsh.model.occ.importShapes(str(path))
    gmsh.model.occ.synchronize()
    inputs = gmsh.model.getEntities(3)
    if not inputs:
        raise ValueError("STEP must contain closed solid volumes")
    labels = [gmsh.model.getEntityName(3, tag).strip() for _, tag in inputs]
    mapping = [inputs]
    if len(inputs) > 1:
        _, mapping = gmsh.model.occ.fragment(inputs[:1], inputs[1:])
        gmsh.model.occ.synchronize()
    volumes = []
    for fragments in mapping:
        solids = [tag for dim, tag in fragments if dim == 3]
        if len(solids) != 1:
            raise ValueError("Overlapping CAD solids are not allowed")
        volumes.append(solids[0])
    if len(set(volumes)) != len(volumes) or set(volumes) != {tag for _, tag in gmsh.model.getEntities(3)}:
        raise ValueError("Overlapping CAD solids are not allowed")
    return labels, volumes


def part_names(labels):
    """Leaf names of STEP product labels, e.g. 'Shapes/head/button/button' -> 'button'."""
    leaves = [label.rsplit("/", 1)[-1].strip() for label in labels]
    for names in (leaves, labels):
        if all(names) and len(set(names)) == len(names):
            return list(names)
    return [f"solid_{i}" for i in range(1, len(labels)+1)]


def library_name(material):
    """Registry key of a library Material object, or None for a custom object."""
    return next((key for key, value in MATERIAL_REGISTRY.items() if value is material), None)


@dataclass
class CADSurface:
    """One imprinted B-rep face in mm. geometry_type and neighbors are derived on import."""
    name: str
    area_mm2: float
    center_mm: list
    kind: str = "unassigned"
    geometry_type: str = ""
    neighbors: list = field(default_factory=list)


@dataclass
class CADPart:
    name: str
    volume_mm3: float
    center_mm: list
    material_name: str = None
    surfaces: list = field(default_factory=list)
    material: object = field(default=None, repr=False)
    # "library" names reload from the material registry; "custom" needs reassignment.
    material_source: str = None

    def assign_material(self, material):
        """A repository Material object, or a material-library name such as 'W'."""
        if isinstance(material, str):
            material = get_material(material)
        elif not all(callable(getattr(material, key, None)) for key in ("k", "cp", "rho", "eps", "enthalpy_change")):
            raise TypeError("Use a repository Material with temperature-dependent properties")
        key = library_name(material)
        self.material_name, self.material_source = (key, "library") if key else (material.name, "custom")
        self.material = material

    def set_boundary(self, selector, kind):
        """Assign by surface name or callable(CADSurface); returns matched count."""
        if kind not in BOUNDARIES-{"unassigned"}:
            raise ValueError("Unknown CAD boundary kind")
        selected = [s for s in self.surfaces if selector(s)] if callable(selector) else [s for s in self.surfaces if s.name == selector]
        if not selected:
            raise ValueError("Surface selector matched no faces")
        for surface in selected:
            surface.kind = kind
        return len(selected)


@dataclass
class CADAssembly:
    step_path: Path
    parts: dict
    metadata: dict = field(default_factory=dict)

    @classmethod
    def from_step(cls, path, manifest=None):
        """Inspect a STEP; manifest=False ignores a companion JSON beside it."""
        path = Path(path).resolve()
        sidecar = None if manifest is False else Path(manifest) if manifest else path.with_suffix(".json")
        config = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar and sidecar.exists() else None
        if config:
            if config.get("units") != "mm" or config.get("schema_version") != MANIFEST_SCHEMA:
                raise ValueError("Unsupported CAD manifest schema/units; re-inspect the STEP and reassign")
            if config["step_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError("STEP changed: re-inspect and reassign its manifest")
        with gmsh_session() as gmsh:
            labels, volumes = import_solids(gmsh, path)
            infos = [fingerprint(gmsh, 3, tag) for tag in volumes]
            if any(info["volume_mm3"] <= 0 for info in infos):
                raise ValueError("Non-positive CAD solid volume")
            if config:
                records = []
                for info in infos:
                    candidates = [p for p in config["parts"] if matches(info, p)]
                    if len(candidates) != 1:
                        raise ValueError("Ambiguous or changed CAD part; manual reassignment required")
                    records.append(candidates[0])
                names = [record["name"] for record in records]
            else:
                records, names = [None]*len(volumes), part_names(labels)
            if len(set(names)) != len(names):
                raise ValueError("Duplicate CAD part name")
            owners = dict(zip(volumes, names))
            parts = {}
            for name, tag, info, record in zip(names, volumes, infos, records):
                part = CADPart(name, **info)
                if record and record.get("material_name"):
                    # Custom curves remain Python objects, not serialized CAD data.
                    if record.get("material_source", "library") == "library" and record["material_name"] in MATERIAL_REGISTRY:
                        part.assign_material(record["material_name"])
                    else:
                        part.material_name, part.material_source = record["material_name"], "custom"
                for _, face in gmsh.model.getBoundary([(3, tag)], oriented=False):
                    face_info = fingerprint(gmsh, 2, face)
                    adjacent, _ = gmsh.model.getAdjacencies(2, face)
                    face_info.update(geometry_type=gmsh.model.getType(2, face),
                                     neighbors=sorted(owners[v] for v in adjacent if v != tag and v in owners))
                    if record:
                        candidates = [s for s in record["surfaces"] if matches(face_info, s)]
                        if len(candidates) != 1:
                            raise ValueError("Ambiguous CAD face; manual reassignment required")
                        surface = CADSurface(candidates[0]["name"], kind=candidates[0]["kind"], **face_info)
                    else:
                        surface = CADSurface(f"face_{face}", **face_info)
                    part.surfaces.append(surface)
                parts[name] = part
        if config and len(parts) != len(config["parts"]):
            raise ValueError("Manifest and STEP have different part counts")
        return cls(path, parts, config.get("metadata", {}) if config else {})

    def validate(self):
        for part in self.parts.values():
            if part.material is None:
                raise ValueError(f"Missing material: {part.name}")
            if not part.surfaces or any(s.kind not in BOUNDARIES-{"unassigned"} for s in part.surfaces):
                raise ValueError(f"Unassigned boundary: {part.name}")

    def mirror_interface_laws(self, target_part_name, partner_names):
        """Copy assigned boundary laws from partner parts onto shared faces of target_part_name."""
        target = self.parts[target_part_name]
        partner_set = set(partner_names)
        for surface in target.surfaces:
            shared = [n for n in surface.neighbors if n in partner_set]
            if not shared:
                continue
            partner = self.parts[shared[0]]
            surface.kind = next(s.kind for s in partner.surfaces if matches(vars(s), vars(surface)))

    def auto_name_surfaces(self):
        """Assign sequential semantic names ``<kind>_<k>`` to all surfaces in every part."""
        for part in self.parts.values():
            for idx, surface in enumerate(part.surfaces, start=1):
                surface.name = f"{surface.kind}_{idx}"

    def save_manifest(self, path=None):
        records = []
        for part in self.parts.values():
            records.append(dict(name=part.name, volume_mm3=part.volume_mm3, center_mm=part.center_mm,
                material_name=part.material_name, material_source=part.material_source,
                surfaces=[dict(name=s.name, area_mm2=s.area_mm2, center_mm=s.center_mm, kind=s.kind,
                               geometry_type=s.geometry_type, neighbors=s.neighbors) for s in part.surfaces]))
        config = dict(schema_version=MANIFEST_SCHEMA, units="mm",
                      step_sha256=hashlib.sha256(self.step_path.read_bytes()).hexdigest(),
                      parts=records, metadata=self.metadata)
        Path(path or self.step_path.with_suffix(".json")).write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")
