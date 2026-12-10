"""Conformal CAD tetrahedra with part IDs and per-part boundary face labels, in mm."""
from dataclasses import dataclass, field
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .model import gmsh_session, fingerprint, import_solids, matches


def labels_path(path):
    """Sidecar holding the id -> name maps; meshio's VTU writer drops field_data."""
    return Path(path).with_suffix(".labels.json")


@dataclass(frozen=True)
class MeshOptions:
    sample_size_mm: float = .7
    head_size_mm: float = 2.5
    threads: int = 1

    def __post_init__(self):
        if not 0 < self.sample_size_mm <= self.head_size_mm or not np.isfinite(self.head_size_mm):
            raise ValueError("Require positive finite sample size <= head size")
        if not isinstance(self.threads, int) or self.threads < 1:
            raise ValueError("threads must be a positive integer")


@dataclass
class CADMesh:
    points_mm: np.ndarray
    tetrahedra: np.ndarray
    part_ids: np.ndarray
    part_names: list
    triangles: dict
    assembly: object
    elapsed_s: float
    quality: dict = field(default_factory=dict)

    def write(self, path):
        import meshio
        # Keep all surface blocks and their semantic labels, not just tetrahedra.
        cells = [("tetra", self.tetrahedra)]
        part_data = [self.part_ids+1]
        boundary_data = [np.zeros(len(self.tetrahedra), int)]
        fields = {name: [i+1, 3] for i, name in enumerate(self.part_names)}
        for boundary_id, ((part, kind), faces) in enumerate(self.triangles.items(), start=1):
            cells.append(("triangle", faces))
            part_data.append(np.full(len(faces), self.part_names.index(part)+1))
            boundary_data.append(np.full(len(faces), boundary_id))
            fields[f"{part}/{kind}"] = [boundary_id, 2]
        meshio.Mesh(self.points_mm, cells, cell_data={"part_id":part_data, "boundary_id":boundary_data},
                    field_data={k:np.asarray(v) for k,v in fields.items()}).write(path)
        labels_path(path).write_text(json.dumps(dict(units="mm", part_names=self.part_names,
            boundaries=[list(key) for key in self.triangles]), indent=2)+"\n", encoding="utf-8")

    @classmethod
    def read(cls, path, assembly=None):
        """Read a mesh saved by write(); one-based ids map back through its label sidecar."""
        import meshio
        labels = json.loads(labels_path(path).read_text(encoding="utf-8"))
        if labels.get("units") != "mm":
            raise ValueError("Mesh label sidecar must declare mm units")
        boundaries = [tuple(key) for key in labels["boundaries"]]
        data = meshio.read(path)
        tetrahedra, part_ids, triangles = [], [], {}
        for block, parts, faces in zip(data.cells, data.cell_data["part_id"], data.cell_data["boundary_id"]):
            if block.type == "tetra":
                tetrahedra.append(block.data); part_ids.append(np.asarray(parts)-1)
            elif block.type == "triangle":
                # The reader may merge consecutive triangle blocks; split them by id.
                for boundary in np.unique(faces):
                    triangles.setdefault(boundaries[boundary-1], []).append(block.data[faces == boundary])
        return cls(data.points, np.vstack(tetrahedra), np.concatenate(part_ids), labels["part_names"],
                   {key: np.vstack(triangles[key]) for key in boundaries if key in triangles}, assembly, 0.)

    def validate_measures(self):
        """Compare meshed tetrahedral volumes and boundary areas [mm^3, mm^2] against exact B-rep CAD."""
        if self.assembly is None:
            raise ValueError("validate_measures requires CADMesh.assembly to be attached")
        p = self.points_mm[self.tetrahedra]
        volumes = np.abs(np.einsum("ij,ij->i", np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), p[:, 3]-p[:, 0])) / 6.0
        records = {}
        for i, name in enumerate(self.part_names):
            exact = float(self.assembly.parts[name].volume_mm3)
            meshed = float(volumes[self.part_ids == i].sum())
            surfaces = {}
            for (part, kind), faces in self.triangles.items():
                if part == name:
                    fp = self.points_mm[faces]
                    surfaces[kind] = float(np.linalg.norm(np.cross(fp[:, 1]-fp[:, 0], fp[:, 2]-fp[:, 0]), axis=1).sum() / 2.0)
            records[name] = dict(
                cad_volume_mm3=exact,
                mesh_volume_mm3=meshed,
                mesh_volume_error_percent=100.0 * (meshed / exact - 1.0) if exact > 0 else 0.0,
                boundary_area_mm2=surfaces,
            )
        return records


def mesh_assembly(assembly, options=None, msh_path=None):
    assembly.validate()
    options = options or MeshOptions()
    begun = perf_counter()
    names = list(assembly.parts)
    with gmsh_session() as gmsh:
        gmsh.option.setNumber("General.NumThreads", options.threads)
        # Same import and imprint as CADAssembly.from_step: matching interface
        # triangles. Thermal contact is still explicit; sharing mesh vertices
        # does NOT select a bonded law.
        _, volumes = import_solids(gmsh, assembly.step_path)
        owned = {}
        for tag in volumes:
            info = fingerprint(gmsh, 3, tag)
            candidates = [p for p in assembly.parts.values() if matches(info, vars(p))]
            if len(candidates) != 1:
                raise ValueError("CAD part mapping is ambiguous")
            owned[tag] = candidates[0].name
        if len(set(owned.values())) != len(owned) or set(owned.values()) != set(names):
            raise ValueError("CAD part mapping is ambiguous")
        face_groups = {}
        for volume, name in owned.items():
            part = assembly.parts[name]
            for _, face in gmsh.model.getBoundary([(3, volume)], oriented=False):
                info = fingerprint(gmsh, 2, face)
                candidates = [s for s in part.surfaces if matches(info, vars(s))]
                if len(candidates) != 1:
                    raise ValueError(f"CAD face changed during fragmentation: {name}; reclassify its boundaries")
                face_groups.setdefault((name, candidates[0].kind), set()).add(face)
        for i, name in enumerate(names, start=1):
            volumes = [tag for tag, owner in owned.items() if owner == name]
            gmsh.model.addPhysicalGroup(3, volumes, i, name)
        for i, ((name, kind), faces) in enumerate(face_groups.items(), start=1):
            gmsh.model.addPhysicalGroup(2, list(faces), i, f"{name}/{kind}")
        # Surface refinement spreads naturally into each insert; the head stays coarse.
        fine_faces = sorted({face for (name, _), faces in face_groups.items()
                             if assembly.parts[name].material_name != "graphite" for face in faces})
        if fine_faces:
            distance = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(distance, "SurfacesList", fine_faces)
            gmsh.model.mesh.field.setNumber(distance, "Sampling", 60)
            threshold = gmsh.model.mesh.field.add("Threshold")
            for key, value in dict(InField=distance, SizeMin=options.sample_size_mm,
                    SizeMax=options.head_size_mm, DistMin=options.sample_size_mm,
                    DistMax=3*options.head_size_mm).items():
                gmsh.model.mesh.field.setNumber(threshold, key, value)
            gmsh.model.mesh.field.setAsBackgroundMesh(threshold)
        gmsh.option.setNumber("Mesh.MeshSizeMin", options.sample_size_mm)
        gmsh.option.setNumber("Mesh.MeshSizeMax", options.head_size_mm)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 24)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.option.setNumber("Mesh.Algorithm3D", 10)
        gmsh.model.mesh.generate(3)
        gmsh.model.mesh.optimize("Netgen")
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        order = np.argsort(tags); tags = tags[order]; points = xyz.reshape(-1, 3)[order]
        tetrahedra, ids, element_ids = [], [], []
        for tag, name in owned.items():
            types, elements, node_groups = gmsh.model.mesh.getElements(3, tag)
            for kind, element_tags, nodes in zip(types, elements, node_groups):
                if kind != 4:
                    raise ValueError("Expected linear tetrahedra")
                cells = np.searchsorted(tags, nodes).reshape(-1, 4)
                tetrahedra.append(cells); ids.extend([names.index(name)]*len(cells)); element_ids.extend(element_tags)
        triangles = {}
        for key, faces in face_groups.items():
            arrays = []
            for face in faces:
                types, _, nodes = gmsh.model.mesh.getElements(2, face)
                for kind, flat in zip(types, nodes):
                    if kind != 2:
                        raise ValueError("Expected linear boundary triangles")
                    arrays.append(np.searchsorted(tags, flat).reshape(-1, 3))
            triangles[key] = np.vstack(arrays)
        quality = np.asarray(gmsh.model.mesh.getElementQualities(element_ids, "minSICN"))
        if quality.min() <= 0:
            raise ValueError("Invalid/inverted mesh elements")
        if msh_path:
            gmsh.write(str(msh_path))
    return CADMesh(points, np.vstack(tetrahedra), np.asarray(ids), names, triangles, assembly,
                   perf_counter()-begun, dict(metric="minSICN", minimum=float(quality.min()), mean=float(quality.mean())))


def load_or_mesh_assembly(
    step_path,
    mesh_path,
    options=None,
    *,
    builder_fn=None,
    reuse=False,
    msh_path=None,
    material_overrides=None,
):
    """Load an existing CAD/mesh cache or build and mesh from scratch.

    Returns ``(assembly, mesh, cad_seconds)``.
    """
    from .model import CADAssembly

    def _apply_overrides(assembly):
        if material_overrides:
            for part_name, mat in material_overrides.items():
                if part_name in assembly.parts:
                    assembly.parts[part_name].assign_material(mat)
            assembly.save_manifest()

    step = Path(step_path)
    vtu = Path(mesh_path)
    if reuse and step.exists() and vtu.exists():
        t0 = perf_counter()
        assembly = CADAssembly.from_step(step)
        _apply_overrides(assembly)
        cad_s = perf_counter() - t0
        t1 = perf_counter()
        mesh = CADMesh.read(vtu, assembly=assembly)
        mesh.elapsed_s = perf_counter() - t1
        return assembly, mesh, cad_s

    if builder_fn is None:
        raise ValueError("builder_fn is required when reuse=False or cached files do not exist")
    t0 = perf_counter()
    assembly = builder_fn(step)
    _apply_overrides(assembly)
    cad_s = perf_counter() - t0
    mesh = mesh_assembly(assembly, options=options, msh_path=msh_path)
    mesh.write(vtu)
    return assembly, mesh, cad_s


def tessellate_assembly_surfaces(assembly, max_size_mm=2.0, threads=1, out_path=None):
    """Fast 2D surface tessellation tagged with per-triangle ``part_id`` and ``surface_id``.

    Designed for interactive 3D geometry display and click-to-assign boundary
    conditions prior to full 3D tetrahedral volume meshing. Each triangle maps
    back to ``assembly.parts[part_names[part_id]].surfaces[surface_id]``.
    """
    names = list(assembly.parts)
    with gmsh_session() as gmsh:
        gmsh.option.setNumber("General.NumThreads", max(1, int(threads)))
        _, volumes = import_solids(gmsh, assembly.step_path)
        owned = {}
        for tag in volumes:
            info = fingerprint(gmsh, 3, tag)
            candidates = [p for p in assembly.parts.values() if matches(info, vars(p))]
            if len(candidates) != 1:
                raise ValueError("CAD part mapping is ambiguous")
            owned[tag] = candidates[0].name
        if len(set(owned.values())) != len(owned) or set(owned.values()) != set(names):
            raise ValueError("CAD part mapping is ambiguous")

        face_records = []  # (part_idx, surf_idx, gmsh_face_tag)
        for volume, name in owned.items():
            part_idx = names.index(name)
            part = assembly.parts[name]
            for _, face in gmsh.model.getBoundary([(3, volume)], oriented=False):
                info = fingerprint(gmsh, 2, face)
                matches_idx = [idx for idx, s in enumerate(part.surfaces) if matches(info, vars(s))]
                if len(matches_idx) != 1:
                    raise ValueError(f"CAD face changed during fragmentation: {name}")
                face_records.append((part_idx, matches_idx[0], face))

        gmsh.option.setNumber("Mesh.MeshSizeMin", min(0.3, float(max_size_mm) * 0.25))
        gmsh.option.setNumber("Mesh.MeshSizeMax", float(max_size_mm))
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 18)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.model.mesh.generate(2)

        tags, xyz, _ = gmsh.model.mesh.getNodes()
        order = np.argsort(tags)
        tags = tags[order]
        points_mm = xyz.reshape(-1, 3)[order]

        tri_blocks, part_blocks, surf_blocks = [], [], []
        for part_idx, surf_idx, face in face_records:
            types, _, nodes = gmsh.model.mesh.getElements(2, face)
            for kind, flat in zip(types, nodes):
                if kind != 2:
                    continue
                tris = np.searchsorted(tags, flat).reshape(-1, 3)
                tri_blocks.append(tris)
                part_blocks.append(np.full(len(tris), part_idx, dtype=np.int32))
                surf_blocks.append(np.full(len(tris), surf_idx, dtype=np.int32))

    result = {
        "points_mm": points_mm.astype(np.float64),
        "triangles": np.vstack(tri_blocks).astype(np.int64) if tri_blocks else np.zeros((0, 3), dtype=np.int64),
        "part_ids": np.concatenate(part_blocks) if part_blocks else np.zeros(0, dtype=np.int32),
        "surface_ids": np.concatenate(surf_blocks) if surf_blocks else np.zeros(0, dtype=np.int32),
        "part_names": np.array(names),
    }
    if out_path is not None:
        np.savez_compressed(out_path, **result)
    return result
