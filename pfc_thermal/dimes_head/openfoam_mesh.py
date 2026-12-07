"""Gmsh CAD/tetrahedra and explicit OpenFOAM contact-baffle topology.

No external mesh-conversion utility or runtime-compiled boundary is required.
Gmsh is optional and imported only when a mesh is generated.
"""
from pathlib import Path
import numpy as np


def tetrahedral_button_mesh(g, sample_size=.0005, holder_size=.002):
    if not 0 < sample_size <= holder_size or not np.isfinite(holder_size):
        raise ValueError("Mesh sizes must be positive and sample_size <= holder_size")
    try:
        import gmsh
    except ImportError as exc:
        raise ImportError('Install the mesher with: pip install -e ".[openfoam]"') from exc
    if gmsh.isInitialized():
        raise RuntimeError("Generate the OpenFOAM mesh in a process without an active Gmsh model")
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.model.add("dimes_single_button")
        cad = gmsh.model.occ
        rn, rb = g.sample_diameter/2, g.sample_body_diameter/2
        top = g.protrusion if g.tilt_deg else 0.
        neck = cad.addCylinder(g.sample_x, g.sample_y, -g.sample_depth,
                                0, 0, g.sample_depth+top, rn)
        if g.tilt_deg and top:
            extent = g.head_diameter*2
            cutter = cad.addBox(g.sample_x-extent, g.sample_y-extent, 0,
                                2*extent, 2*extent, 2*extent)
            cad.rotate([(3, cutter)], g.sample_x, g.sample_y-rn, 0, 1, 0, 0,
                        np.radians(g.tilt_deg))
            neck = cad.cut([(3, neck)], [(3, cutter)])[0][0][1]
        body = cad.addCylinder(g.sample_x, g.sample_y, -g.sample_depth,
                                0, 0, g.sample_body_depth, rb)
        tungsten = cad.fuse([(3, neck)], [(3, body)])[0][0][1]
        head = cad.addCylinder(0, 0, -g.head_depth, 0, 0, g.head_depth, g.head_diameter/2)
        lower_hole = cad.addCylinder(g.sample_x, g.sample_y, -g.head_depth,
                                      0, 0, g.head_depth-g.lip_depth, rb)
        upper_hole = cad.addCylinder(g.sample_x, g.sample_y, -g.lip_depth,
                                      0, 0, g.lip_depth, rn)
        graphite = cad.cut([(3, head)], [(3, lower_hole), (3, upper_hole)])[0][0][1]
        _, mapping = cad.fragment([(3, tungsten)], [(3, graphite)])
        cad.synchronize()
        volumes = [[tag for dim, tag in entities if dim == 3] for entities in mapping]
        if len(volumes) != 2 or set(volumes[0]) & set(volumes[1]):
            raise RuntimeError("CAD materials overlap or fragment mapping is ambiguous")
        for name, tags in zip(("tungsten", "graphite"), volumes):
            group = gmsh.model.addPhysicalGroup(3, tags)
            gmsh.model.setPhysicalName(3, group, name)
        # Fine throughout the button and shoulder, graded into the holder.
        box = gmsh.model.mesh.field.add("Box")
        for name, value in dict(VIn=sample_size, VOut=holder_size,
                                 XMin=g.sample_x-rb-sample_size, XMax=g.sample_x+rb+sample_size,
                                 YMin=g.sample_y-rb-sample_size, YMax=g.sample_y+rb+sample_size,
                                 ZMin=-g.sample_depth-sample_size, ZMax=top+sample_size,
                                 Thickness=4*holder_size).items():
            gmsh.model.mesh.field.setNumber(box, name, value)
        gmsh.model.mesh.field.setAsBackgroundMesh(box)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 32)
        gmsh.option.setNumber("Mesh.MeshSizeMin", sample_size)
        gmsh.option.setNumber("Mesh.MeshSizeMax", holder_size)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.option.setNumber("Mesh.Algorithm3D", 10)
        gmsh.model.mesh.generate(3)
        gmsh.model.mesh.optimize("Netgen")
        node_tags, xyz, _ = gmsh.model.mesh.getNodes()
        order = np.argsort(node_tags)
        node_tags, points = node_tags[order], xyz.reshape(-1, 3)[order]
        tetrahedra, material = [], []
        for mat_id, tags in enumerate(volumes):
            for volume in tags:
                types, _, elements = gmsh.model.mesh.getElements(3, volume)
                for kind, nodes in zip(types, elements):
                    if kind != 4:
                        raise RuntimeError("Expected linear tetrahedra from Gmsh")
                    tetrahedra.append(np.searchsorted(node_tags, nodes).reshape(-1, 4))
                    material.extend([mat_id]*len(tetrahedra[-1]))
        cells = np.vstack(tetrahedra)
        return points, cells, np.asarray(material, dtype=int)
    finally:
        gmsh.finalize()


def foam_header(name, cls, location=None):
    where = f'    location "{location}";\n' if location else ""
    return f'FoamFile\n{{\n    version 2.0;\n    format ascii;\n    class {cls};\n{where}    object {name};\n}}\n\n'


def mesh_topology(points, cells, material, geometry):
    """Orient faces, identify shared contacts, and split them into paired patches."""
    pending, internal, boundary = {}, [], {}
    g = geometry
    centers = points[cells].mean(axis=1)
    volumes = abs(np.einsum("ij,ij->i", np.cross(points[cells[:, 1]]-points[cells[:, 0]],
                                                points[cells[:, 2]]-points[cells[:, 0]]),
                            points[cells[:, 3]]-points[cells[:, 0]]))/6
    if np.any(volumes <= 0):
        raise ValueError("Degenerate tetrahedra")
    def append(name, face, owner):
        boundary.setdefault(name, []).append((face, owner))
    for owner, tetrahedron in enumerate(cells):
        for local in ((0,1,2), (0,1,3), (0,2,3), (1,2,3)):
            face = tetrahedron[list(local)].copy()
            p = points[face]
            normal = np.cross(p[1]-p[0], p[2]-p[0])
            if np.dot(normal, centers[owner]-p.mean(axis=0)) > 0:
                face[[1,2]] = face[[2,1]]
            key = tuple(sorted(face))
            if key not in pending:
                pending[key] = (face, owner)
                continue
            other_face, other_owner = pending.pop(key)
            if material[owner] == material[other_owner]:
                internal.append((other_face, other_owner, owner))
            else:
                height = points[face, 2].mean()
                part = "lip" if abs(height+g.lip_depth) < 1e-9 and np.ptp(points[face, 2]) < 1e-9 else "side"
                for f, c in ((face, owner), (other_face, other_owner)):
                    append(f"{part}_{'tungsten' if material[c] == 0 else 'graphite'}", f, c)
    for face, owner in pending.values():
        p = points[face]
        c = p.mean(axis=0)
        normal = np.cross(p[1]-p[0], p[2]-p[0])
        if material[owner] == 0:
            if np.all(abs(p[:,2]+g.sample_depth) < 1e-9):
                name = "rear_tungsten"
            else:
                height = np.clip((p[:,1]-g.sample_y+g.sample_diameter/2)*np.tan(np.radians(g.tilt_deg)),
                                  0, g.protrusion)
                name = "top_tungsten" if np.all(abs(p[:,2]-height) < 1e-8) else "exposed_wall_tungsten"
        elif np.all(abs(p[:,2]) < 1e-9):
            name = "top_graphite"
        elif np.all(abs(p[:,2]+g.head_depth) < 1e-9):
            name = "base_graphite"
        elif np.all(abs(np.linalg.norm(p[:,:2], axis=1)-g.head_diameter/2) < 1e-8):
            name = "outer_graphite"
        else:
            name = "cavity_graphite"
        append(name, face, owner)
    internal.sort(key=lambda value: (value[1], value[2]))
    for part in ("side", "lip"):
        left, right = boundary.get(f"{part}_tungsten", []), boundary.get(f"{part}_graphite", [])
        if {tuple(sorted(f)) for f,_ in left} != {tuple(sorted(f)) for f,_ in right}:
            raise RuntimeError(f"Nonconformal {part} interface")
    return internal, boundary, centers, volumes


def write_poly_mesh(case, points, cells, material, internal, boundary):
    directory = Path(case)/"constant"/"polyMesh"
    directory.mkdir(parents=True, exist_ok=True)
    def write_list(name, cls, values):
        text = foam_header(name, cls, "constant/polyMesh")+str(len(values))+"\n(\n"+"\n".join(values)+"\n)\n"
        (directory/name).write_text(text, encoding="ascii")
    ordered = list(internal)
    patch_lines = []
    for name, items in boundary.items():
        start = len(ordered)
        ordered.extend((f, c, -1) for f,c in items)
        extra = ""
        if name.startswith(("side_", "lip_")):
            other = name.replace("tungsten", "graphite") if name.endswith("tungsten") else name.replace("graphite", "tungsten")
            kind = "mappedWall"
            extra = (f"    sampleMode nearestPatchFace;\n    sampleRegion region0;\n    samplePatch {other};\n"
                     "    offsetMode uniform;\n    offset (0 0 0);\n")
        else:
            kind = "wall"
        patch_lines.append(f"{name}\n{{\n    type {kind};\n    nFaces {len(items)};\n    startFace {start};\n{extra}}}")
    used = np.unique(np.concatenate([f for f,_,_ in ordered]))
    renumber = np.full(len(points), -1, dtype=int)
    renumber[used] = np.arange(len(used))
    write_list("points", "vectorField", ["("+" ".join(f"{v:.16g}" for v in p)+")" for p in points[used]])
    write_list("faces", "faceList", ["3("+" ".join(map(str, renumber[f]))+")" for f,_,_ in ordered])
    write_list("owner", "labelList", [str(c) for _,c,_ in ordered])
    write_list("neighbour", "labelList", [str(n) for _,_,n in internal])
    write_list("boundary", "polyBoundaryMesh", patch_lines)
    zones = []
    for value, name in enumerate(("tungsten", "graphite")):
        ids = np.flatnonzero(material == value)
        zones.append(f"{name}\n{{\n    type cellZone;\n    cellLabels List<label>\n{len(ids)}\n(\n"
                     +"\n".join(map(str, ids))+"\n);\n}")
    write_list("cellZones", "regIOobject", zones)
    return ordered
