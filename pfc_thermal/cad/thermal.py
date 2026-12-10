"""Optional P1 tetrahedral FEM solvers with enthalpy and explicit face laws.

CADPartSolver resolves one insert against a prescribed graphite reservoir,
matching the existing WEST comparison. CADAssemblySolver solves every part,
coupled through the face laws of their shared, conformal interfaces.
Meshes and CAD measures arrive in mm; thermal arrays are SI internally.
"""
from dataclasses import dataclass
from importlib.util import find_spec
from time import perf_counter
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, cg, spsolve
from ..boundary import BoundaryConditions, STEFAN_BOLTZMANN


def p1_gradients(points, cells):
    """Volumes and constant barycentric gradients (cells x 4 x 3) of linear tetrahedra."""
    p = points[cells]
    edges = p[:, 1:]-p[:, :1]
    volumes = abs(np.linalg.det(edges))/6
    if np.any(volumes <= 0):
        raise ValueError("Degenerate tetrahedron")
    # Rows of inv(edges).T are the gradients of barycentric coordinates 1..3.
    inverse = np.linalg.inv(edges).transpose(0, 2, 1)
    return volumes, np.concatenate((-inverse.sum(axis=1, keepdims=True), inverse), axis=1)


def sparsity(rows, cols, n):
    """Fixed CSR pattern: (scatter, indices, indptr, diagonal) for one-bincount assembly."""
    keys, scatter = np.unique(rows.astype(np.int64)*n+cols, return_inverse=True)
    indptr = np.r_[0, np.cumsum(np.bincount(keys//n, minlength=n))]
    return scatter, keys % n, indptr, np.searchsorted(keys, np.arange(n, dtype=np.int64)*(n+1))


def gap_factor(eps_a, eps_b):
    """Gray exchange factor 1/(1/eps_a+1/eps_b-1) across a vacuum gap."""
    denominator = eps_a+eps_b-eps_a*eps_b
    return np.divide(eps_a*eps_b, denominator, out=np.zeros_like(denominator), where=denominator > 0)


def _measure_scale(exact, meshed, label):
    # Straight facets/tetrahedra under-represent curved CAD; rescale to the B-rep.
    if exact == meshed == 0:
        return 1.
    scale = exact/meshed if meshed > 0 else np.inf
    if not abs(scale-1) < .1:
        raise ValueError(f"Mesh and CAD {label} measures differ by more than 10%; check labels or refine")
    return float(scale)


@dataclass
class FEMResult:
    time: np.ndarray
    temperature: np.ndarray
    surface_max: np.ndarray
    energy_in: np.ndarray
    energy_out: np.ndarray
    energy_internal: np.ndarray
    balance_error_J: np.ndarray
    solve_seconds: float
    iterations: int

    def save(self, path, solver=None):
        geometry = {} if solver is None else dict(points_mm=solver.points*1e3, tetrahedra=solver.cells,
            global_node_ids=solver.global_nodes, part_name=solver.part_name,
            **{kind+"_triangles":faces for kind,faces in solver.faces.items()})
        np.savez_compressed(path, **vars(self), **geometry)


class CADPartSolver:
    """Solve one CAD solid against a prescribed side reservoir, SI/K units.

    P1 conduction, lumped nodal enthalpy/capacity and surface quadrature.
    k(T) is evaluated at element mean T; radiation at boundary vertices.
    Material density is fixed at initialization. No phase change or evaporation.
    Heated surfaces accept a uniform *perpendicular* heat flux [W/m2].
    With exact_measures, lumped volume and face areas are rescaled to the exact
    B-rep measures, removing the straight-facet deficit on curved CAD faces.
    """
    def __init__(self, mesh, part_name, h_side=750., T_graphite=300., T_vessel=300., exact_measures=True):
        if not np.isfinite(h_side) or h_side < 0:
            raise ValueError("Side conductance must be finite and nonnegative")
        begun = perf_counter()
        self.mesh, self.part_name = mesh, part_name
        part = mesh.assembly.parts[part_name]
        self.material = part.material
        if self.material is None:
            raise ValueError("Assign a material before creating the thermal solver")
        cells = mesh.tetrahedra[mesh.part_ids == mesh.part_names.index(part_name)]
        self.global_nodes = np.unique(cells)
        if not len(self.global_nodes):
            raise ValueError("Part contains no volume elements")
        self.points = mesh.points_mm[self.global_nodes]*1e-3
        self.cells = np.searchsorted(self.global_nodes, cells)
        self.volumes, gradients = p1_gradients(self.points, self.cells)
        self.unit_stiffness = self.volumes[:, None, None]*np.einsum("eik,ejk->eij", gradients, gradients)
        # Fixed CSR pattern: each assembly is one weighted bincount into it.
        n = len(self.points)
        rows = np.broadcast_to(self.cells[:, :, None], self.unit_stiffness.shape).ravel()
        cols = np.broadcast_to(self.cells[:, None, :], self.unit_stiffness.shape).ravel()
        self._scatter, self._indices, self._indptr, self._diagonal = sparsity(rows, cols, n)
        self.node_volume = np.bincount(self.cells.ravel(), weights=np.repeat(self.volumes/4, 4), minlength=n)
        self.areas = {kind:np.zeros(n) for kind in ("heated", "side_contact", "vacuum")}
        self.faces = {}
        for (name, kind), triangles in mesh.triangles.items():
            if name != part_name:
                continue
            if kind not in self.areas:
                raise NotImplementedError(f"The insert backend cannot solve {kind!r} faces; use CADAssemblySolver")
            faces = np.searchsorted(self.global_nodes, triangles)
            if np.any(faces >= len(self.global_nodes)) or not np.array_equal(self.global_nodes[faces], triangles):
                raise ValueError("Boundary triangle is not part of this solid")
            p = self.points[faces]
            area = np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1)/2
            self.areas[kind] += np.bincount(faces.ravel(), weights=np.repeat(area/3, 3), minlength=n)
            self.faces[kind] = faces
        self.measure_scale = {}
        if exact_measures:
            exact = dict(volume=part.volume_mm3*1e-9, **{kind:sum(s.area_mm2 for s in part.surfaces if s.kind == kind)*1e-6
                                                         for kind in self.areas})
            for kind, lumped in dict(volume=self.node_volume, **self.areas).items():
                if exact[kind] == lumped.sum() == 0:
                    continue
                self.measure_scale[kind] = _measure_scale(exact[kind], lumped.sum(), kind)
                lumped *= self.measure_scale[kind]
        self.top = self.areas["heated"] > 0
        if not np.any(self.top):
            raise ValueError("Assign at least one heated surface to track top temperature")
        self.boundary = BoundaryConditions(h_contact_side=h_side, h_contact_bottom=0.,
                                          T_graphite=T_graphite, T_vessel=T_vessel)
        self.setup_seconds = perf_counter()-begun

    def _matrix(self, element_values, diagonal=0.):
        data = np.bincount(self._scatter, weights=element_values.ravel(), minlength=len(self._indices))
        data[self._diagonal] += diagonal
        return csr_matrix((data, self._indices, self._indptr), shape=(len(self.points),)*2)

    def _stiffness(self, T, diagonal=0.):
        k = self.material.k(T[self.cells].mean(axis=1))
        if np.any(~np.isfinite(k)) or np.any(k <= 0):
            raise ValueError("Conductivity must be finite and positive")
        return self._matrix(self.unit_stiffness*k[:, None, None], diagonal)

    def _linear_solve(self, matrix, rhs, guess):
        # SPD and capacity-dominated (alpha*dt/h^2 ~ 1): Jacobi-CG converges in a
        # few dozen steps. Solving for the correction keeps its tolerance relative
        # to the update, not to the absolute temperature. Direct solve as fallback.
        residual = rhs-matrix@guess
        correction, info = cg(matrix, residual, rtol=1e-10, atol=0., maxiter=1000,
                              M=diags(1/matrix.data[self._diagonal]))
        if info != 0:
            correction = spsolve(matrix.tocsc(), residual)
        return guess+correction

    def _boundary_terms(self, T, t):
        bc, mat = self.boundary, self.material
        vessel, graphite = bc.vessel_temperature(t), bc.graphite_temperature(t)
        eps = mat.eps(T)
        vacuum = (self.areas["heated"]+self.areas["vacuum"])*bc.linearized_top_radiation_coeff(T, eps, vessel)
        side = self.areas["side_contact"]*(bc.h_contact_side+bc.linearized_graphite_gap_coeff(T, eps, graphite))
        return vacuum+side, vacuum*vessel+side*graphite

    def solve(self, q_perp, duration=.2, dt=.01, T_initial=300., tolerance_K=1e-7):
        if (not all(np.isfinite(v) and v > 0 for v in (duration, dt, T_initial, tolerance_K))):
            raise ValueError("Positive finite integration parameters required")
        flux = q_perp if callable(q_perp) else lambda t:q_perp
        n = int(np.ceil(duration/dt)); time = np.linspace(0, duration, n+1); step=duration/n
        mat = self.material
        if T_initial >= mat.melting_point:
            raise ValueError("The solid CAD backend does not model phase change")
        mass = mat.rho(np.full(len(self.points), T_initial))*self.node_volume
        if np.any(~np.isfinite(mass)) or np.any(mass <= 0):
            raise ValueError("Density and nodal mass must be finite and positive")
        T = np.full(len(mass), T_initial)
        history, peaks = [T.copy()], [T_initial]
        incoming, outgoing, internal = [0.], [0.], [0.]
        iterations = 0; begun = perf_counter()
        for t in time[1:]:
            q = float(flux(t-step/2))
            if not np.isfinite(q) or q < 0:
                raise ValueError("Perpendicular heat flux must be finite and nonnegative")
            load = self.areas["heated"]*q
            previous = T.copy()
            for iteration in range(100):
                delta = T-previous
                dh = mat.enthalpy_change(T, previous)
                secant = np.divide(dh, delta, out=np.array(mat.cp(T), copy=True), where=abs(delta)>1e-8)
                capacity = mass*secant/step
                h, env = self._boundary_terms(T, t)
                system = self._stiffness(T, capacity+h)
                candidate = self._linear_solve(system, capacity*previous+env+load, T)
                if np.any(~np.isfinite(candidate)) or np.any(candidate <= 0):
                    raise RuntimeError("Invalid thermal iterate; reduce timestep")
                if candidate.max() >= mat.melting_point:
                    raise RuntimeError("CAD temperature reached the material phase-change threshold; this backend models solids only")
                change = np.max(abs(candidate-T)); T = candidate
                iterations += 1
                if change < tolerance_K:
                    # Check the actual nonlinear residual, not just iterate change.
                    h, env = self._boundary_terms(T, t)
                    residual = mass*mat.enthalpy_change(T, previous)/step+self._stiffness(T)@T+h*T-env-load
                    if np.max(abs(residual)) < max(1e-7, np.max(abs(load))*1e-8):
                        break
            else:
                raise RuntimeError("Nonlinear thermal step did not converge")
            incoming.append(incoming[-1]+step*float(load.sum()))
            outgoing.append(outgoing[-1]+step*float(np.sum(h*T-env)))
            internal.append(float(np.sum(mass*mat.enthalpy_change(T, T_initial))))
            history.append(T.copy()); peaks.append(float(T[self.top].max()))
        incoming, outgoing, internal = map(np.asarray, (incoming, outgoing, internal))
        return FEMResult(time, np.asarray(history), np.asarray(peaks), incoming, outgoing, internal,
            incoming-outgoing-internal, perf_counter()-begun, iterations)


@dataclass
class AssemblyResult:
    time: np.ndarray
    snapshot_time: np.ndarray
    temperature: np.ndarray
    surface_max: dict
    part_max: dict
    energy_in: np.ndarray
    energy_radiated: np.ndarray
    energy_fixed: np.ndarray
    energy_internal: np.ndarray
    balance_error_J: np.ndarray
    solve_seconds: float
    iterations: int

    @property
    def peak_temperature(self) -> float:
        return float(max(np.max(v) for v in self.part_max.values()))

    @property
    def max_energy_residual(self) -> float:
        return float(np.max(np.abs(self.balance_error_J)))

    def part_temperature(self, solver, name, snapshot=-1):
        """(global mesh node ids, temperatures [K]) of one part at a snapshot."""
        return solver.part_nodes[name], self.temperature[snapshot][solver.part_dofs[name]]

    def save(self, path, solver):
        arrays = {key: value for key, value in vars(self).items() if not isinstance(value, dict)}
        for name in solver.part_names:
            arrays[f"{name}_global_node_ids"] = solver.part_nodes[name]
            arrays[f"{name}_dofs"] = solver.part_dofs[name]
            arrays[f"{name}_part_max"] = self.part_max[name]
            if name in self.surface_max:
                arrays[f"{name}_surface_max"] = self.surface_max[name]
        np.savez_compressed(path, part_names=np.array(solver.part_names), points_mm=solver.mesh.points_mm, **arrays)

    def save_snapshot(self, path, solver, snapshot=-1):
        """Save a single snapshot's tetrahedral mesh and per-part nodal temperatures to NPZ."""
        part_temps = {}
        for name in solver.part_names:
            nodes, temps = self.part_temperature(solver, name, snapshot=snapshot)
            part_temps[f"{name}_nodes"] = nodes
            part_temps[f"{name}_T"] = temps
        np.savez_compressed(
            path,
            time_s=float(self.snapshot_time[snapshot]),
            points_mm=solver.mesh.points_mm,
            tetrahedra=solver.mesh.tetrahedra,
            part_ids=solver.mesh.part_ids,
            part_names=np.array(solver.part_names),
            dofs_temperature_K=self.temperature[snapshot],
            **part_temps,
        )


class CADAssemblySolver:
    """Coupled P1 conduction in every CAD part on the shared conformal mesh, SI/K.

    Each part keeps its own nodal temperatures. 'bonded' interfaces share their
    nodes (perfect contact); 'side_contact' interfaces link coincident nodes by
    h_contact plus gray-gap radiation; coincident 'vacuum' faces exchange gap
    radiation only. External 'heated' and 'vacuum' faces radiate to the vessel,
    'heated' faces also receive the perpendicular flux [W/m2], and
    'fixed_temperature' faces are held at T_fixed. Lumping, exact-measure
    rescaling and Picard/CG stepping follow CADPartSolver.
    """
    INTERFACE_LAWS = ("bonded", "side_contact", "vacuum")
    EXTERNAL_LAWS = ("heated", "vacuum", "fixed_temperature", "convective")

    def __init__(self, mesh, h_contact=750., T_vessel=300., T_fixed=300.,
                 exact_measures=True, convective_cooling=None):
        if not np.isfinite(h_contact) or h_contact < 0:
            raise ValueError("Contact conductance must be finite and nonnegative")
        if not np.isfinite(T_fixed) or T_fixed <= 0:
            raise ValueError("Fixed temperature must be finite and positive")
        begun = perf_counter()
        self.mesh, self.h_contact, self.T_fixed = mesh, float(h_contact), float(T_fixed)
        self.boundary = BoundaryConditions(T_vessel=T_vessel)
        self.convective_cooling = convective_cooling
        self.part_names = list(mesh.part_names)
        parts = [mesh.assembly.parts[name] for name in self.part_names]
        self.materials = [part.material for part in parts]
        if any(material is None for material in self.materials):
            raise ValueError("Assign every part a material before creating the thermal solver")
        points = mesh.points_mm*1e-3
        # One temperature entry per (part, node): interface nodes are duplicated.
        self.part_nodes, cells, starts = {}, [], [0]
        for i, name in enumerate(self.part_names):
            part_cells = mesh.tetrahedra[mesh.part_ids == i]
            nodes = np.unique(part_cells)
            if not len(nodes):
                raise ValueError(f"Part {name} contains no volume elements")
            self.part_nodes[name] = nodes
            cells.append(starts[-1]+np.searchsorted(nodes, part_cells))
            starts.append(starts[-1]+len(nodes))
        self._starts, n_entries = starts, starts[-1]
        self._element_starts = np.r_[0, np.cumsum([len(c) for c in cells])]
        entry_node = np.concatenate([self.part_nodes[name] for name in self.part_names])
        index = {name: i for i, name in enumerate(self.part_names)}
        def entries(i, nodes):
            own = self.part_nodes[self.part_names[i]]
            local = np.minimum(np.searchsorted(own, nodes), len(own)-1)
            if not np.array_equal(own[local], nodes):
                raise ValueError("Boundary triangle is not part of its solid")
            return starts[i]+local
        def areas(nodes):
            p = points[nodes]
            return np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1)/2
        def cad_area(part, kind, partner):
            return 1e-6*sum(s.area_mm2 for s in part.surfaces if s.kind == kind
                            and (partner in s.neighbors if partner else not s.neighbors))
        # A triangle labeled by two parts is an interface; by one part, external.
        groups = list(mesh.triangles)
        stacked = np.vstack([np.sort(mesh.triangles[key], axis=1) for key in groups])
        group = np.repeat(np.arange(len(groups)), [len(mesh.triangles[key]) for key in groups])
        _, inverse, counts = np.unique(stacked, axis=0, return_inverse=True, return_counts=True)
        inverse = inverse.ravel()
        if np.any(counts > 2):
            raise ValueError("A boundary triangle is shared by more than two parts")
        order = np.argsort(inverse, kind="stable")
        shared = order[counts[inverse[order]] == 2]
        first, second = shared[0::2], shared[1::2]
        external = np.flatnonzero(counts[inverse] == 1)
        self.heated_area, self.vacuum_area = np.zeros(n_entries), np.zeros(n_entries)
        self.convective_area = np.zeros(n_entries)
        self.heated_faces = []  # (part_name, global_tri_nodes, entry_tri_ids, area_m2, scale)
        self.measure_scale, fixed, bonded, pairs = {}, [], [], []
        for g, (name, kind) in enumerate(groups):
            rows = external[group[external] == g]
            if not len(rows):
                continue
            if kind not in self.EXTERNAL_LAWS:
                raise ValueError(f"{name}: unshared {kind!r} faces need a solved partner part")
            nodes = entries(index[name], stacked[rows])
            if kind == "fixed_temperature":
                fixed.append(nodes.ravel())
                continue
            area = areas(stacked[rows])
            scale = _measure_scale(cad_area(parts[index[name]], kind, None), area.sum(), f"{name}/{kind}") if exact_measures else 1.
            self.measure_scale[f"{name}/{kind}"] = scale
            if kind == "heated":
                target = self.heated_area
            elif kind == "convective":
                target = self.convective_area
            else:
                target = self.vacuum_area
            target += np.bincount(nodes.ravel(), np.repeat(scale*area/3, 3), n_entries)
            if kind == "heated":
                self.heated_faces.append((name, stacked[rows].copy(), nodes.copy(), area.copy(), float(scale)))
        if np.any(self.convective_area > 0) and self.convective_cooling is None:
            raise ValueError(
                "Mesh contains 'convective' faces; pass convective_cooling=ConvectiveCooling(h_coolant=..., T_coolant=...)"
            )
        for ga, gb in np.unique(np.c_[group[first], group[second]], axis=0):
            (name_a, kind), (name_b, kind_b) = groups[ga], groups[gb]
            if kind != kind_b or name_a == name_b:
                raise ValueError(f"Interface {name_a}/{name_b} needs the same law on both sides, got {kind!r} and {kind_b!r}")
            if kind not in self.INTERFACE_LAWS:
                raise ValueError(f"{kind!r} cannot be an interface law ({name_a}/{name_b})")
            nodes = stacked[first[(group[first] == ga) & (group[second] == gb)]]
            a, b = entries(index[name_a], nodes).ravel(), entries(index[name_b], nodes).ravel()
            if kind == "bonded":
                bonded.append((a, b))
                continue
            area = areas(nodes)
            key = f"{name_a}|{name_b}/{kind}"
            scale = _measure_scale(cad_area(parts[index[name_a]], kind, name_b), area.sum(), key) if exact_measures else 1.
            self.measure_scale[key] = scale
            nodal = np.bincount(a, np.repeat(scale*area/3, 3), n_entries)
            a, unique = np.unique(a, return_index=True)
            pairs.append((a, b[unique], nodal[a], np.full(len(a), self.h_contact if kind == "side_contact" else 0.)))
        # Bonded interfaces merge entries into shared temperature unknowns.
        if bonded:
            a, b = (np.concatenate(side) for side in zip(*bonded))
            graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(n_entries, n_entries))
            _, self.entry_dof = connected_components(graph, directed=False)
        else:
            self.entry_dof = np.arange(n_entries)
        n = self.n_dofs = int(self.entry_dof.max())+1
        self.part_dofs = {name: self.entry_dof[starts[i]:starts[i+1]] for i, name in enumerate(self.part_names)}
        if pairs:
            entry_a, entry_b, self.pair_area, self.pair_h = (np.concatenate(column) for column in zip(*pairs))
        else:
            entry_a, entry_b, self.pair_area, self.pair_h = np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros(0)
        self._pair_entries = entry_a, entry_b
        self.pair_a, self.pair_b = self.entry_dof[entry_a], self.entry_dof[entry_b]
        if np.any(self.pair_a == self.pair_b):
            raise ValueError("A node cannot be both bonded and on a contact/vacuum interface with the same part")
        self.fixed = np.zeros(n, bool)
        if fixed:
            self.fixed[self.entry_dof[np.concatenate(fixed)]] = True
        cells = np.vstack(cells)
        volumes, gradients = p1_gradients(points, entry_node[cells])
        self.unit_stiffness = volumes[:, None, None]*np.einsum("eik,ejk->eij", gradients, gradients)
        self.cells = self.entry_dof[cells]
        self.entry_volume = np.bincount(cells.ravel(), np.repeat(volumes/4, 4), n_entries)
        if exact_measures:
            for i, (name, part) in enumerate(zip(self.part_names, parts)):
                entry = slice(starts[i], starts[i+1])
                scale = _measure_scale(part.volume_mm3*1e-9, self.entry_volume[entry].sum(), f"{name}/volume")
                self.measure_scale[f"{name}/volume"] = scale
                self.entry_volume[entry] *= scale
        rows = np.broadcast_to(self.cells[:, :, None], self.unit_stiffness.shape).ravel()
        cols = np.broadcast_to(self.cells[:, None, :], self.unit_stiffness.shape).ravel()
        pa, pb = self.pair_a, self.pair_b
        self._scatter, self._indices, self._indptr, self._diagonal = sparsity(
            np.r_[rows, pa, pb, pa, pb], np.r_[cols, pa, pb, pb, pa], n)
        n_tet_vals = len(rows)
        self._tet_scatter = self._scatter[:n_tet_vals]
        self._pair_scatter = self._scatter[n_tet_vals:]
        self._nnz = len(self._indices)
        self._work_csr = csr_matrix((np.zeros(self._nnz, dtype=float), self._indices, self._indptr), shape=(n, n))
        data_rows = np.repeat(np.arange(n), np.diff(self._indptr))
        self._fixed_entries = self.fixed[data_rows] | self.fixed[self._indices]
        self.heated_dofs = {}
        for i, name in enumerate(self.part_names):
            entry = slice(starts[i], starts[i+1])
            if np.any(self.heated_area[entry] > 0):
                self.heated_dofs[name] = np.unique(self.entry_dof[entry][self.heated_area[entry] > 0])
        # Compute exact outward unit normals for all external heated triangles.
        self._heated_geometry = []
        if self.heated_faces:
            opp_by_part = {}
            for i, name in enumerate(self.part_names):
                tets = mesh.tetrahedra[mesh.part_ids == i]
                face_map = {}
                for f0, f1, f2, opp in ((0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 3, 1), (1, 2, 3, 0)):
                    tri = np.sort(tets[:, [f0, f1, f2]], axis=1)
                    for row_idx in range(len(tri)):
                        face_map[(int(tri[row_idx, 0]), int(tri[row_idx, 1]), int(tri[row_idx, 2]))] = int(tets[row_idx, opp])
                opp_by_part[name] = face_map
            for name, tri_nodes, entry_tris, area, scale in self.heated_faces:
                p = points[tri_nodes]
                centers = p.mean(axis=1)
                nvec = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
                nvec /= np.linalg.norm(nvec, axis=1, keepdims=True)
                face_map = opp_by_part[name]
                opp_ids = np.array([face_map[(int(a), int(b), int(c))] for a, b, c in tri_nodes], dtype=int)
                flip = np.einsum("ij,ij->i", nvec, points[opp_ids]-p[:, 0]) > 0
                nvec[flip] *= -1.0
                self._heated_geometry.append((name, centers, nvec, self.entry_dof[entry_tris], area, scale))
        self.heated_geometry = self._heated_geometry
        self.setup_seconds = perf_counter()-begun

    def assemble_nodal_power(self, flux_fn):
        """Assemble incident power [W] per DOF from flux_fn(part_name, centers_m, normals) -> q_perp [W/m2]."""
        load = np.zeros(self.n_dofs, dtype=float)
        for name, centers, normals, dof_tris, area, scale in self.heated_geometry:
            q = np.asarray(flux_fn(name, centers, normals), dtype=float)
            if q.shape != area.shape or not np.all(np.isfinite(q)) or np.any(q < 0):
                raise ValueError(f"Expected finite nonnegative flux per heated triangle on {name}")
            load += np.bincount(dof_tris.ravel(), np.repeat(scale*area*q/3.0, 3), minlength=self.n_dofs)
        return load

    def make_directional_flux_callback(
        self,
        buttons,
        probe_time,
        probe_q_parallel,
        edges,
        field_time,
        field_r_phi_z,
        radial_scale_fn=None,
        button_prefix="button_",
    ):
        """Build a time-dependent shadowed ``nodal_power(t)`` callback for DiMES head assemblies."""
        import warnings
        from ..diiid.processing import normalize_downward_bfield, piecewise_linear_bin_average

        mean_flux = piecewise_linear_bin_average(probe_time, probe_q_parallel, edges)
        ft = np.asarray(field_time, dtype=float)
        field = np.asarray(field_r_phi_z, dtype=float)

        tilted = [b for b in buttons if b.tilt_deg > 0 and b.protrusion > 0]
        if tilted and len(field):
            mid_b = np.median(field, axis=0)
            if np.all(np.isfinite(mid_b)) and mid_b[2] != 0.0:
                _, d_mid = normalize_downward_bfield(mid_b)
                if abs(d_mid[1]) > 0.1 and all(b.ramp_sign * d_mid[1] < 0.0 for b in tilted):
                    warnings.warn(
                        "Incoming toroidal field-line direction opposes all tilted button ramps "
                        f"(d_y={d_mid[1]:+.3f}, ramp_sign={tilted[0].ramp_sign:+d}). "
                        "Tilted button tops will face away from the heat flux; verify flow_sign "
                        "and refresh any pre-v0.2 cached EFIT history.",
                        UserWarning,
                        stacklevel=2,
                    )

        prepped = []
        for name, centers, normals, dof_tris, area, scale in self.heated_geometry:
            r_scale = np.ones(len(centers)) if radial_scale_fn is None else np.asarray(radial_scale_fn(centers[:, 0]), float)
            origins = centers.copy()
            sidewall = np.abs(normals[:, 2]) < 0.25
            if np.any(sidewall) and name.startswith(button_prefix):
                b = buttons[int(name[len(button_prefix):])]
                origins[sidewall, :2] = (
                    np.array([b.sample_x, b.sample_y])
                    + normals[sidewall, :2] * (b.sample_diameter * 0.5 * (1.0 + 1e-7))
                )
            else:
                origins += normals * 1e-7
            prepped.append((origins, normals, dof_tris, area, scale, r_scale))

        def nodal_power(time_s):
            idx = int(np.clip(np.searchsorted(edges, time_s) - 1, 0, len(mean_flux) - 1))
            q_ref = mean_flux[idx]
            load = np.zeros(self.n_dofs, dtype=float)
            if q_ref <= 0.0:
                return load
            b_vec = np.array([np.interp(time_s, ft, comp) for comp in field.T])
            _, d = normalize_downward_bfield(b_vec)
            for origins, normals, dof_tris, area, scale, r_scale in prepped:
                proj = np.maximum(0.0, -(normals @ d))
                active = proj > 0.0
                q_face = np.zeros(len(area), dtype=float)
                if np.any(active):
                    vis = np.logical_and.reduce([b.visible_along(*origins[active].T, d) for b in buttons])
                    q_face[active] = q_ref * r_scale[active] * proj[active] * vis
                load += np.bincount(dof_tris.ravel(), np.repeat(scale * area * q_face / 3.0, 3), minlength=self.n_dofs)
            return load

        return nodal_power

    def make_raytraced_flux_callback(
        self,
        q_parallel,
        *,
        incoming_direction=None,
        field_fn=None,
        frame=None,
        extra_occluder=None,
        radial_scale_fn=None,
        psi_scale_fn=None,
        b_ref_T=None,
        step_m=0.005,
        max_length_m=0.5,
        offset_m=1e-5,
        backend="auto",
    ):
        """Build a 3D BVH ray-traced ``nodal_power(t)`` callback for any CAD assembly.

        - **Level 1 (straight-ray CAD shadowing)**: pass ``incoming_direction`` (3-vector).
        - **Level 2 (curved 3D tokamak field-line tracing)**: pass ``field_fn(R, Z) -> (BR, Bphi, BZ, psi_N)``
          (e.g. :class:`EFITFieldAdapter` or :class:`AnalyticTokamakField`) and optional
          ``frame`` (:class:`TokamakFrame`) and ``extra_occluder`` (surrounding tokamak/divertor tiles).
        ``q_parallel`` may be a constant [W/m²] or a callable ``q_parallel(time_s) -> W/m²``.
        Returns ``(nodal_power_callback, raytrace_result)``.
        """
        from .raytrace import SurfaceOccluder, TokamakFrame, trace_efit_field_lines

        if (incoming_direction is None) == (field_fn is None):
            raise ValueError("Pass exactly one of incoming_direction (Level 1) or field_fn (Level 2)")
        if not self.heated_geometry:
            raise ValueError("Assembly contains no 'heated' surfaces for ray-traced flux")

        all_centers = np.vstack([c for _, c, _, _, _, _ in self.heated_geometry])
        all_normals = np.vstack([n for _, _, n, _, _, _ in self.heated_geometry])
        slices = []
        cursor = 0
        for _, centers, _, dof_tris, area, scale in self.heated_geometry:
            nxt = cursor + len(area)
            slices.append((slice(cursor, nxt), centers, dof_tris, area, scale))
            cursor = nxt

        if incoming_direction is not None:
            occluder = SurfaceOccluder.from_cad_mesh(self.mesh, backend=backend)
            if extra_occluder is not None:
                occluder = occluder.combine(extra_occluder, backend=backend)
            rt = occluder.trace_straight(
                all_centers, all_normals, incoming_direction, offset_m=offset_m, max_distance_m=max(max_length_m, 2.0)
            )
            spatial_weight = rt.projection * rt.visible
        else:
            tok_frame = frame if frame is not None else TokamakFrame()
            local_occ = SurfaceOccluder.from_cad_mesh(self.mesh, backend=backend)
            tok_verts = tok_frame.local_to_tokamak_points(local_occ.vertices_m)
            tok_occ = SurfaceOccluder(tok_verts, local_occ.triangles, backend=backend)
            if extra_occluder is not None:
                tok_occ = tok_occ.combine(extra_occluder, backend=backend)
            rt = trace_efit_field_lines(
                tok_occ,
                all_centers,
                all_normals,
                field_fn,
                frame=tok_frame,
                step_m=step_m,
                max_length_m=max_length_m,
                offset_m=offset_m,
            )
            spatial_weight = rt.projection * rt.visible
            if psi_scale_fn is not None and rt.psi_n is not None:
                psi_scale = np.asarray(psi_scale_fn(rt.psi_n), dtype=float)
                psi_scale = np.where(np.isfinite(psi_scale), np.maximum(psi_scale, 0.0), 0.0)
                spatial_weight = spatial_weight * psi_scale
            if b_ref_T is not None and float(b_ref_T) > 0.0:
                b_scale = np.where(np.isfinite(rt.b_mag_T), np.maximum(rt.b_mag_T, 0.0), 0.0) / float(b_ref_T)
                spatial_weight = spatial_weight * b_scale

        # Pre-assemble unit-q_parallel nodal power [W / (W/m^2)] = effective projected area [m^2] per DOF.
        unit_load = np.zeros(self.n_dofs, dtype=float)
        for sl, centers, dof_tris, area, scale in slices:
            w = spatial_weight[sl]
            if radial_scale_fn is not None:
                r_scale = np.asarray(radial_scale_fn(centers[:, 0]), dtype=float)
                if not np.all(np.isfinite(r_scale)) or np.any(r_scale < 0.0):
                    raise ValueError("radial_scale_fn must return finite nonnegative values")
                w = w * r_scale
            unit_load += np.bincount(dof_tris.ravel(), np.repeat(scale * area * w / 3.0, 3), minlength=self.n_dofs)

        q_fn = q_parallel if callable(q_parallel) else (lambda _t, _q=float(q_parallel): _q)

        def nodal_power(time_s):
            q_val = float(q_fn(time_s))
            if not np.isfinite(q_val) or q_val < 0.0:
                raise ValueError("q_parallel must be finite and nonnegative")
            return unit_load * q_val

        return nodal_power, rt

    def _per_part(self, function, *arrays):
        """function(material, *values) on every (part, node) entry, values taken per unknown."""
        out = np.empty(len(self.entry_dof))
        for i, material in enumerate(self.materials):
            entry = slice(self._starts[i], self._starts[i+1])
            out[entry] = function(material, *(a[self.entry_dof[entry]] for a in arrays))
        return out

    def _enthalpy(self, T, reference):
        return self._per_part(lambda material, a, b: material.enthalpy_change(a, b), T, reference)

    def _assemble_into_work(self, tet_k, pair_g, diagonal=None):
        """Assemble tet stiffness + pair exchange (+ optional diagonal) in-place into self._work_csr."""
        data = np.bincount(self._tet_scatter, weights=(self.unit_stiffness*tet_k[:, None, None]).ravel(),
                           minlength=self._nnz)
        if len(pair_g):
            pair_vals = np.concatenate((pair_g, pair_g, -pair_g, -pair_g))
            data += np.bincount(self._pair_scatter, weights=pair_vals, minlength=self._nnz)
        if diagonal is not None:
            data[self._diagonal] += diagonal
        self._work_csr.data = data
        return self._work_csr

    def _operator(self, T, vessel, t=0.0):
        """Element conductivity, pair conductance/tangent, external radiation, and convective cooling."""
        mean = T[self.cells].mean(axis=1)
        k = np.empty(len(self.cells))
        for i, material in enumerate(self.materials):
            element = slice(self._element_starts[i], self._element_starts[i+1])
            k[element] = material.k(mean[element])
        if np.any(~np.isfinite(k)) or np.any(k <= 0):
            raise ValueError("Conductivity must be finite and positive")
        eps = self._per_part(lambda material, t_val: material.eps(t_val), T)
        Ta, Tb = np.maximum(T[self.pair_a], 10.), np.maximum(T[self.pair_b], 10.)
        factor = gap_factor(eps[self._pair_entries[0]], eps[self._pair_entries[1]])
        g = self.pair_area*(self.pair_h+factor*STEFAN_BOLTZMANN*(Ta+Tb)*(Ta*Ta+Tb*Tb))
        g_jac = self.pair_area*(self.pair_h+factor*STEFAN_BOLTZMANN*2.0*(Ta**3+Tb**3))
        entry_T = np.maximum(T[self.entry_dof], 10.)
        ext_area_eps = (self.heated_area+self.vacuum_area)*eps*STEFAN_BOLTZMANN
        h = ext_area_eps*(entry_T+vessel)*(entry_T**2+vessel**2)
        h_jac = ext_area_eps*4.0*entry_T**3
        if self.convective_cooling is not None and np.any(self.convective_area > 0):
            conv_mask = self.convective_area > 0
            q_c, dq_c = self.convective_cooling.flux_and_derivative(entry_T[conv_mask], t)
            q_conv = np.bincount(self.entry_dof[conv_mask], self.convective_area[conv_mask] * q_c, self.n_dofs)
            q_conv_jac = np.bincount(self.entry_dof[conv_mask], self.convective_area[conv_mask] * dq_c, self.n_dofs)
        else:
            q_conv = np.zeros(self.n_dofs)
            q_conv_jac = np.zeros(self.n_dofs)
        return (
            k, g, g_jac,
            np.bincount(self.entry_dof, h, self.n_dofs),
            np.bincount(self.entry_dof, h_jac, self.n_dofs),
            q_conv, q_conv_jac,
        )

    def _linear_solve_delta(self, matrix, rhs, rtol=1e-10, preconditioner=None):
        """Solve SPD update system matrix @ delta = rhs with fixed DOFs zeroed."""
        rhs_mod = rhs.copy()
        rhs_mod[self.fixed] = 0.
        matrix.data[self._fixed_entries] = 0.
        matrix.data[self._diagonal[self.fixed]] = 1.
        if preconditioner is None:
            inv_diag = 1.0 / matrix.data[self._diagonal]
            M = LinearOperator(matrix.shape, matvec=lambda v: inv_diag * v, dtype=float)
        else:
            M = preconditioner
        delta, info = cg(matrix, rhs_mod, rtol=rtol, atol=0., maxiter=1000, M=M)
        if info != 0:
            delta = spsolve(matrix.tocsc(), rhs_mod)
        return delta

    def solve(self, q_perp=0., duration=None, dt=.01, T_initial=300., tolerance_K=1e-7,
              snapshot_interval=None, nodal_power=None, allow_above_melting=False,
              preconditioner="auto", *, t_total=None, progress_callback=None):
        if duration is not None and t_total is not None and not np.isclose(duration, t_total):
            raise ValueError("Pass either duration or t_total, not conflicting values")
        duration = 0.2 if (duration is None and t_total is None) else float(duration if duration is not None else t_total)
        if (not all(np.isfinite(v) and v > 0 for v in (duration, dt, T_initial, tolerance_K))):
            raise ValueError("Positive finite integration parameters required")
        if preconditioner not in ("auto", "jacobi", "amg"):
            raise ValueError("preconditioner must be 'auto', 'jacobi', or 'amg'")
        use_amg = (preconditioner == "amg")
        if preconditioner == "amg" and find_spec("pyamg") is None:
            raise ImportError('Multigrid acceleration requires pyamg: pip install -e ".[accelerate]"')
        if use_amg:
            from pyamg import ruge_stuben_solver
        flux = q_perp if callable(q_perp) else lambda t:q_perp
        n = int(np.ceil(duration/dt)); time = np.linspace(0, duration, n+1); step = duration/n
        every = max(1, int(round(snapshot_interval/step))) if snapshot_interval else 1
        if not allow_above_melting and T_initial >= min(material.melting_point for material in self.materials):
            raise ValueError("The solid CAD backend does not model phase change")
        T = np.full(self.n_dofs, T_initial); T[self.fixed] = self.T_fixed
        mass = self._per_part(lambda material, t: material.rho(t), T)*self.entry_volume
        if np.any(~np.isfinite(mass)) or np.any(mass <= 0):
            raise ValueError("Density and nodal mass must be finite and positive")
        melting = np.array([material.melting_point for material in self.materials])[
            np.repeat(np.arange(len(self.materials)), np.diff(self._starts))]
        reference = T.copy()
        snapshots, snapshot_time = [T.copy()], [0.]
        surface = {name: [float(T[dofs].max())] for name, dofs in self.heated_dofs.items()}
        part_max = {name: [float(T[dofs].max())] for name, dofs in self.part_dofs.items()}
        incoming, radiated, removed, internal = [0.], [0.], [0.], [0.]
        iterations = 0; begun = perf_counter()
        amg_precond = None
        for count, t in enumerate(time[1:], start=1):
            if nodal_power is not None:
                load = np.asarray(nodal_power(t-step/2), dtype=float)
                if load.shape != (self.n_dofs,) or not np.all(np.isfinite(load)) or np.any(load < 0):
                    raise ValueError("nodal_power must return finite nonnegative power [W] per DOF")
            else:
                q = float(flux(t-step/2))
                if not np.isfinite(q) or q < 0:
                    raise ValueError("Perpendicular heat flux must be finite and nonnegative")
                load = np.bincount(self.entry_dof, self.heated_area*q, self.n_dofs)
            vessel = self.boundary.vessel_temperature(t)
            previous = T.copy()
            load_scale = max(float(np.max(np.abs(load))), 1.0)
            res_tol = max(1e-7, load_scale*1e-8)
            last_change = np.inf
            for iteration in range(100):
                k, g, g_jac, h, h_jac, q_conv, q_conv_jac = self._operator(T, vessel, t)
                storage = np.bincount(self.entry_dof, mass*self._enthalpy(T, previous), self.n_dofs)/step
                tet_data = np.bincount(self._tet_scatter, weights=(self.unit_stiffness*k[:, None, None]).ravel(),
                                       minlength=self._nnz)
                if len(g):
                    pair_data = np.bincount(self._pair_scatter, weights=np.concatenate((g, g, -g, -g)),
                                            minlength=self._nnz)
                    self._work_csr.data = tet_data + pair_data
                else:
                    self._work_csr.data = tet_data
                residual = storage + self._work_csr@T + h*(T-vessel) + q_conv - load
                res_free = float(np.max(np.abs(residual[~self.fixed]), initial=0.))
                if res_free < res_tol and (iteration == 0 or last_change < max(tolerance_K, 1e-4)):
                    break
                cp = self._per_part(lambda material, a: material.cp(a), T)
                capacity = np.bincount(self.entry_dof, mass*cp/step, self.n_dofs)
                if len(g_jac):
                    jac_data = tet_data + np.bincount(
                        self._pair_scatter, weights=np.concatenate((g_jac, g_jac, -g_jac, -g_jac)),
                        minlength=self._nnz)
                else:
                    jac_data = tet_data.copy()
                jac_data[self._diagonal] += capacity + h_jac + q_conv_jac
                self._work_csr.data = jac_data
                J = self._work_csr
                if use_amg and amg_precond is None:
                    J_amg = J.copy()
                    J_amg.data[self._fixed_entries] = 0.
                    J_amg.data[self._diagonal[self.fixed]] = 1.
                    amg_precond = ruge_stuben_solver(J_amg, max_coarse=50).aspreconditioner(cycle="V")
                # Inexact Newton: loose early solves, tightening automatically near convergence.
                lin_rtol = min(5e-2, max(1e-9, 0.1*np.sqrt(res_free/load_scale)))
                delta = self._linear_solve_delta(J, -residual, rtol=lin_rtol, preconditioner=amg_precond)
                damping = 1.0
                if np.any(T + delta <= 0):
                    neg = delta < 0
                    damping = min(1.0, 0.8*float(np.min(T[neg]/-delta[neg])))
                candidate = T + damping*delta
                if np.any(~np.isfinite(candidate)) or np.any(candidate <= 0):
                    raise RuntimeError("Invalid thermal iterate; reduce timestep")
                if not allow_above_melting and np.any(candidate[self.entry_dof] >= melting):
                    raise RuntimeError("CAD temperature reached a material phase-change threshold; this backend models solids only")
                last_change = float(np.max(np.abs(candidate-T)))
                T = candidate
                iterations += 1
            else:
                raise RuntimeError("Nonlinear thermal step did not converge")
            incoming.append(incoming[-1]+step*float(load.sum()))
            radiated.append(radiated[-1]+step*float(np.sum(h*(T-vessel))))
            # Heat removed by fixed-temperature faces and active convective cooling.
            removed.append(removed[-1]+step*float(np.sum(q_conv))-step*float(residual[self.fixed].sum()))
            internal.append(float(np.sum(mass*self._enthalpy(T, reference))))
            for name, dofs in self.heated_dofs.items():
                surface[name].append(float(T[dofs].max()))
            for name, dofs in self.part_dofs.items():
                part_max[name].append(float(T[dofs].max()))
            if count % every == 0 or count == n:
                snapshots.append(T.copy()); snapshot_time.append(float(t))
            if progress_callback is not None:
                keep_going = progress_callback(
                    count, n, float(t), {name: float(vals[-1]) for name, vals in part_max.items()}
                )
                if keep_going is False:
                    raise InterruptedError("Thermal solve cancelled by progress_callback")
        incoming, radiated, removed, internal = map(np.asarray, (incoming, radiated, removed, internal))
        return AssemblyResult(time, np.asarray(snapshot_time), np.asarray(snapshots),
            {k: np.asarray(v) for k, v in surface.items()}, {k: np.asarray(v) for k, v in part_max.items()},
            incoming, radiated, removed, internal, incoming-radiated-removed-internal,
            perf_counter()-begun, iterations)
