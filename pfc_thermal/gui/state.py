"""Serializable project state for the pfc_thermal GUI (Tier 1 & Tier 2)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from ..materials import MATERIAL_REGISTRY, Material, get_material

PROJECT_SCHEMA_VERSION = 1

PRESET_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "single_button": {
        "tilt_deg": 15.0,
        "protrusion_mm": 1.19,
        "sample_diameter_mm": 6.0,
        "head_diameter_mm": 50.0,
        "head_depth_mm": 10.0,
        "flow_sign": -1,
        "contact_mode": "lip",
    },
    "dimes_7_buttons": {
        "pitch_mm": 10.92,
        "tilt_deg": 15.0,
        "flow_sign": -1,
        "tilted_indices": [1, 2, 3, 4],
        "contact_mode": "lip",
    },
    "tilted_head": {
        "head_tilt_deg": -5.0,
        "outer_diameter_mm": 47.75,
        "holder_depth_mm": 8.0,
    },
}


def _table_interp(table: List[List[float]]):
    arr = np.asarray(table, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) == 0:
        raise ValueError("Property table must be a non-empty list of [T_K, value] pairs")
    order = np.argsort(arr[:, 0])
    temps = arr[order, 0]
    vals = arr[order, 1]
    if len(temps) == 1:
        val = float(vals[0])
        return lambda T: np.full_like(np.asarray(T, dtype=float), val, dtype=float)
    return lambda T: np.interp(np.asarray(T, dtype=float), temps, vals)


@dataclass
class CustomMaterialSpec:
    """User-defined material with constant or tabulated T-dependent properties."""

    name: str
    melting_point_K: float = 3695.0
    k_table: List[List[float]] = field(default_factory=lambda: [[300.0, 173.0], [1000.0, 118.0], [2000.0, 100.0]])
    cp_table: List[List[float]] = field(default_factory=lambda: [[300.0, 132.0], [1000.0, 148.0], [2000.0, 178.0]])
    rho_table: List[List[float]] = field(default_factory=lambda: [[300.0, 19300.0]])
    eps_table: List[List[float]] = field(default_factory=lambda: [[300.0, 0.25], [2000.0, 0.35]])

    def to_material(self) -> Material:
        return Material(
            name=self.name,
            density=_table_interp(self.rho_table),
            thermal_conductivity=_table_interp(self.k_table),
            specific_heat=_table_interp(self.cp_table),
            emissivity=_table_interp(self.eps_table),
            melting_point=float(self.melting_point_K),
        )

    @classmethod
    def from_material(cls, mat: Material, name: Optional[str] = None) -> "CustomMaterialSpec":
        temps = np.array([300.0, 600.0, 1000.0, 1500.0, 2000.0, 2500.0])
        temps = temps[temps < mat.melting_point]
        if len(temps) < 2:
            temps = np.array([300.0, max(350.0, mat.melting_point * 0.9)])
        return cls(
            name=name or f"{mat.name}_custom",
            melting_point_K=float(mat.melting_point),
            k_table=[[float(t), float(v)] for t, v in zip(temps, mat.k(temps))],
            cp_table=[[float(t), float(v)] for t, v in zip(temps, mat.cp(temps))],
            rho_table=[[float(t), float(v)] for t, v in zip(temps, mat.rho(temps))],
            eps_table=[[float(t), float(v)] for t, v in zip(temps, mat.eps(temps))],
        )


@dataclass
class GeometryConfig:
    source: str = "preset"  # "preset" or "step"
    preset_name: str = "single_button"
    step_path: str = ""
    params: Dict[str, Any] = field(default_factory=lambda: dict(PRESET_DEFAULTS["single_button"]))


@dataclass
class SurfaceInfo:
    part_name: str
    surface_id: int
    name: str
    kind: str
    area_mm2: float
    geometry_type: str = ""
    neighbors: List[str] = field(default_factory=list)
    center_mm: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])


@dataclass
class PhysicsConfig:
    h_contact: float = 750.0
    T_vessel: float = 300.0
    T_fixed: float = 300.0
    use_convective: bool = False
    h_coolant: float = 5000.0
    T_coolant: float = 300.0
    load_mode: str = "directional"  # "directional", "uniform", "csv", "diiid_shot"
    q_perp_MW_m2: float = 5.0
    q_parallel_MW_m2: float = 20.0
    alpha_B_deg: float = 2.0
    azimuth_deg: float = -90.0  # -90 deg = -y, +90 deg = +y, 0 deg = +x
    csv_path: str = ""
    shot: int = 187181
    snapshot_time_ms: float = 3400.0
    probes: List[str] = field(default_factory=lambda: ["S-1"])
    profile_mode: str = "eich"
    spreading_mm: float = 3.0
    shot_snapshot_path: str = ""
    shot_history_path: str = ""

    def incoming_unit_vector(self) -> np.ndarray:
        """Downward unit power-travel vector from (alpha_B_deg, azimuth_deg)."""
        a = np.radians(float(self.alpha_B_deg))
        phi = np.radians(float(self.azimuth_deg))
        return np.array([np.cos(a) * np.cos(phi), np.cos(a) * np.sin(phi), -np.sin(a)], dtype=float)


@dataclass
class MeshConfig:
    sample_size_mm: float = 0.8
    head_size_mm: float = 3.0
    threads: int = 4


@dataclass
class StudyConfig:
    name: str = "Study 1"
    duration_s: float = 0.5
    dt_s: float = 0.02
    T_initial_K: float = 300.0
    snapshot_interval_s: float = 0.05
    preconditioner: str = "auto"
    allow_above_melting: bool = False


@dataclass
class StudyRecord:
    name: str
    config: Dict[str, Any]
    result_npz: str
    summary: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProjectState:
    name: str = "Untitled PFC Project"
    work_dir: str = ""
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    part_names: List[str] = field(default_factory=list)
    part_materials: Dict[str, str] = field(default_factory=dict)
    custom_materials: Dict[str, CustomMaterialSpec] = field(default_factory=dict)
    surfaces: List[SurfaceInfo] = field(default_factory=list)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    mesh: MeshConfig = field(default_factory=MeshConfig)
    study: StudyConfig = field(default_factory=StudyConfig)
    studies: List[StudyRecord] = field(default_factory=list)
    step_path: str = ""
    pick_mesh_path: str = ""
    mesh_vtu_path: str = ""
    mesh_stats: Dict[str, Any] = field(default_factory=dict)
    schema_version: int = PROJECT_SCHEMA_VERSION

    def available_material_names(self) -> List[str]:
        return sorted(set(MATERIAL_REGISTRY.keys()) | set(self.custom_materials.keys()))

    def resolve_material(self, name: str) -> Material:
        if name in self.custom_materials:
            return self.custom_materials[name].to_material()
        return get_material(name)

    def get_surface(self, part_name: str, surface_id: int) -> Optional[SurfaceInfo]:
        for s in self.surfaces:
            if s.part_name == part_name and s.surface_id == surface_id:
                return s
        return None

    def set_surface_kind(self, part_name: str, surface_id: int, kind: str, mirror: bool = True) -> List[tuple]:
        """Set a surface's BC kind; optionally mirror shared interface laws onto partner parts."""
        changed = []
        target = self.get_surface(part_name, surface_id)
        if target is None:
            return changed
        target.kind = kind
        changed.append((part_name, surface_id))
        if mirror and target.neighbors and kind in ("bonded", "side_contact", "vacuum"):
            for s in self.surfaces:
                if s.part_name in target.neighbors and part_name in s.neighbors:
                    if np.isclose(s.area_mm2, target.area_mm2, rtol=1e-4, atol=1e-5) and np.allclose(
                        s.center_mm, target.center_mm, rtol=0.0, atol=1e-3
                    ):
                        s.kind = kind
                        changed.append((s.part_name, s.surface_id))
        return changed

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProjectState":
        custom = {
            k: CustomMaterialSpec(**v) for k, v in data.get("custom_materials", {}).items()
        }
        return cls(
            name=data.get("name", "Untitled PFC Project"),
            work_dir=data.get("work_dir", ""),
            geometry=GeometryConfig(**data.get("geometry", {})),
            part_names=list(data.get("part_names", [])),
            part_materials=dict(data.get("part_materials", {})),
            custom_materials=custom,
            surfaces=[SurfaceInfo(**s) for s in data.get("surfaces", [])],
            physics=PhysicsConfig(**data.get("physics", {})),
            mesh=MeshConfig(**data.get("mesh", {})),
            study=StudyConfig(**data.get("study", {})),
            studies=[StudyRecord(**r) for r in data.get("studies", [])],
            step_path=data.get("step_path", ""),
            pick_mesh_path=data.get("pick_mesh_path", ""),
            mesh_vtu_path=data.get("mesh_vtu_path", ""),
            mesh_stats=dict(data.get("mesh_stats", {})),
            schema_version=int(data.get("schema_version", PROJECT_SCHEMA_VERSION)),
        )

    def save(self, path: Union[str, Path]) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return dest

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ProjectState":
        src = Path(path)
        return cls.from_dict(json.loads(src.read_text(encoding="utf-8")))
