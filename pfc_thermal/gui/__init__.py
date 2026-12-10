"""Interactive desktop GUI for pfc_thermal (PySide6 + PyVistaQt)."""
from .state import (
    CustomMaterialSpec,
    GeometryConfig,
    MeshConfig,
    PhysicsConfig,
    ProjectState,
    StudyConfig,
    StudyRecord,
    SurfaceInfo,
)


def launch_gui(project_path=None):
    """Launch the pfc_thermal desktop GUI."""
    from .app import main
    return main(project_path=project_path)


__all__ = [
    "CustomMaterialSpec",
    "GeometryConfig",
    "MeshConfig",
    "PhysicsConfig",
    "ProjectState",
    "StudyConfig",
    "StudyRecord",
    "SurfaceInfo",
    "launch_gui",
]
