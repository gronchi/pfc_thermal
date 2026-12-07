"""Local connection settings for DIII-D MDSplus access."""

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
from typing import Optional
import warnings

SETTINGS_PATH = Path(__file__).with_name("local_settings.py")
TEMPLATE_PATH = Path(__file__).with_name("local_settings.example.py")


@dataclass(frozen=True)
class MDSplusSettings:
    server: str
    efit_tree: str


def _warn_and_exit(message: str) -> None:
    warnings.warn(message, UserWarning, stacklevel=3)
    sys.exit(0)


def load_settings() -> MDSplusSettings:
    """Load ignored local settings, or warn and exit cleanly if missing."""
    if not SETTINGS_PATH.is_file():
        _warn_and_exit(
            "DIII-D MDSplus settings are missing. Create "
            f"'{SETTINGS_PATH}' by copying '{TEMPLATE_PATH}' and set MDS_SERVER "
            "to a host you can access (and EFIT_TREE if needed). "
            "The local settings file is git-ignored."
        )
    spec = importlib.util.spec_from_file_location("pfc_thermal.diiid.local_settings", SETTINGS_PATH)
    if spec is None or spec.loader is None:
        _warn_and_exit(f"Could not load DIII-D settings from '{SETTINGS_PATH}'")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    server = getattr(module, "MDS_SERVER", None)
    tree = getattr(module, "EFIT_TREE", "EFIT01")
    if not isinstance(server, str) or not server.strip():
        _warn_and_exit(f"Set a non-empty MDS_SERVER in '{SETTINGS_PATH}'")
    if not isinstance(tree, str) or not tree.strip():
        _warn_and_exit(f"Set a non-empty EFIT_TREE in '{SETTINGS_PATH}'")
    return MDSplusSettings(server=server.strip(), efit_tree=tree.strip())


def resolve_settings(server: Optional[str] = None, efit_tree: Optional[str] = None) -> MDSplusSettings:
    """Resolve explicit overrides against local settings and the generic tree default."""
    settings = load_settings() if server is None else None
    resolved_server = server if server is not None else settings.server
    resolved_tree = efit_tree or (settings.efit_tree if settings is not None else "EFIT01")
    if not isinstance(resolved_server, str) or not resolved_server.strip():
        raise RuntimeError("MDS_SERVER must be a non-empty host name")
    if not isinstance(resolved_tree, str) or not resolved_tree.strip():
        raise RuntimeError("EFIT_TREE must be a non-empty tree name")
    return MDSplusSettings(server=resolved_server.strip(), efit_tree=resolved_tree.strip())


def import_mdsplus():
    """Import ``MDSplus``, falling back to ``from mdsthin import MDSplus`` when absent."""
    try:
        import MDSplus
        return MDSplus
    except ImportError:
        try:
            from mdsthin import MDSplus
            return MDSplus
        except ImportError as exc:
            raise ImportError(
                "An MDSplus client is required to fetch DIII-D data. "
                "Install 'MDSplus' or the lightweight 'mdsthin' package."
            ) from exc
