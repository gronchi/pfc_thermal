"""Local connection settings for DIII-D MDSplus access."""

from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import sys
from typing import Optional
import warnings

SETTINGS_PATH = Path(__file__).with_name("local_settings.py")
USER_SETTINGS_PATH = Path.home() / ".config" / "pfc_thermal" / "local_settings.py"
TEMPLATE_PATH = Path(__file__).with_name("local_settings.example.py")


@dataclass(frozen=True)
class MDSplusSettings:
    server: str
    efit_tree: str


def _warn_and_exit(message: str) -> None:
    warnings.warn(message, UserWarning, stacklevel=3)
    sys.exit(0)


def _find_settings_file() -> Optional[Path]:
    for candidate in (SETTINGS_PATH, USER_SETTINGS_PATH):
        if candidate.is_file():
            return candidate
    return None


def load_settings() -> MDSplusSettings:
    """Load DIII-D MDSplus settings from env vars, repo-local, or user-home config.

    Search order:
    1. ``MDS_SERVER`` (and optional ``EFIT_TREE``) environment variables.
    2. Repo-local git-ignored ``pfc_thermal/diiid/local_settings.py``.
    3. User-level ``~/.config/pfc_thermal/local_settings.py`` (outside git).

    Warns and exits cleanly if no configuration is found.
    """
    env_server = os.environ.get("MDS_SERVER", "").strip()
    env_tree = os.environ.get("EFIT_TREE", "").strip()
    if env_server:
        return MDSplusSettings(server=env_server, efit_tree=env_tree or "EFIT01")

    settings_file = _find_settings_file()
    if settings_file is None:
        _warn_and_exit(
            "DIII-D MDSplus settings are missing. Configure them in one of three ways:\n"
            "  1. Set the MDS_SERVER environment variable (and optionally EFIT_TREE).\n"
            f"  2. Create '{USER_SETTINGS_PATH}' (outside the git repository).\n"
            f"  3. Copy '{TEMPLATE_PATH}' to '{SETTINGS_PATH}' (git-ignored; "
            "do not edit local_settings.example.py directly)."
        )
    spec = importlib.util.spec_from_file_location("pfc_thermal.diiid.local_settings", settings_file)
    if spec is None or spec.loader is None:
        _warn_and_exit(f"Could not load DIII-D settings from '{settings_file}'")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    server = getattr(module, "MDS_SERVER", None)
    tree = env_tree or getattr(module, "EFIT_TREE", "EFIT01")
    if not isinstance(server, str) or not server.strip():
        _warn_and_exit(f"Set a non-empty MDS_SERVER in '{settings_file}'")
    if not isinstance(tree, str) or not tree.strip():
        _warn_and_exit(f"Set a non-empty EFIT_TREE in '{settings_file}'")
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
