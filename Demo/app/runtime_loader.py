"""Reload changed local demo modules so Streamlit cannot mix destination versions."""
import hashlib
import importlib
import importlib.util
from pathlib import Path
import sys

MODULES = (
    "road_neighborhood", "shared_destination",
    "road_presentation", "map_layout", "map_component", "map_actions", "live_backend",
)


def refresh_demo_modules(app_dir):
    """Return a source/profile revision; reload only changed local Python files."""
    app_dir = Path(app_dir).resolve()
    importlib.invalidate_caches()
    revision = hashlib.sha256()
    reload_dependents = False
    for name in MODULES:
        path = app_dir / f"{name}.py"
        source = path.read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        revision.update(name.encode())
        revision.update(source)
        previous = sys.modules.get(name)
        previous_file = getattr(previous, "__file__", None)
        same_file = previous_file is not None and Path(previous_file).resolve() == path
        if same_file and getattr(previous, "__demo_source_hash__", None) == digest and not reload_dependents:
            continue
        reload_dependents = True
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            # Execute the current file contents, bypassing stale bytecode caches.
            exec(compile(source,str(path),"exec"), module.__dict__)
        except Exception:
            if previous is None:
                sys.modules.pop(name,None)
            else:
                sys.modules[name] = previous
            raise
        module.__demo_source_hash__ = digest
    profile = app_dir.parent / "configs" / "road_neighborhood_15.json"
    revision.update(profile.read_bytes())
    return revision.hexdigest()

