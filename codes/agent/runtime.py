"""Load one split's organizer runtime per process, without opening app state."""
from __future__ import annotations

import importlib
from pathlib import Path
import re
import sys


def load_runtime(data_root: Path, split: str):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", split):
        raise ValueError("invalid split name")
    root = Path(data_root).resolve()
    package = (root / split / "zaic_tools").resolve()
    if not package.is_relative_to(root) or not (package / "__init__.py").is_file():
        raise FileNotFoundError(f"split tool package not found: {package}")
    if not (root / split / f"{split}_tools_catalog.json").is_file():
        raise FileNotFoundError(f"catalog missing for {split}")
    for name, module in list(sys.modules.items()):
        if name == "zaic_tools" or name.startswith("zaic_tools."):
            source = getattr(module, "__file__", None)
            if source is None or not Path(source).resolve().is_relative_to(package):
                raise RuntimeError("different zaic_tools already imported; use a fresh process")
    sys.path.insert(0, str(package.parent))
    runtime = importlib.import_module("zaic_tools")
    if not Path(runtime.__file__).resolve().is_relative_to(package):
        raise RuntimeError("imported tool package belongs to another split")
    return runtime
