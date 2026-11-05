"""Content fingerprint of an audio file (standard library only)."""
from __future__ import annotations

import hashlib
from pathlib import Path


def audio_fingerprint(path: str | Path) -> str:
    """sha256 hex digest of the file's bytes. The path, size and modification time play no part."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
