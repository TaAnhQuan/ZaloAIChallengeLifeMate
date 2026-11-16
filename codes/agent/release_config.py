"""The agent settings a release runs with, from one JSON file (``configs/release_agent_v1.json``).

Every entry point that produces a submission reads this file, so the image runs exactly the configuration that was
measured on validation. Paths in the file are relative to the repository (or ``/code`` in the image).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from .argument_policy import ArgumentPolicy
from .clarification_policy import ClarificationPolicy
from .exclusion_check import MODES as EXCLUSION_MODES
from .guards import GUARD_MODES

SCHEMA = "lifemate-agent-release-v1"
FLAGS = ("number_hints", "date_hints", "contact_canonical", "contact_recovery", "ask_when_ambiguous")
KEYS = {"schema", "note", "guard_mode", "demonstrations", "argument_policy", "clarification_policy", "exclusion_check",
        *FLAGS}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class AgentSettings:
    guard_mode: str = "enforce"
    demonstrations: Path | None = None
    argument_policy: ArgumentPolicy | None = None
    clarification_policy: ClarificationPolicy | None = None
    number_hints: bool = False
    date_hints: bool = False
    contact_canonical: bool = False
    contact_recovery: bool = False
    ask_when_ambiguous: bool = False
    exclusion_check: str = "off"        # off | audit | block (plans/agent/Q6_EXCLUSION_CHECK.md)
    provenance: dict = field(default_factory=dict)

    def run_options(self) -> dict:
        """Keyword arguments for ``run_sample`` (demonstrations are loaded by the caller)."""
        options = {"argument_policy": self.argument_policy, "clarification_policy": self.clarification_policy,
                   **{name: getattr(self, name) for name in FLAGS}}
        if self.exclusion_check != "off":                # absent when off: the measured release passes exactly its old options
            options["exclusion_check"] = self.exclusion_check
        return options


def load_agent_settings(path, root) -> AgentSettings:
    path, root = Path(path), Path(root)
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema must be {SCHEMA}")
    unknown = set(document) - KEYS
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    guard_mode = document.get("guard_mode", "enforce")
    if guard_mode not in GUARD_MODES:
        raise ValueError(f"{path}: unknown guard mode {guard_mode!r}")
    for name in FLAGS:
        if not isinstance(document.get(name, False), bool):
            raise ValueError(f"{path}: {name} must be true or false")
    exclusion_check = document.get("exclusion_check", "off")
    if exclusion_check not in EXCLUSION_MODES:
        raise ValueError(f"{path}: exclusion_check must be one of {EXCLUSION_MODES}")
    files = {key: root / document[key] for key in ("demonstrations", "argument_policy", "clarification_policy")
             if document.get(key)}
    for key, file in files.items():
        if not file.is_file():
            raise FileNotFoundError(f"{path}: {key} file {file} is missing")
    provenance = {"config": str(path), "config_sha256": _sha(path),
                  **{f"{key}_sha256": _sha(file) for key, file in files.items()}}
    return AgentSettings(
        guard_mode=guard_mode,
        demonstrations=files.get("demonstrations"),
        argument_policy=ArgumentPolicy.load(files["argument_policy"]) if "argument_policy" in files else None,
        clarification_policy=(ClarificationPolicy.load(files["clarification_policy"])
                              if "clarification_policy" in files else None),
        exclusion_check=exclusion_check,
        provenance=provenance,
        **{name: document.get(name, False) for name in FLAGS})
