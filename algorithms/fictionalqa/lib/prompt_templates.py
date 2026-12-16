"""Load system/user prompt templates from markdown frontmatter."""

from __future__ import annotations

from pathlib import Path

import yaml


def load_chat_template(path: Path) -> tuple[str, str]:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---"):
        raise ValueError(f"Prompt file missing frontmatter: {path}")
    end = text.find("\n---", 3)
    if end == -1:
        raise ValueError(f"Prompt file missing closing frontmatter: {path}")
    meta = yaml.safe_load(text[3:end])
    if not isinstance(meta, dict):
        raise ValueError(f"Prompt frontmatter must be a mapping: {path}")
    system = meta.get("system")
    user = meta.get("user")
    if not isinstance(system, str) or not system.strip():
        raise ValueError(f"Prompt missing system text: {path}")
    if not isinstance(user, str) or not user.strip():
        raise ValueError(f"Prompt missing user text: {path}")
    return system.strip(), user.strip()


def load_style_descriptions(path: Path) -> dict[str, str]:
    styles: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" not in line or line.startswith("#"):
            continue
        name, desc = line.split(":", 1)
        name = name.strip()
        desc = desc.strip()
        if name and desc:
            styles[name] = desc
    required = ("news", "social", "encyclopedia", "corporate", "blog")
    missing = [name for name in required if name not in styles]
    if missing:
        raise ValueError(f"styles.md missing styles: {missing}")
    return styles
