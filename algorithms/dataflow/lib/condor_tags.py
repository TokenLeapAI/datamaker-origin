"""Load Condor topic tree + task types from input JSON."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CondorTagTree:
    tags: dict[str, dict[str, list[str]]]
    task_types: tuple[str, ...]


def load_condor_tags(path: Path) -> CondorTagTree:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Condor tags file must be a JSON object: {path}")
    tags_raw = raw.get("tags")
    tasks_raw = raw.get("task_types")
    if not isinstance(tags_raw, dict) or not tags_raw:
        raise ValueError(f"Condor tags file missing non-empty 'tags' object: {path}")
    if not isinstance(tasks_raw, list) or not tasks_raw:
        raise ValueError(f"Condor tags file missing non-empty 'task_types' list: {path}")

    tags: dict[str, dict[str, list[str]]] = {}
    for topic, domains in tags_raw.items():
        if not isinstance(topic, str) or not topic.strip():
            raise ValueError(f"Invalid topic key in {path}")
        if not isinstance(domains, dict) or not domains:
            raise ValueError(f"Topic '{topic}' must map to a non-empty domain object in {path}")
        topic_domains: dict[str, list[str]] = {}
        for domain, themes in domains.items():
            if not isinstance(domain, str) or not domain.strip():
                raise ValueError(f"Invalid domain under topic '{topic}' in {path}")
            if not isinstance(themes, list) or not themes:
                raise ValueError(
                    f"Domain '{domain}' under '{topic}' must be a non-empty theme list in {path}"
                )
            if not all(isinstance(t, str) and t.strip() for t in themes):
                raise ValueError(
                    f"Domain '{domain}' under '{topic}' has non-string themes in {path}"
                )
            topic_domains[domain] = [str(t).strip() for t in themes]
        tags[topic] = topic_domains

    task_types: list[str] = []
    for item in tasks_raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"task_types entries must be non-empty strings in {path}")
        task_types.append(item.strip())

    return CondorTagTree(tags=tags, task_types=tuple(task_types))
