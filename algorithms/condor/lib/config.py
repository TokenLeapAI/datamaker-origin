from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    social_tags: Path
    output_dir: Path
    run_log: Path
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    n_roots: int
    max_depth: int
    n_leaves: int
    tasks: list[str]
    seed: int
    run_dir: Path | None = None


def load_config(path: Path) -> Config:
    path = path.resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    config_dir = path.parent

    def resolve(value: str) -> Path:
        item = Path(value)
        return item if item.is_absolute() else (config_dir / item).resolve()

    tasks = raw.get("tasks", ["Daily Chat", "Creation"])
    if isinstance(tasks, str):
        tasks = [part.strip() for part in tasks.split(",") if part.strip()]

    return Config(
        social_tags=resolve(raw["social_tags"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        model=str(raw.get("model", "qwen/qwen3.5-flash-02-23")),
        temperature=float(raw.get("temperature", 0.7)),
        max_tokens=int(raw.get("max_tokens", 2048)),
        reasoning=str(raw.get("reasoning", "none")),
        n_roots=int(raw.get("n_roots", 2)),
        max_depth=int(raw.get("max_depth", 2)),
        n_leaves=int(raw.get("n_leaves", 2)),
        tasks=list(tasks),
        seed=int(raw.get("seed", 42)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
