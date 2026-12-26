from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    project_root: Path
    schemas: Path
    output_dir: Path
    run_log: Path
    model: str
    max_tokens: int
    score_max_tokens: int
    reasoning: str
    n_examples: int
    random_seed: int
    run_dir: Path | None = None


def load_config(path: Path) -> Config:
    path = path.resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    config_dir = path.parent

    def resolve(value: str) -> Path:
        item = Path(value)
        return item if item.is_absolute() else (config_dir / item).resolve()

    return Config(
        project_root=config_dir.parent.parent,
        schemas=resolve(raw["schemas"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        model=str(raw.get("model", "qwen/qwen3.5-flash-02-23")),
        max_tokens=int(raw.get("max_tokens", 2048)),
        score_max_tokens=int(raw.get("score_max_tokens", 512)),
        reasoning=str(raw.get("reasoning", "none")),
        n_examples=int(raw.get("n_examples", 3)),
        random_seed=int(raw.get("random_seed", 7)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
