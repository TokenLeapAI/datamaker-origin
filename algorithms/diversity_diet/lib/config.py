from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    project_root: Path
    sentences: Path
    output_dir: Path
    run_log: Path
    base_size: int
    max_size: int
    exhaustivities: list[int]
    lee_epsilon: float
    lee_traversals: int
    gd_steps: int
    gd_alpha: float
    gd_lr: float
    seed: int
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
        sentences=resolve(raw["sentences"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        base_size=int(raw.get("base_size", 4)),
        max_size=int(raw.get("max_size", 8)),
        exhaustivities=[int(x) for x in raw.get("exhaustivities", [3, 2, 1])],
        lee_epsilon=float(raw.get("lee_epsilon", 0.0)),
        lee_traversals=int(raw.get("lee_traversals", 3)),
        gd_steps=int(raw.get("gd_steps", 8)),
        gd_alpha=float(raw.get("gd_alpha", 1000)),
        gd_lr=float(raw.get("gd_lr", 0.2)),
        seed=int(raw.get("seed", 7)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
