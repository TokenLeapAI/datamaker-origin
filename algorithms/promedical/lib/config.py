from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    project_root: Path
    instructions: Path
    bench: Path
    output_dir: Path
    run_log: Path
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    retention: float
    sim_threshold: float
    min_difficulty: int
    max_difficulty: int
    n_responses: int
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
        instructions=resolve(raw["instructions"]),
        bench=resolve(raw["bench"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        model=str(raw.get("model", "qwen/qwen3.5-flash-02-23")),
        temperature=float(raw.get("temperature", 0.7)),
        max_tokens=int(raw.get("max_tokens", 1024)),
        reasoning=str(raw.get("reasoning", "none")),
        retention=float(raw.get("retention", 0.9)),
        sim_threshold=float(raw.get("sim_threshold", 0.85)),
        min_difficulty=int(raw.get("min_difficulty", 5)),
        max_difficulty=int(raw.get("max_difficulty", 9)),
        n_responses=int(raw.get("n_responses", 2)),
        random_seed=int(raw.get("random_seed", 7)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
