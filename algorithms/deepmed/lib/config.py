from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    project_root: Path
    seeds: Path
    pages: Path
    existing_qa: Path
    output_dir: Path
    run_log: Path
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    n_chains: int
    hop_length: int
    n_trials: int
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
        seeds=resolve(raw["seeds"]),
        pages=resolve(raw["pages"]),
        existing_qa=resolve(raw["existing_qa"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        model=str(raw.get("model", "qwen/qwen3.5-flash-02-23")),
        temperature=float(raw.get("temperature", 0.4)),
        max_tokens=int(raw.get("max_tokens", 1024)),
        reasoning=str(raw.get("reasoning", "none")),
        n_chains=int(raw.get("n_chains", 2)),
        hop_length=int(raw.get("hop_length", 3)),
        n_trials=int(raw.get("n_trials", 2)),
        seed=int(raw.get("seed", 7)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
