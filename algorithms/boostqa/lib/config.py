from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    project_root: Path
    seeds: Path
    probe: Path
    benchmark: Path
    output_dir: Path
    run_log: Path
    model: str
    temperature: float
    refine_temperature: float
    max_tokens: int
    reasoning: str
    n_expand: int
    sim_threshold: float
    ngram: int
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
        probe=resolve(raw["probe"]),
        benchmark=resolve(raw["benchmark"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        model=str(raw.get("model", "qwen/qwen3.5-flash-02-23")),
        temperature=float(raw.get("temperature", 0.6)),
        refine_temperature=float(raw.get("refine_temperature", 0.1)),
        max_tokens=int(raw.get("max_tokens", 2048)),
        reasoning=str(raw.get("reasoning", "none")),
        n_expand=int(raw.get("n_expand", 1)),
        sim_threshold=float(raw.get("sim_threshold", 0.6)),
        ngram=int(raw.get("ngram", 10)),
        seed=int(raw.get("seed", 7)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
