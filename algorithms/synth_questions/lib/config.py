from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    seeds: Path
    docs: Path
    output_dir: Path
    run_log: Path
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    seed_keep_min: int
    synth_keep_min: int
    dedup_jaccard: float
    n_demos: int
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
        seeds=resolve(raw["seeds"]),
        docs=resolve(raw["docs"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        model=str(raw.get("model", "qwen/qwen3.5-flash-02-23")),
        temperature=float(raw.get("temperature", 0.4)),
        max_tokens=int(raw.get("max_tokens", 1024)),
        reasoning=str(raw.get("reasoning", "none")),
        seed_keep_min=int(raw.get("seed_keep_min", 3)),
        synth_keep_min=int(raw.get("synth_keep_min", 3)),
        dedup_jaccard=float(raw.get("dedup_jaccard", 0.85)),
        n_demos=int(raw.get("n_demos", 2)),
        seed=int(raw.get("seed", 42)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
