from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    project_root: Path
    seeds: Path
    fewshot: Path
    output_dir: Path
    run_log: Path
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    num_to_add: int
    n_candidates: int
    fewshot_k: int
    max_words: int
    quality_threshold: int
    local_k: int
    final_k: int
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
        seeds=resolve(raw["seeds"]),
        fewshot=resolve(raw["fewshot"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        model=str(raw.get("model", "qwen/qwen3.5-flash-02-23")),
        temperature=float(raw.get("temperature", 1.0)),
        max_tokens=int(raw.get("max_tokens", 512)),
        reasoning=str(raw.get("reasoning", "none")),
        num_to_add=int(raw.get("num_to_add", 1)),
        n_candidates=int(raw.get("n_candidates", 2)),
        fewshot_k=int(raw.get("fewshot_k", 2)),
        max_words=int(raw.get("max_words", 22)),
        quality_threshold=int(raw.get("quality_threshold", 4)),
        local_k=int(raw.get("local_k", 2)),
        final_k=int(raw.get("final_k", 4)),
        random_seed=int(raw.get("random_seed", 7)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
