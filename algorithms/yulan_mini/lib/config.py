from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    project_root: Path
    docs: Path
    eval_docs: Path
    output_dir: Path
    run_log: Path
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    min_tokens: int
    near_dup_threshold: float
    decontam_ngram: int
    decontam_overlap: float
    ngram_max_count: int
    quality_keep_min: int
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
        docs=resolve(raw["docs"]),
        eval_docs=resolve(raw["eval_docs"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        model=str(raw.get("model", "qwen/qwen3.5-flash-02-23")),
        temperature=float(raw.get("temperature", 0.4)),
        max_tokens=int(raw.get("max_tokens", 768)),
        reasoning=str(raw.get("reasoning", "none")),
        min_tokens=int(raw.get("min_tokens", 8)),
        near_dup_threshold=float(raw.get("near_dup_threshold", 0.8)),
        decontam_ngram=int(raw.get("decontam_ngram", 5)),
        decontam_overlap=float(raw.get("decontam_overlap", 0.1)),
        ngram_max_count=int(raw.get("ngram_max_count", 4)),
        quality_keep_min=int(raw.get("quality_keep_min", 3)),
        seed=int(raw.get("seed", 42)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
