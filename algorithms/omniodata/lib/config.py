from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    project_root: Path
    tables: Path
    output_dir: Path
    run_log: Path
    model: str
    temperature: float
    question_temperature: float
    max_tokens: int
    reasoning: str
    queries_per_service: int
    question_styles: int
    cot_samples: int
    align_retries: int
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
        tables=resolve(raw["tables"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        model=str(raw.get("model", "qwen/qwen3.5-flash-02-23")),
        temperature=float(raw.get("temperature", 0.0)),
        question_temperature=float(raw.get("question_temperature", 0.8)),
        max_tokens=int(raw.get("max_tokens", 2048)),
        reasoning=str(raw.get("reasoning", "none")),
        queries_per_service=int(raw.get("queries_per_service", 2)),
        question_styles=int(raw.get("question_styles", 3)),
        cot_samples=int(raw.get("cot_samples", 2)),
        align_retries=int(raw.get("align_retries", 2)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
