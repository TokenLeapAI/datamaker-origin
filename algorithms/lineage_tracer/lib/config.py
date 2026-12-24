from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    project_root: Path
    datasets: Path
    samples: Path
    output_dir: Path
    run_log: Path
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    min_year: int
    confidence_threshold: float
    min_chars: int
    max_chars: int
    ngram: int
    jaccard_threshold: float
    max_depth: int
    run_dir: Path | None = None


def load_config(path: Path) -> Config:
    path = path.resolve()
    raw = yaml.safe_load(path.read_text())
    cfg_dir = path.parent

    def resolve(p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else (cfg_dir / pp).resolve()

    return Config(
        project_root=cfg_dir.parent.parent,
        datasets=resolve(raw["datasets"]),
        samples=resolve(raw["samples"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        model=raw.get("model", "qwen/qwen3.5-flash-02-23"),
        temperature=float(raw.get("temperature", 0.0)),
        max_tokens=int(raw.get("max_tokens", 1024)),
        reasoning=str(raw.get("reasoning", "none")),
        min_year=int(raw.get("min_year", 2020)),
        confidence_threshold=float(raw.get("confidence_threshold", 0.6)),
        min_chars=int(raw.get("min_chars", 12)),
        max_chars=int(raw.get("max_chars", 800)),
        ngram=int(raw.get("ngram", 8)),
        jaccard_threshold=float(raw.get("jaccard_threshold", 0.7)),
        max_depth=int(raw.get("max_depth", 3)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
