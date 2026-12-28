from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    project_root: Path
    articles: Path
    xml_articles: Path | None
    output_dir: Path
    run_log: Path
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    min_tokens: int
    edu_threshold: float
    upsample: int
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
        articles=resolve(raw["articles"]),
        xml_articles=resolve(raw["xml_articles"]) if raw.get("xml_articles") else None,
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        model=str(raw.get("model", "qwen/qwen3.5-flash-02-23")),
        temperature=float(raw.get("temperature", 0.2)),
        max_tokens=int(raw.get("max_tokens", 512)),
        reasoning=str(raw.get("reasoning", "none")),
        min_tokens=int(raw.get("min_tokens", 64)),
        edu_threshold=float(raw.get("edu_threshold", 3)),
        upsample=int(raw.get("upsample", 2)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
