from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    questions: Path
    respondents: Path
    output_dir: Path
    run_log: Path
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    max_options: int
    dedup_threshold: float
    embed_model: str
    attributes: list[str]
    seed: int
    run_dir: Path | None = None


def load_config(path: Path) -> Config:
    path = path.resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    config_dir = path.parent

    def resolve(value: str) -> Path:
        item = Path(value)
        return item if item.is_absolute() else (config_dir / item).resolve()

    attributes = raw.get("attributes", ["SEX", "AGE", "POLPARTY"])
    if isinstance(attributes, str):
        attributes = [part.strip() for part in attributes.split(",") if part.strip()]

    return Config(
        questions=resolve(raw["questions"]),
        respondents=resolve(raw["respondents"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        model=str(raw.get("model", "qwen/qwen3.5-flash-02-23")),
        temperature=float(raw.get("temperature", 0.0)),
        max_tokens=int(raw.get("max_tokens", 256)),
        reasoning=str(raw.get("reasoning", "none")),
        max_options=int(raw.get("max_options", 10)),
        dedup_threshold=float(raw.get("dedup_threshold", 0.87)),
        embed_model=str(raw.get("embed_model", "openai/text-embedding-3-small")),
        attributes=list(attributes),
        seed=int(raw.get("seed", 42)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
