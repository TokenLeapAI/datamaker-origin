from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    project_root: Path
    epcrs: Path
    output_dir: Path
    run_log: Path
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    max_iterations: int
    critic_passes: int
    min_turns: int
    max_turns: int
    concept_verifier_limit: int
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
        epcrs=resolve(raw["epcrs"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        model=str(raw.get("model", "qwen/qwen3.5-flash-02-23")),
        temperature=float(raw.get("temperature", 0.3)),
        max_tokens=int(raw.get("max_tokens", 2048)),
        reasoning=str(raw.get("reasoning", "none")),
        max_iterations=int(raw.get("max_iterations", 1)),
        critic_passes=int(raw.get("critic_passes", 1)),
        min_turns=int(raw.get("min_turns", 12)),
        max_turns=int(raw.get("max_turns", 24)),
        concept_verifier_limit=int(raw.get("concept_verifier_limit", 4)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
