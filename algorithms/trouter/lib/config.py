from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    project_root: Path
    domains: Path
    output_dir: Path
    run_log: Path
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    max_domains: int
    max_subcategories: int
    max_difficulty: int
    qa_per_profile: int
    sim_threshold: float
    revise_rounds: int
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
        domains=resolve(raw["domains"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        model=str(raw.get("model", "qwen/qwen3.5-flash-02-23")),
        temperature=float(raw.get("temperature", 0.2)),
        max_tokens=int(raw.get("max_tokens", 2048)),
        reasoning=str(raw.get("reasoning", "none")),
        max_domains=int(raw.get("max_domains", 2)),
        max_subcategories=int(raw.get("max_subcategories", 2)),
        max_difficulty=int(raw.get("max_difficulty", 2)),
        qa_per_profile=int(raw.get("qa_per_profile", 2)),
        sim_threshold=float(raw.get("sim_threshold", raw.get("jaccard_threshold", 0.9))),
        revise_rounds=int(raw.get("revise_rounds", 2)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
