from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    project_root: Path
    ugc: Path
    example: Path
    output_dir: Path
    run_log: Path
    model: str
    quality_temperature: float
    instruction_temperature: float
    policy_temperature: float
    reward_temperature: float
    max_tokens: int
    reasoning: str
    quality_keep_min: int
    n_responses: int
    n_reward: int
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
        ugc=resolve(raw["ugc"]),
        example=resolve(raw["example"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        model=str(raw.get("model", "qwen/qwen3.5-flash-02-23")),
        quality_temperature=float(raw.get("quality_temperature", 0.2)),
        instruction_temperature=float(raw.get("instruction_temperature", 0.7)),
        policy_temperature=float(raw.get("policy_temperature", 0.8)),
        reward_temperature=float(raw.get("reward_temperature", 1.0)),
        max_tokens=int(raw.get("max_tokens", 768)),
        reasoning=str(raw.get("reasoning", "none")),
        quality_keep_min=int(raw.get("quality_keep_min", 4)),
        n_responses=int(raw.get("n_responses", 2)),
        n_reward=int(raw.get("n_reward", 2)),
        seed=int(raw.get("seed", 42)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
