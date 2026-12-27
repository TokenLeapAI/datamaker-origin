from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    project_root: Path
    dialogues: Path
    output_dir: Path
    run_log: Path
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    n_clusters: int
    retain_ratio: float
    min_keep_per_cluster: int
    lambda_mmr: float
    tau_form: float
    budget: int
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
        dialogues=resolve(raw["dialogues"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        model=str(raw.get("model", "qwen/qwen3.5-flash-02-23")),
        temperature=float(raw.get("temperature", 0.0)),
        max_tokens=int(raw.get("max_tokens", 512)),
        reasoning=str(raw.get("reasoning", "none")),
        n_clusters=int(raw.get("n_clusters", 2)),
        retain_ratio=float(raw.get("retain_ratio", 0.5)),
        min_keep_per_cluster=int(raw.get("min_keep_per_cluster", 1)),
        lambda_mmr=float(raw.get("lambda_mmr", 0.5)),
        tau_form=float(raw.get("tau_form", 1.0)),
        budget=int(raw.get("budget", 4)),
        seed=int(raw.get("seed", 7)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
