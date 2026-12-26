from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    project_root: Path
    seeds: Path
    asdiv: Path
    targets: Path
    output_dir: Path
    run_log: Path
    model: str
    gen_temperature: float
    judge_temperature: float
    max_tokens: int
    reasoning: str
    fewshot_k: int
    max_gen_attempts: int
    interest: str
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
        asdiv=resolve(raw["asdiv"]),
        targets=resolve(raw["targets"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        model=str(raw.get("model", "qwen/qwen3.5-flash-02-23")),
        gen_temperature=float(raw.get("gen_temperature", 1.0)),
        judge_temperature=float(raw.get("judge_temperature", 0.0)),
        max_tokens=int(raw.get("max_tokens", 1024)),
        reasoning=str(raw.get("reasoning", "none")),
        fewshot_k=int(raw.get("fewshot_k", 2)),
        max_gen_attempts=int(raw.get("max_gen_attempts", 2)),
        interest=str(raw.get("interest", "")),
        random_seed=int(raw.get("random_seed", 7)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
