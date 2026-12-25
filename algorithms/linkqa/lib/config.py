from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Config:
    project_root: Path
    seeds: Path
    eval_bench: Path
    output_dir: Path
    run_log: Path
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    walk_length: int
    num_paths: int
    mix_lambda: float
    gen_num: int
    question_format: str
    education_level: str
    kp_cosine: float
    decontam_cosine: float
    random_seed: int
    difficulty_dist: dict = field(default_factory=dict)
    discipline_dist: dict = field(default_factory=dict)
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
        eval_bench=resolve(raw["eval_bench"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        model=str(raw.get("model", "qwen/qwen3.5-flash-02-23")),
        temperature=float(raw.get("temperature", 0.2)),
        max_tokens=int(raw.get("max_tokens", 2048)),
        reasoning=str(raw.get("reasoning", "none")),
        walk_length=int(raw.get("walk_length", 2)),
        num_paths=int(raw.get("num_paths", 2)),
        mix_lambda=float(raw.get("mix_lambda", 0.5)),
        gen_num=int(raw.get("gen_num", 2)),
        question_format=str(raw.get("question_format", "essay_question")),
        education_level=str(raw.get("education_level", "college")),
        kp_cosine=float(raw.get("kp_cosine", 0.9)),
        decontam_cosine=float(raw.get("decontam_cosine", 0.9)),
        random_seed=int(raw.get("random_seed", 7)),
        difficulty_dist=dict(raw.get("difficulty_dist") or {"H1": 0.10, "H2": 0.15, "H3": 0.25, "H4": 0.25, "H5": 0.25}),
        discipline_dist=dict(raw.get("discipline_dist") or {"Mathematics": 1.0}),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
