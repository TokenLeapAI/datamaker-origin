from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    project_root: Path
    documents: Path
    output_dir: Path
    loaded_output: Path
    d_ref_output: Path
    scores_output: Path
    kept_output: Path
    filtered_output: Path
    run_log: Path
    prompt_teacher: str
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    sampling_ratio: float
    ref_fraction: float
    seed: int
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
        documents=resolve(raw["documents"]),
        output_dir=resolve(raw["output_dir"]),
        loaded_output=Path(raw.get("loaded_output", "loaded_docs.jsonl")),
        d_ref_output=Path(raw.get("d_ref_output", "d_ref.jsonl")),
        scores_output=Path(raw.get("scores_output", "scores.jsonl")),
        kept_output=Path(raw.get("kept_output", "kept.jsonl")),
        filtered_output=Path(raw.get("filtered_output", "filtered.jsonl")),
        run_log=Path(raw.get("run_log", "run.log")),
        prompt_teacher=raw.get("prompt_teacher", "teacher_score"),
        model=raw.get("model", "qwen/qwen3.5-flash-02-23"),
        temperature=float(raw.get("temperature", 0.0)),
        max_tokens=int(raw.get("max_tokens", 16)),
        reasoning=str(raw.get("reasoning", "none")),
        sampling_ratio=float(raw.get("sampling_ratio", 0.5)),
        ref_fraction=float(raw.get("ref_fraction", 0.25)),
        seed=int(raw.get("seed", 42)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    for attr in (
        "loaded_output",
        "d_ref_output",
        "scores_output",
        "kept_output",
        "filtered_output",
        "run_log",
    ):
        setattr(config, attr, run_dir / Path(getattr(config, attr)).name)
    return config
