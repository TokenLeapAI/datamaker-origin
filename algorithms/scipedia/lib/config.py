from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    project_root: Path
    documents: Path
    benchmarks: Path
    output_dir: Path
    run_log: Path
    model: str
    clean_temperature: float
    augment_temperature: float
    judge_temperature: float
    max_tokens: int
    reasoning: str
    min_bytes: int
    garbled_threshold: float
    minhash_bands: int
    minhash_rows: int
    clean_chunk_chars: int
    augment_chunk_chars: int
    decontam_ngram: int
    fidelity_threshold: float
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
        documents=resolve(raw["documents"]),
        benchmarks=resolve(raw["benchmarks"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        model=str(raw.get("model", "qwen/qwen3.5-flash-02-23")),
        clean_temperature=float(raw.get("clean_temperature", 0.0)),
        augment_temperature=float(raw.get("augment_temperature", 0.3)),
        judge_temperature=float(raw.get("judge_temperature", 0.0)),
        max_tokens=int(raw.get("max_tokens", 1536)),
        reasoning=str(raw.get("reasoning", "none")),
        min_bytes=int(raw.get("min_bytes", 400)),
        garbled_threshold=float(raw.get("garbled_threshold", 0.50)),
        minhash_bands=int(raw.get("minhash_bands", 14)),
        minhash_rows=int(raw.get("minhash_rows", 8)),
        clean_chunk_chars=int(raw.get("clean_chunk_chars", 1024)),
        augment_chunk_chars=int(raw.get("augment_chunk_chars", 800)),
        decontam_ngram=int(raw.get("decontam_ngram", 20)),
        fidelity_threshold=float(raw.get("fidelity_threshold", 7.0)),
        random_seed=int(raw.get("random_seed", 7)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
