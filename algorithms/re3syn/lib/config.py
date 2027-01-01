from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    documents: Path
    output_dir: Path
    run_log: Path
    k: int
    batch_size: int
    n_chunks: int
    chunk_size: int
    context_tokens: int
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
        documents=resolve(raw["documents"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        k=int(raw.get("k", 3)),
        batch_size=int(raw.get("batch_size", 6)),
        n_chunks=int(raw.get("n_chunks", 2)),
        chunk_size=int(raw.get("chunk_size", 16)),
        context_tokens=int(raw.get("context_tokens", 80)),
        seed=int(raw.get("seed", 42)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
