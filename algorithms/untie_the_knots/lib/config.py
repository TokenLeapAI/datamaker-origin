from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    project_root: Path
    docs: Path
    output_dir: Path
    run_log: Path
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    seq_len: int
    num_sequences: int
    utk_prob: float
    max_hops: int
    min_split_len: int
    min_quality: int
    preserve_order: bool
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
        docs=resolve(raw["docs"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        model=str(raw.get("model", "qwen/qwen3.5-flash-02-23")),
        temperature=float(raw.get("temperature", 0.0)),
        max_tokens=int(raw.get("max_tokens", 256)),
        reasoning=str(raw.get("reasoning", "none")),
        seq_len=int(raw.get("seq_len", 80)),
        num_sequences=int(raw.get("num_sequences", 2)),
        utk_prob=float(raw.get("utk_prob", 1.0)),
        max_hops=int(raw.get("max_hops", 3)),
        min_split_len=int(raw.get("min_split_len", 8)),
        min_quality=int(raw.get("min_quality", 3)),
        preserve_order=bool(raw.get("preserve_order", False)),
        seed=int(raw.get("seed", 42)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
