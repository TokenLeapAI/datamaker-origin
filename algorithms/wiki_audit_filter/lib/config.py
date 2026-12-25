from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    project_root: Path
    articles: Path
    wiki_mappings: Path
    output_dir: Path
    run_log: Path
    jaccard_threshold: float
    minhash_perms: int
    n_shingles: int
    kmeans_k: int
    kmeans_iters: int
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
        articles=resolve(raw["articles"]),
        wiki_mappings=resolve(raw["wiki_mappings"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        jaccard_threshold=float(raw.get("jaccard_threshold", 0.85)),
        minhash_perms=int(raw.get("minhash_perms", 64)),
        n_shingles=int(raw.get("n_shingles", 1)),
        kmeans_k=int(raw.get("kmeans_k", 4)),
        kmeans_iters=int(raw.get("kmeans_iters", 12)),
        seed=int(raw.get("seed", 0)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
