from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    project_root: Path
    documents: Path
    output_dir: Path
    run_log: Path
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    keywords_k: int
    clusters_r: int
    overlap_l: int
    retrieve_k: int
    synth_tokens: int
    tau: float
    clip_c: float
    sigma_h: float
    sigma_mu: float
    eps_theta: float
    task: str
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
        documents=resolve(raw["documents"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        model=str(raw.get("model", "qwen/qwen3.5-flash-02-23")),
        temperature=float(raw.get("temperature", 0.2)),
        max_tokens=int(raw.get("max_tokens", 512)),
        reasoning=str(raw.get("reasoning", "none")),
        keywords_k=int(raw.get("keywords_k", 4)),
        clusters_r=int(raw.get("clusters_r", 3)),
        overlap_l=int(raw.get("overlap_l", 2)),
        retrieve_k=int(raw.get("retrieve_k", 2)),
        synth_tokens=int(raw.get("synth_tokens", 40)),
        tau=float(raw.get("tau", 1.0)),
        clip_c=float(raw.get("clip_c", 2.0)),
        sigma_h=float(raw.get("sigma_h", 0.4)),
        sigma_mu=float(raw.get("sigma_mu", 0.2)),
        eps_theta=float(raw.get("eps_theta", 0.4)),
        task=str(raw.get("task", "Identify the fictitious disease name from the synthetic medical note.")),
        seed=int(raw.get("seed", 7)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
