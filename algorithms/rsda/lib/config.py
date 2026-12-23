from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    project_root: Path
    samples: Path
    output_dir: Path
    run_log: Path
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    alpha: float
    beta: float
    gamma_ins: float
    gamma_inp: float
    gamma_out: float
    tau_percentile: float
    tau1_percentile: float
    delta_ins: float
    delta_inp: float
    delta_out: float
    max_renovate: int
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
        samples=resolve(raw["samples"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log", "run.log")),
        model=raw.get("model", "qwen/qwen3.5-flash-02-23"),
        temperature=float(raw.get("temperature", 0.0)),
        max_tokens=int(raw.get("max_tokens", 1024)),
        reasoning=str(raw.get("reasoning", "none")),
        alpha=float(raw.get("alpha", 0.4)),
        beta=float(raw.get("beta", 0.6)),
        gamma_ins=float(raw.get("gamma_ins", 0.15)),
        gamma_inp=float(raw.get("gamma_inp", 0.35)),
        gamma_out=float(raw.get("gamma_out", 0.50)),
        tau_percentile=float(raw.get("tau_percentile", 90)),
        tau1_percentile=float(raw.get("tau1_percentile", 20)),
        delta_ins=float(raw.get("delta_ins", 0.10)),
        delta_inp=float(raw.get("delta_inp", 0.12)),
        delta_out=float(raw.get("delta_out", 0.10)),
        max_renovate=int(raw.get("max_renovate", 2)),
    )


def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir = run_dir
    config.run_log = run_dir / Path(config.run_log).name
    return config
