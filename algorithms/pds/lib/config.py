from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import yaml

@dataclass
class Config:
    project_root: Path
    documents: Path
    downstream: Path
    output_dir: Path
    run_log: Path
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    proxy_fraction: float
    selection_ratio: float
    gumbel_tau: float
    seed: int
    run_dir: Path | None = None

def load_config(path: Path) -> Config:
    path=path.resolve(); raw=yaml.safe_load(path.read_text()); cfg_dir=path.parent
    def resolve(p):
        pp=Path(p); return pp if pp.is_absolute() else (cfg_dir/pp).resolve()
    return Config(
        project_root=cfg_dir.parent.parent,
        documents=resolve(raw["documents"]),
        downstream=resolve(raw["downstream"]),
        output_dir=resolve(raw["output_dir"]),
        run_log=Path(raw.get("run_log","run.log")),
        model=raw.get("model","qwen/qwen3.5-flash-02-23"),
        temperature=float(raw.get("temperature",0.0)),
        max_tokens=int(raw.get("max_tokens",16)),
        reasoning=str(raw.get("reasoning","none")),
        proxy_fraction=float(raw.get("proxy_fraction",0.5)),
        selection_ratio=float(raw.get("selection_ratio",0.5)),
        gumbel_tau=float(raw.get("gumbel_tau",0.1)),
        seed=int(raw.get("seed",42)),
    )

def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir=run_dir
    config.run_log=run_dir/Path(config.run_log).name
    return config
