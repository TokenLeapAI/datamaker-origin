from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import List
import yaml

@dataclass
class GneissConfig:
    project_root: Path
    documents: Path
    output_dir: Path
    annotations_output: Path
    kept_output: Path
    filtered_output: Path
    run_log: Path
    dedup_min_tokens: int
    tau_dclm: float
    tau_cosmo: float
    readability_key_categories: float
    readability_other: float
    tpc_key_low: float
    tpc_key_high: float
    tpc_other_low: float
    tpc_other_high: float
    key_categories: List[str]
    use_llm_quality: bool
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    run_dir: Path | None = None

def load_config(path: Path) -> GneissConfig:
    path=path.resolve(); raw=yaml.safe_load(path.read_text()); cfg_dir=path.parent
    def resolve(p):
        pp=Path(p); return pp if pp.is_absolute() else (cfg_dir/pp).resolve()
    return GneissConfig(
        project_root=cfg_dir.parent.parent,
        documents=resolve(raw['documents']),
        output_dir=resolve(raw['output_dir']),
        annotations_output=Path(raw['annotations_output']),
        kept_output=Path(raw['kept_output']),
        filtered_output=Path(raw['filtered_output']),
        run_log=Path(raw['run_log']),
        dedup_min_tokens=int(raw.get('dedup_min_tokens',50)),
        tau_dclm=float(raw['tau_dclm']),
        tau_cosmo=float(raw['tau_cosmo']),
        readability_key_categories=float(raw['readability_key_categories']),
        readability_other=float(raw['readability_other']),
        tpc_key_low=float(raw['tpc_key_low']),
        tpc_key_high=float(raw['tpc_key_high']),
        tpc_other_low=float(raw['tpc_other_low']),
        tpc_other_high=float(raw['tpc_other_high']),
        key_categories=[str(x) for x in raw.get('key_categories',[])],
        use_llm_quality=bool(raw.get('use_llm_quality', False)),
        model=str(raw.get('model','qwen/qwen3.5-flash-02-23')),
        temperature=float(raw.get('temperature',0.0)),
        max_tokens=int(raw.get('max_tokens',256)),
        reasoning=str(raw.get('reasoning','none')),
    )

def bind_run_output_dir(config: GneissConfig, run_dir: Path) -> GneissConfig:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir=run_dir
    for a in ('annotations_output','kept_output','filtered_output','run_log'):
        setattr(config,a, run_dir / Path(getattr(config,a)).name)
    return config
