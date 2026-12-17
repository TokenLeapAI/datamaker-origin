from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import yaml

@dataclass
class CareConfig:
    project_root: Path
    conditions: Path
    ref_targets: Path
    criteria: Path
    output_dir: Path
    drafts_output: Path
    critiques_output: Path
    kept_output: Path
    run_log: Path
    prompt_generator: str
    prompt_critic: str
    prompt_adviser: str
    prompt_reviser: str
    prompt_corpus_reviser: str
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    condition_id: str
    n_drafts: int
    max_refine_rounds: int
    max_criteria: int
    run_dir: Path | None = None

def load_config(path: Path) -> CareConfig:
    path=path.resolve(); raw=yaml.safe_load(path.read_text()); cfg_dir=path.parent
    def resolve(p):
        pp=Path(p); return pp if pp.is_absolute() else (cfg_dir/pp).resolve()
    return CareConfig(
        project_root=cfg_dir.parent.parent,
        conditions=resolve(raw['conditions']),
        ref_targets=resolve(raw['ref_targets']),
        criteria=resolve(raw['criteria']),
        output_dir=resolve(raw['output_dir']),
        drafts_output=Path(raw['drafts_output']),
        critiques_output=Path(raw['critiques_output']),
        kept_output=Path(raw['kept_output']),
        run_log=Path(raw['run_log']),
        prompt_generator=raw['prompt_generator'],
        prompt_critic=raw['prompt_critic'],
        prompt_adviser=raw['prompt_adviser'],
        prompt_reviser=raw['prompt_reviser'],
        prompt_corpus_reviser=raw['prompt_corpus_reviser'],
        model=raw.get('model','qwen/qwen3.5-flash-02-23'),
        temperature=float(raw.get('temperature',0.4)),
        max_tokens=int(raw.get('max_tokens',1200)),
        reasoning=str(raw.get('reasoning','none')),
        condition_id=str(raw['condition_id']),
        n_drafts=int(raw.get('n_drafts',2)),
        max_refine_rounds=int(raw.get('max_refine_rounds',1)),
        max_criteria=int(raw.get('max_criteria',3)),
    )

def bind_run_output_dir(config: CareConfig, run_dir: Path) -> CareConfig:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir=run_dir
    for a in ('drafts_output','critiques_output','kept_output','run_log'):
        setattr(config, a, run_dir / Path(getattr(config,a)).name)
    return config
