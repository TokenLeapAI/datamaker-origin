from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import yaml
@dataclass
class Config:
    project_root: Path; documents: Path; tasks: Path; output_dir: Path; run_log: Path
    model: str; temperature: float; max_tokens: int; reasoning: str
    keep_ratio: float; min_score: float; instructions_per_doc: int; dedup_threshold: float; run_dir: Path|None=None
def load_config(path: Path) -> Config:
    path=path.resolve(); raw=yaml.safe_load(path.read_text()); cfg_dir=path.parent
    def resolve(p):
        pp=Path(p); return pp if pp.is_absolute() else (cfg_dir/pp).resolve()
    return Config(project_root=cfg_dir.parent.parent, documents=resolve(raw['documents']), tasks=resolve(raw['tasks']),
        output_dir=resolve(raw['output_dir']), run_log=Path(raw.get('run_log','run.log')),
        model=raw.get('model','qwen/qwen3.5-flash-02-23'), temperature=float(raw.get('temperature',0.5)),
        max_tokens=int(raw.get('max_tokens',256)), reasoning=str(raw.get('reasoning','none')),
        keep_ratio=float(raw.get('keep_ratio',0.75)), min_score=float(raw.get('min_score',4)),
        instructions_per_doc=int(raw.get('instructions_per_doc',2)), dedup_threshold=float(raw.get('dedup_threshold',0.85)))
def bind_run_output_dir(c, run_dir):
    run_dir.mkdir(parents=True, exist_ok=True); c.run_dir=run_dir; c.run_log=run_dir/Path(c.run_log).name; return c
