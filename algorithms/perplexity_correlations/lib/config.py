from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import yaml
@dataclass
class Config:
    project_root: Path; documents: Path; model_matrix: Path; benchmarks: Path
    output_dir: Path; run_log: Path; token_budget: int; seed: int; run_dir: Path|None=None
def load_config(path: Path) -> Config:
    path=path.resolve(); raw=yaml.safe_load(path.read_text()); cfg_dir=path.parent
    def resolve(p):
        pp=Path(p); return pp if pp.is_absolute() else (cfg_dir/pp).resolve()
    return Config(project_root=cfg_dir.parent.parent, documents=resolve(raw['documents']),
        model_matrix=resolve(raw['model_matrix']), benchmarks=resolve(raw['benchmarks']),
        output_dir=resolve(raw['output_dir']), run_log=Path(raw.get('run_log','run.log')),
        token_budget=int(raw.get('token_budget',200)), seed=int(raw.get('seed',42)))
def bind_run_output_dir(c, run_dir):
    run_dir.mkdir(parents=True, exist_ok=True); c.run_dir=run_dir; c.run_log=run_dir/Path(c.run_log).name; return c
