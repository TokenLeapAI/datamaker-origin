from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import yaml
@dataclass
class Config:
    project_root: Path; seeds: Path; test_bank: Path; output_dir: Path; run_log: Path
    model: str; temperature: float; max_tokens: int; reasoning: str; n_solutions: int; run_dir: Path|None=None
def load_config(path: Path) -> Config:
    path=path.resolve(); raw=yaml.safe_load(path.read_text()); cfg_dir=path.parent
    def resolve(p):
        pp=Path(p); return pp if pp.is_absolute() else (cfg_dir/pp).resolve()
    return Config(project_root=cfg_dir.parent.parent, seeds=resolve(raw['seeds']), test_bank=resolve(raw['test_bank']),
        output_dir=resolve(raw['output_dir']), run_log=Path(raw.get('run_log','run.log')),
        model=raw.get('model','qwen/qwen3.5-flash-02-23'), temperature=float(raw.get('temperature',0.7)),
        max_tokens=int(raw.get('max_tokens',400)), reasoning=str(raw.get('reasoning','none')),
        n_solutions=int(raw.get('n_solutions',3)))
def bind_run_output_dir(c, run_dir):
    run_dir.mkdir(parents=True, exist_ok=True); c.run_dir=run_dir; c.run_log=run_dir/Path(c.run_log).name; return c
