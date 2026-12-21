from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import yaml
@dataclass
class Config:
    project_root: Path; documents: Path; reference: Path; output_dir: Path; run_log: Path
    n_clusters: int; iterations: int; top_clusters: int; tau: float; seed: int; run_dir: Path|None=None
def load_config(path: Path) -> Config:
    path=path.resolve(); raw=yaml.safe_load(path.read_text()); cfg_dir=path.parent
    def resolve(p):
        pp=Path(p); return pp if pp.is_absolute() else (cfg_dir/pp).resolve()
    return Config(project_root=cfg_dir.parent.parent, documents=resolve(raw['documents']), reference=resolve(raw['reference']),
        output_dir=resolve(raw['output_dir']), run_log=Path(raw.get('run_log','run.log')),
        n_clusters=int(raw.get('n_clusters',3)), iterations=int(raw.get('iterations',2)),
        top_clusters=int(raw.get('top_clusters',2)), tau=float(raw.get('tau',0.1)), seed=int(raw.get('seed',42)))
def bind_run_output_dir(c, run_dir):
    run_dir.mkdir(parents=True, exist_ok=True); c.run_dir=run_dir; c.run_log=run_dir/Path(c.run_log).name; return c
