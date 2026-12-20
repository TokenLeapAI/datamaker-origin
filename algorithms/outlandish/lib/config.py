from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import yaml
@dataclass
class Config:
    project_root: Path; keywords: Path; output_dir: Path; run_log: Path
    model: str; temperature: float; max_tokens: int; reasoning: str
    samples_per_keyword: int; categories: list; run_dir: Path|None=None
def load_config(path: Path) -> Config:
    path=path.resolve(); raw=yaml.safe_load(path.read_text()); cfg_dir=path.parent
    def resolve(p):
        pp=Path(p); return pp if pp.is_absolute() else (cfg_dir/pp).resolve()
    return Config(project_root=cfg_dir.parent.parent, keywords=resolve(raw['keywords']),
        output_dir=resolve(raw['output_dir']), run_log=Path(raw.get('run_log','run.log')),
        model=raw.get('model','qwen/qwen3.5-flash-02-23'), temperature=float(raw.get('temperature',0.8)),
        max_tokens=int(raw.get('max_tokens',180)), reasoning=str(raw.get('reasoning','none')),
        samples_per_keyword=int(raw.get('samples_per_keyword',2)),
        categories=list(raw.get('categories',['real_fact','plausible_fiction','random_story'])))
def bind_run_output_dir(c, run_dir):
    run_dir.mkdir(parents=True, exist_ok=True); c.run_dir=run_dir; c.run_log=run_dir/Path(c.run_log).name; return c
