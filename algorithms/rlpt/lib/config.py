from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import yaml

@dataclass
class Config:
    project_root: Path
    documents: Path
    benchmarks: Path
    output_dir: Path
    run_log: Path
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    min_tokens: int
    max_tokens_seg: int
    max_context: int
    jaccard_threshold: float
    run_dir: Path | None = None

def load_config(path: Path) -> Config:
    path=path.resolve(); raw=yaml.safe_load(path.read_text()); d=path.parent
    def resolve(p):
        pp=Path(p); return pp if pp.is_absolute() else (d/pp).resolve()
    return Config(d.parent.parent, resolve(raw['documents']), resolve(raw['benchmarks']), resolve(raw['output_dir']),
                  Path(raw.get('run_log','run.log')), raw.get('model','qwen/qwen3.5-flash-02-23'),
                  float(raw.get('temperature',0.0)), int(raw.get('max_tokens',512)), str(raw.get('reasoning','none')),
                  int(raw.get('min_tokens',4)), int(raw.get('max_tokens_seg',256)), int(raw.get('max_context',2048)),
                  float(raw.get('jaccard_threshold',0.7)))

def bind_run_output_dir(c, run_dir):
    run_dir.mkdir(parents=True, exist_ok=True); c.run_dir=run_dir; c.run_log=run_dir/Path(c.run_log).name; return c
