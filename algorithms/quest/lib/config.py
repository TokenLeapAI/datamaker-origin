from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import yaml

@dataclass
class Config:
    project_root: Path
    documents: Path
    output_dir: Path
    run_log: Path
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    queries_per_doc: int
    long_index_min_docs: int
    target_chars: int
    packs: int
    seed: int
    run_dir: Path | None = None

def load_config(path: Path) -> Config:
    path=path.resolve(); raw=yaml.safe_load(path.read_text()); cfg_dir=path.parent
    def resolve(p):
        pp=Path(p); return pp if pp.is_absolute() else (cfg_dir/pp).resolve()
    return Config(
        project_root=cfg_dir.parent.parent,
        documents=resolve(raw['documents']),
        output_dir=resolve(raw['output_dir']),
        run_log=Path(raw.get('run_log','run.log')),
        model=raw.get('model','qwen/qwen3.5-flash-02-23'),
        temperature=float(raw.get('temperature',0.2)),
        max_tokens=int(raw.get('max_tokens',128)),
        reasoning=str(raw.get('reasoning','none')),
        queries_per_doc=int(raw.get('queries_per_doc',2)),
        long_index_min_docs=int(raw.get('long_index_min_docs',2)),
        target_chars=int(raw.get('target_chars',400)),
        packs=int(raw.get('packs',3)),
        seed=int(raw.get('seed',42)),
    )

def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir=run_dir
    config.run_log=run_dir/Path(config.run_log).name
    return config
