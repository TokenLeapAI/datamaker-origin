from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import yaml

@dataclass
class Config:
    project_root: Path
    documents: Path
    output_dir: Path
    scores_output: Path
    askllm_kept_output: Path
    density_kept_output: Path
    run_log: Path
    prompt_ask: str
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    askllm_keep_ratio: float
    density_keep_ratio: float
    density_bandwidth: float
    run_dir: Path | None = None

def load_config(path: Path) -> Config:
    path=path.resolve(); raw=yaml.safe_load(path.read_text()); cfg_dir=path.parent
    def resolve(p):
        pp=Path(p); return pp if pp.is_absolute() else (cfg_dir/pp).resolve()
    return Config(
        project_root=cfg_dir.parent.parent,
        documents=resolve(raw['documents']),
        output_dir=resolve(raw['output_dir']),
        scores_output=Path(raw['scores_output']),
        askllm_kept_output=Path(raw['askllm_kept_output']),
        density_kept_output=Path(raw['density_kept_output']),
        run_log=Path(raw['run_log']),
        prompt_ask=raw['prompt_ask'],
        model=raw.get('model','qwen/qwen3.5-flash-02-23'),
        temperature=float(raw.get('temperature',0.0)),
        max_tokens=int(raw.get('max_tokens',8)),
        reasoning=str(raw.get('reasoning','none')),
        askllm_keep_ratio=float(raw.get('askllm_keep_ratio',0.5)),
        density_keep_ratio=float(raw.get('density_keep_ratio',0.5)),
        density_bandwidth=float(raw.get('density_bandwidth',0.5)),
    )

def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir=run_dir
    for a in ('scores_output','askllm_kept_output','density_kept_output','run_log'):
        setattr(config,a, run_dir/Path(getattr(config,a)).name)
    return config
