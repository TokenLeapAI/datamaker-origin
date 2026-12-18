from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import yaml

@dataclass
class Config:
    project_root: Path
    code_docs: Path
    math_docs: Path
    decontam_refs: Path
    output_dir: Path
    filtered_output: Path
    sgcr_output: Path
    scor_output: Path
    math_output: Path
    kept_output: Path
    run_log: Path
    prompt_sgcr: str
    prompt_scor: str
    prompt_math: str
    model: str
    temperature: float
    max_tokens: int
    reasoning: str
    min_pylint_score: float
    use_pylint: bool
    decontam_jaccard: float
    max_code: int
    max_math: int
    run_dir: Path | None = None

def load_config(path: Path) -> Config:
    path=path.resolve(); raw=yaml.safe_load(path.read_text()); cfg_dir=path.parent
    def resolve(p):
        pp=Path(p); return pp if pp.is_absolute() else (cfg_dir/pp).resolve()
    return Config(
        project_root=cfg_dir.parent.parent,
        code_docs=resolve(raw['code_docs']),
        math_docs=resolve(raw['math_docs']),
        decontam_refs=resolve(raw['decontam_refs']),
        output_dir=resolve(raw['output_dir']),
        filtered_output=Path(raw['filtered_output']),
        sgcr_output=Path(raw['sgcr_output']),
        scor_output=Path(raw['scor_output']),
        math_output=Path(raw['math_output']),
        kept_output=Path(raw['kept_output']),
        run_log=Path(raw['run_log']),
        prompt_sgcr=raw['prompt_sgcr'],
        prompt_scor=raw['prompt_scor'],
        prompt_math=raw['prompt_math'],
        model=raw.get('model','qwen/qwen3.5-flash-02-23'),
        temperature=float(raw.get('temperature',0.2)),
        max_tokens=int(raw.get('max_tokens',1200)),
        reasoning=str(raw.get('reasoning','none')),
        min_pylint_score=float(raw.get('min_pylint_score',7.0)),
        use_pylint=bool(raw.get('use_pylint', False)),
        decontam_jaccard=float(raw.get('decontam_jaccard',0.8)),
        max_code=int(raw.get('max_code',3)),
        max_math=int(raw.get('max_math',2)),
    )

def bind_run_output_dir(config: Config, run_dir: Path) -> Config:
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_dir=run_dir
    for a in ('filtered_output','sgcr_output','scor_output','math_output','kept_output','run_log'):
        setattr(config,a, run_dir/Path(getattr(config,a)).name)
    return config
