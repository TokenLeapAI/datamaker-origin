
from __future__ import annotations
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any
import yaml
_PROMPTS=Path(__file__).resolve().parent.parent/"prompts"
PROMPT_TEMPLATES={"synthesize":"synthesize.md","judge":"judge.md"}
REQUIRED=("documents","output_dir","pairs_output","synthetic_output","rejected_output","run_log","prompt_synthesize","prompt_judge","similarity_threshold","max_pairs","syntheses_per_pair","repetition_jaccard","model","synth_temperature","judge_temperature","synth_max_tokens","judge_max_tokens","reasoning","workers")
REASONING=("max","xhigh","high","medium","low","minimal","none")

@dataclass(frozen=True)
class SbpConfig:
    documents: Path
    output_dir: Path
    pairs_output: Path
    synthetic_output: Path
    rejected_output: Path
    run_log: Path
    prompt_synthesize: str
    prompt_synthesize_path: Path
    prompt_judge: str
    prompt_judge_path: Path
    similarity_threshold: float
    max_pairs: int
    syntheses_per_pair: int
    repetition_jaccard: float
    model: str
    synth_temperature: float
    judge_temperature: float
    synth_max_tokens: int
    judge_max_tokens: int
    reasoning: Any
    workers: int

def _s(d,k):
    v=d[k]
    if not isinstance(v,str) or not v.strip(): raise ValueError(k)
    return v.strip()
def _i(d,k,minimum=None):
    v=d[k]
    if isinstance(v,bool) or not isinstance(v,int): raise ValueError(k)
    if minimum is not None and v<minimum: raise ValueError(k)
    return v
def _f(d,k):
    v=d[k]
    if isinstance(v,bool) or not isinstance(v,(int,float)): raise ValueError(k)
    return float(v)
def _r(d,k):
    v=d[k]
    if v is None: return None
    if isinstance(v,bool): return v
    if isinstance(v,int) and not isinstance(v,bool): return v
    if isinstance(v,str):
        s=v.strip().lower()
        if s in REASONING: return s
        raise ValueError(k)
    if isinstance(v,dict): return v
    raise ValueError(k)

def bind_run_output_dir(config: SbpConfig, timestamp: str|None=None) -> SbpConfig:
    stamp=timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run=config.output_dir/f"run-{stamp}"; run.mkdir(parents=True, exist_ok=True)
    return replace(config, output_dir=run, pairs_output=run/config.pairs_output.name, synthetic_output=run/config.synthetic_output.name, rejected_output=run/config.rejected_output.name, run_log=run/config.run_log.name)

def load_config(path: Path) -> SbpConfig:
    raw=yaml.safe_load(path.read_text(encoding="utf-8"))
    if set(raw)-set(REQUIRED): raise ValueError(f"unknown {sorted(set(raw)-set(REQUIRED))}")
    if set(REQUIRED)-set(raw): raise ValueError(f"missing {sorted(set(REQUIRED)-set(raw))}")
    cd=path.parent.resolve()
    def rp(v):
        p=Path(v); return p if p.is_absolute() else (cd/p).resolve()
    def bn(k):
        v=_s(raw,k); name=Path(v).name
        if name!=v: raise ValueError(k)
        return Path(name)
    for k,e in (("prompt_synthesize","synthesize"),("prompt_judge","judge")):
        if _s(raw,k)!=e: raise ValueError(k)
    thr=_f(raw,"similarity_threshold");
    if not 0<=thr<=1: raise ValueError("threshold")
    rj=_f(raw,"repetition_jaccard");
    if not 0<rj<=1: raise ValueError("rep")
    return SbpConfig(
        documents=rp(_s(raw,"documents")), output_dir=rp(_s(raw,"output_dir")),
        pairs_output=bn("pairs_output"), synthetic_output=bn("synthetic_output"), rejected_output=bn("rejected_output"), run_log=bn("run_log"),
        prompt_synthesize="synthesize", prompt_synthesize_path=_PROMPTS/"synthesize.md",
        prompt_judge="judge", prompt_judge_path=_PROMPTS/"judge.md",
        similarity_threshold=thr, max_pairs=_i(raw,"max_pairs",1), syntheses_per_pair=_i(raw,"syntheses_per_pair",1),
        repetition_jaccard=rj, model=_s(raw,"model"),
        synth_temperature=_f(raw,"synth_temperature"), judge_temperature=_f(raw,"judge_temperature"),
        synth_max_tokens=_i(raw,"synth_max_tokens",1), judge_max_tokens=_i(raw,"judge_max_tokens",1),
        reasoning=_r(raw,"reasoning"), workers=_i(raw,"workers",1),
    )
