
from __future__ import annotations
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any
import yaml
_P=Path(__file__).resolve().parent.parent/"prompts"
REQ=("documents","benchmarks","output_dir","cleaned_output","corpus_output","rejected_output","run_log","prompt_clean","prompt_quality","min_quality","minhash_threshold","decontam_threshold","model","clean_temperature","quality_temperature","clean_max_tokens","quality_max_tokens","reasoning","workers")
REASONING=("max","xhigh","high","medium","low","minimal","none")

@dataclass(frozen=True)
class NemotronConfig:
    documents: Path; benchmarks: Path; output_dir: Path
    cleaned_output: Path; corpus_output: Path; rejected_output: Path; run_log: Path
    prompt_clean: str; prompt_clean_path: Path
    prompt_quality: str; prompt_quality_path: Path
    min_quality: int; minhash_threshold: float; decontam_threshold: float
    model: str; clean_temperature: float; quality_temperature: float
    clean_max_tokens: int; quality_max_tokens: int; reasoning: Any; workers: int

def _s(d,k):
    v=d[k]
    if not isinstance(v,str) or not v.strip(): raise ValueError(k)
    return v.strip()
def _i(d,k,m=None):
    v=d[k]
    if isinstance(v,bool) or not isinstance(v,int): raise ValueError(k)
    if m is not None and v<m: raise ValueError(k)
    return v
def _f(d,k):
    v=d[k]
    if isinstance(v,bool) or not isinstance(v,(int,float)): raise ValueError(k)
    return float(v)
def _r(d,k):
    v=d[k]
    if v is None: return None
    if isinstance(v,(bool,int,dict)): return v
    if isinstance(v,str) and v.strip().lower() in REASONING: return v.strip().lower()
    raise ValueError(k)

def bind_run_output_dir(c: NemotronConfig, timestamp=None)->NemotronConfig:
    stamp=timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run=c.output_dir/f"run-{stamp}"; run.mkdir(parents=True, exist_ok=True)
    return replace(c, output_dir=run, cleaned_output=run/c.cleaned_output.name, corpus_output=run/c.corpus_output.name, rejected_output=run/c.rejected_output.name, run_log=run/c.run_log.name)

def load_config(path: Path)->NemotronConfig:
    raw=yaml.safe_load(path.read_text(encoding="utf-8"))
    if set(raw)-set(REQ): raise ValueError(str(sorted(set(raw)-set(REQ))))
    if set(REQ)-set(raw): raise ValueError(str(sorted(set(REQ)-set(raw))))
    cd=path.parent.resolve()
    def rp(v):
        p=Path(v); return p if p.is_absolute() else (cd/p).resolve()
    def bn(k):
        v=_s(raw,k); n=Path(v).name
        if n!=v: raise ValueError(k)
        return Path(n)
    for k,e in (("prompt_clean","clean"),("prompt_quality","quality")):
        if _s(raw,k)!=e: raise ValueError(k)
    return NemotronConfig(
        documents=rp(_s(raw,"documents")), benchmarks=rp(_s(raw,"benchmarks")), output_dir=rp(_s(raw,"output_dir")),
        cleaned_output=bn("cleaned_output"), corpus_output=bn("corpus_output"), rejected_output=bn("rejected_output"), run_log=bn("run_log"),
        prompt_clean="clean", prompt_clean_path=_P/"clean.md",
        prompt_quality="quality", prompt_quality_path=_P/"quality.md",
        min_quality=_i(raw,"min_quality",1), minhash_threshold=_f(raw,"minhash_threshold"), decontam_threshold=_f(raw,"decontam_threshold"),
        model=_s(raw,"model"), clean_temperature=_f(raw,"clean_temperature"), quality_temperature=_f(raw,"quality_temperature"),
        clean_max_tokens=_i(raw,"clean_max_tokens",1), quality_max_tokens=_i(raw,"quality_max_tokens",1),
        reasoning=_r(raw,"reasoning"), workers=_i(raw,"workers",1),
    )
