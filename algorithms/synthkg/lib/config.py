
from __future__ import annotations
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any
import yaml
_P=Path(__file__).resolve().parent.parent/"prompts"
TEMP={"decontext":"decontext.md","entities":"entities.md","propositions":"propositions.md"}
REQ=("documents","output_dir","kg_output","rejected_output","run_log","prompt_decontext","prompt_entities","prompt_propositions","max_docs","max_chars_per_chunk","rouge1_threshold","model","temperature","max_tokens","reasoning","workers")
REASONING=("max","xhigh","high","medium","low","minimal","none")

@dataclass(frozen=True)
class SynthKGConfig:
    documents: Path; output_dir: Path; kg_output: Path; rejected_output: Path; run_log: Path
    prompt_decontext: str; prompt_decontext_path: Path
    prompt_entities: str; prompt_entities_path: Path
    prompt_propositions: str; prompt_propositions_path: Path
    max_docs: int; max_chars_per_chunk: int; rouge1_threshold: float
    model: str; temperature: float; max_tokens: int; reasoning: Any; workers: int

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

def bind_run_output_dir(c: SynthKGConfig, timestamp=None)->SynthKGConfig:
    stamp=timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run=c.output_dir/f"run-{stamp}"; run.mkdir(parents=True, exist_ok=True)
    return replace(c, output_dir=run, kg_output=run/c.kg_output.name, rejected_output=run/c.rejected_output.name, run_log=run/c.run_log.name)

def load_config(path: Path)->SynthKGConfig:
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
    for k,e in (("prompt_decontext","decontext"),("prompt_entities","entities"),("prompt_propositions","propositions")):
        if _s(raw,k)!=e: raise ValueError(k)
    return SynthKGConfig(
        documents=rp(_s(raw,"documents")), output_dir=rp(_s(raw,"output_dir")),
        kg_output=bn("kg_output"), rejected_output=bn("rejected_output"), run_log=bn("run_log"),
        prompt_decontext="decontext", prompt_decontext_path=_P/TEMP["decontext"],
        prompt_entities="entities", prompt_entities_path=_P/TEMP["entities"],
        prompt_propositions="propositions", prompt_propositions_path=_P/TEMP["propositions"],
        max_docs=_i(raw,"max_docs",1), max_chars_per_chunk=_i(raw,"max_chars_per_chunk",32),
        rouge1_threshold=_f(raw,"rouge1_threshold"), model=_s(raw,"model"),
        temperature=_f(raw,"temperature"), max_tokens=_i(raw,"max_tokens",1),
        reasoning=_r(raw,"reasoning"), workers=_i(raw,"workers",1),
    )
