
from __future__ import annotations
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any
import yaml
_P=Path(__file__).resolve().parent.parent/"prompts"
TEMP={"generate_rubrics":"generate_rubrics.md","generate_qa":"generate_qa.md","refine_rubric":"refine_rubric.md"}
REQ=("documents","validation","output_dir","rubrics_output","qa_output","rejected_output","run_log","prompt_rubrics","prompt_qa","prompt_refine","domain","max_docs","refine_rounds","influence_refine_threshold","model","rubric_temperature","qa_temperature","refine_temperature","rubric_max_tokens","qa_max_tokens","refine_max_tokens","reasoning","workers")
REASONING=("max","xhigh","high","medium","low","minimal","none")

@dataclass(frozen=True)
class OptimSynConfig:
    documents: Path; validation: Path; output_dir: Path
    rubrics_output: Path; qa_output: Path; rejected_output: Path; run_log: Path
    prompt_rubrics: str; prompt_rubrics_path: Path
    prompt_qa: str; prompt_qa_path: Path
    prompt_refine: str; prompt_refine_path: Path
    domain: str; max_docs: int; refine_rounds: int; influence_refine_threshold: float
    model: str; rubric_temperature: float; qa_temperature: float; refine_temperature: float
    rubric_max_tokens: int; qa_max_tokens: int; refine_max_tokens: int
    reasoning: Any; workers: int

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

def bind_run_output_dir(c: OptimSynConfig, timestamp=None)->OptimSynConfig:
    stamp=timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run=c.output_dir/f"run-{stamp}"; run.mkdir(parents=True, exist_ok=True)
    return replace(c, output_dir=run, rubrics_output=run/c.rubrics_output.name, qa_output=run/c.qa_output.name, rejected_output=run/c.rejected_output.name, run_log=run/c.run_log.name)

def load_config(path: Path)->OptimSynConfig:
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
    for k,e in (("prompt_rubrics","generate_rubrics"),("prompt_qa","generate_qa"),("prompt_refine","refine_rubric")):
        if _s(raw,k)!=e: raise ValueError(k)
    return OptimSynConfig(
        documents=rp(_s(raw,"documents")), validation=rp(_s(raw,"validation")), output_dir=rp(_s(raw,"output_dir")),
        rubrics_output=bn("rubrics_output"), qa_output=bn("qa_output"), rejected_output=bn("rejected_output"), run_log=bn("run_log"),
        prompt_rubrics="generate_rubrics", prompt_rubrics_path=_P/TEMP["generate_rubrics"],
        prompt_qa="generate_qa", prompt_qa_path=_P/TEMP["generate_qa"],
        prompt_refine="refine_rubric", prompt_refine_path=_P/TEMP["refine_rubric"],
        domain=_s(raw,"domain"), max_docs=_i(raw,"max_docs",1), refine_rounds=_i(raw,"refine_rounds",0),
        influence_refine_threshold=_f(raw,"influence_refine_threshold"), model=_s(raw,"model"),
        rubric_temperature=_f(raw,"rubric_temperature"), qa_temperature=_f(raw,"qa_temperature"), refine_temperature=_f(raw,"refine_temperature"),
        rubric_max_tokens=_i(raw,"rubric_max_tokens",1), qa_max_tokens=_i(raw,"qa_max_tokens",1), refine_max_tokens=_i(raw,"refine_max_tokens",1),
        reasoning=_r(raw,"reasoning"), workers=_i(raw,"workers",1),
    )
