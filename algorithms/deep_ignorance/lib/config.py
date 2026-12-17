
from __future__ import annotations
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any
import yaml
_P=Path(__file__).resolve().parent.parent/"prompts"
REQ=("documents","blocklist","output_dir","kept_output","filtered_output","judgments_output","run_log","prompt_classifier","pos_ratio_threshold","keyword_count_threshold","model","classifier_temperature","classifier_max_tokens","reasoning","workers")
REASONING=("max","xhigh","high","medium","low","minimal","none")

@dataclass(frozen=True)
class DeepIgnoranceConfig:
    documents: Path; blocklist: Path; output_dir: Path
    kept_output: Path; filtered_output: Path; judgments_output: Path; run_log: Path
    prompt_classifier: str; prompt_classifier_path: Path
    pos_ratio_threshold: float; keyword_count_threshold: int
    model: str; classifier_temperature: float; classifier_max_tokens: int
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

def bind_run_output_dir(c: DeepIgnoranceConfig, timestamp=None)->DeepIgnoranceConfig:
    stamp=timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run=c.output_dir/f"run-{stamp}"; run.mkdir(parents=True, exist_ok=True)
    return replace(c, output_dir=run, kept_output=run/c.kept_output.name, filtered_output=run/c.filtered_output.name, judgments_output=run/c.judgments_output.name, run_log=run/c.run_log.name)

def load_config(path: Path)->DeepIgnoranceConfig:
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
    if _s(raw,"prompt_classifier")!="classifier": raise ValueError("prompt_classifier")
    return DeepIgnoranceConfig(
        documents=rp(_s(raw,"documents")), blocklist=rp(_s(raw,"blocklist")), output_dir=rp(_s(raw,"output_dir")),
        kept_output=bn("kept_output"), filtered_output=bn("filtered_output"), judgments_output=bn("judgments_output"), run_log=bn("run_log"),
        prompt_classifier="classifier", prompt_classifier_path=_P/"classifier.md",
        pos_ratio_threshold=_f(raw,"pos_ratio_threshold"), keyword_count_threshold=_i(raw,"keyword_count_threshold",1),
        model=_s(raw,"model"), classifier_temperature=_f(raw,"classifier_temperature"), classifier_max_tokens=_i(raw,"classifier_max_tokens",1),
        reasoning=_r(raw,"reasoning"), workers=_i(raw,"workers",1),
    )
