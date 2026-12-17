
from __future__ import annotations
import json, re
from pathlib import Path
_PLACEHOLDER=re.compile(r"\{([a-zA-Z0-9_]+)\}")

def load_text_prompt(p: Path)->str: return p.read_text(encoding="utf-8").strip()
def fill_prompt_template(template: str, **values: str)->str:
    def rep(m):
        k=m.group(1)
        return values[k] if k in values else m.group(0)
    return _PLACEHOLDER.sub(rep, template)
def append_jsonl(path: Path, record: dict)->None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a",encoding="utf-8") as f: f.write(json.dumps(record, ensure_ascii=False)+"\n")
def load_jsonl_docs(path: Path)->list[dict]:
    rows=[]
    for i,line in enumerate(path.read_text(encoding="utf-8").splitlines(),1):
        line=line.strip()
        if not line: continue
        rec=json.loads(line)
        if not isinstance(rec.get("id"),str) or not isinstance(rec.get("text"),str):
            raise ValueError(f"bad doc line {i}")
        rows.append({"id":rec["id"].strip(),"text":rec["text"].strip(),"domain":str(rec.get("domain") or "").strip()})
    return rows
def load_validation(path: Path)->list[dict]:
    rows=[]
    for line in path.read_text(encoding="utf-8").splitlines():
        line=line.strip()
        if not line: continue
        rec=json.loads(line)
        rows.append({"id":str(rec.get("id")),"question":str(rec["question"]).strip(),"answer":str(rec.get("answer") or "").strip()})
    return rows
