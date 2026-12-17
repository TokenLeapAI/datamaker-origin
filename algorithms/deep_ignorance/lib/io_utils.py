
from __future__ import annotations
import csv, json, re
from pathlib import Path
_PLACEHOLDER=re.compile(r"\{([a-zA-Z0-9_]+)\}")

def load_text_prompt(p: Path)->str: return p.read_text(encoding="utf-8").strip()
def fill_prompt_template(template: str, **values: str)->str:
    def rep(m):
        k=m.group(1); return values[k] if k in values else m.group(0)
    return _PLACEHOLDER.sub(rep, template)
def append_jsonl(path: Path, record: dict)->None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a",encoding="utf-8") as f: f.write(json.dumps(record, ensure_ascii=False)+"\n")
def load_documents(path: Path)->list[dict]:
    rows=[]
    for i,line in enumerate(path.read_text(encoding="utf-8").splitlines(),1):
        line=line.strip()
        if not line: continue
        rec=json.loads(line)
        if not isinstance(rec.get("id"),str) or not isinstance(rec.get("text"),str):
            raise ValueError(f"bad doc line {i}")
        rows.append({"id":rec["id"].strip(),"text":rec["text"].strip()})
    return rows
def load_blocklist(path: Path, pos_ratio_threshold: float)->list[str]:
    if not path.exists(): raise FileNotFoundError(path)
    words=[]
    with path.open(encoding="utf-8") as f:
        reader=csv.DictReader(f)
        for row in reader:
            kw=(row.get("keyword") or "").strip()
            if not kw: continue
            try: pos=float(row.get("pos_ratio") or 0)
            except ValueError: pos=0.0
            relevant=str(row.get("is_relevant","True")).strip().lower() in {"1","true","yes","y"}
            if pos > pos_ratio_threshold and relevant:
                words.append(kw)
    if not words: raise ValueError("empty blocklist after thresholding")
    return words
