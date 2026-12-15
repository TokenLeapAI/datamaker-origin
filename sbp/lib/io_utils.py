
from __future__ import annotations
import json, re
from pathlib import Path
_PLACEHOLDER = re.compile(r"\{([a-zA-Z0-9_]+)\}")

def load_text_prompt(prompt_path: Path) -> str:
    return prompt_path.read_text(encoding="utf-8").strip()

def fill_prompt_template(template: str, **values: str) -> str:
    def replacer(match: re.Match[str]) -> str:
        key = match.group(1)
        return values[key] if key in values else match.group(0)
    return _PLACEHOLDER.sub(replacer, template)

def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")

def load_documents(path: Path) -> list[dict]:
    rows=[]
    seen=set()
    for i,line in enumerate(path.read_text(encoding="utf-8").splitlines(),1):
        line=line.strip()
        if not line: continue
        rec=json.loads(line)
        did=rec.get("id"); text=rec.get("text")
        if not isinstance(did,str) or not did.strip(): raise ValueError(f"bad id line {i}")
        if not isinstance(text,str) or not text.strip(): raise ValueError(f"bad text line {i}")
        if did in seen: raise ValueError(f"dup {did}")
        seen.add(did)
        rows.append({"id":did.strip(),"text":text.strip()})
    if not rows: raise ValueError("empty docs")
    return rows
