from __future__ import annotations
import json
from pathlib import Path
from typing import Any

def load_jsonl(path: Path) -> list[dict]:
    rows=[]
    with path.open(encoding='utf-8') as f:
        for line in f:
            line=line.strip()
            if line: rows.append(json.loads(line))
    return rows

def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for obj in rows:
            f.write(json.dumps(obj, ensure_ascii=False)+'\n')

def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')

def load_text_prompt(root: Path, name: str) -> str:
    return (root/'prompts'/f'{name}.md').read_text(encoding='utf-8')

def fill(t: str, **kw: Any) -> str:
    for k,v in kw.items():
        t=t.replace('{'+k+'}', str(v))
    return t
