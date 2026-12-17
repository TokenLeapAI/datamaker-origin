from __future__ import annotations
import json
from pathlib import Path
from typing import Any

def load_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))

def append_jsonl(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(obj, ensure_ascii=False)+'\n')

def write_json(path: Path, obj: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')

def load_text_prompt(project_root: Path, name: str) -> str:
    return (project_root/'prompts'/f'{name}.md').read_text(encoding='utf-8')

def fill(template: str, **kwargs) -> str:
    out=template
    for k,v in kwargs.items():
        out=out.replace('{'+k+'}', str(v))
    return out
