from __future__ import annotations
import re

def extract_python_block(text: str) -> str:
    m=re.search(r"```python\s*(.*?)```", text or "", re.DOTALL|re.I)
    if m: return m.group(1).strip()
    m=re.search(r"```\s*(.*?)```", text or "", re.DOTALL)
    if m: return m.group(1).strip()
    return (text or "").strip()

def parse_sgcr(raw: str) -> dict:
    score=-1.0
    m=re.search(r"###\s*Evaluation:\s*([0-9.]+)", raw or "", re.I)
    if m:
        try: score=float(m.group(1))
        except Exception: score=-1.0
    code=extract_python_block(raw)
    if not code: raise ValueError('no improved code')
    return {"evaluation_score": score, "improved_code": code}
