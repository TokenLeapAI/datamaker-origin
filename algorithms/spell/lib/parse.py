from __future__ import annotations
import re
from lib.json_extract import extract_json_value, strip_think

def parse_qa(raw: str) -> dict:
    obj = extract_json_value(raw)
    if not isinstance(obj, dict):
        raise ValueError("qa not object")
    q = obj.get("question"); a = obj.get("answer")
    if not isinstance(q,str) or not q.strip(): raise ValueError("question")
    if not isinstance(a,str) and not isinstance(a,(int,float)): raise ValueError("answer")
    return {"question": q.strip(), "answer": str(a).strip()}

def parse_responder(raw: str) -> str:
    text = strip_think(raw)
    m = re.search(r"The correct answer is\s*(.+?)\.?\s*$", text, re.IGNORECASE|re.DOTALL)
    if m: return m.group(1).strip().strip('"').strip()
    # fallback last non-empty line
    lines=[ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines: raise ValueError("empty responder")
    return lines[-1]

def parse_verifier(raw: str) -> dict:
    text = strip_think(raw)
    yes = "[[YES]]" in text.upper()
    no = "[[NO]]" in text.upper()
    if yes and not no:
        return {"equivalent": True, "decision": "YES"}
    if no and not yes:
        return {"equivalent": False, "decision": "NO"}
    # Decision line
    m = re.search(r"Decision:\s*\[\[(YES|NO)\]\]", text, re.IGNORECASE)
    if m:
        d=m.group(1).upper()
        return {"equivalent": d=="YES", "decision": d}
    raise ValueError("verifier decision")
