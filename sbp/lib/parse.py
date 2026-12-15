
from __future__ import annotations
from lib.json_extract import extract_json_value

def parse_synth(raw: str) -> dict:
    obj=extract_json_value(raw)
    if not isinstance(obj, dict): raise ValueError("synth must be object")
    text=obj.get("text"); title=obj.get("title") or ""
    concept=obj.get("core_concept") or ""
    if not isinstance(text,str) or not text.strip(): raise ValueError("missing text")
    return {"title": str(title).strip(), "text": text.strip(), "core_concept": str(concept).strip()}

def parse_judge(raw: str) -> dict:
    obj=extract_json_value(raw)
    if not isinstance(obj, dict): raise ValueError("judge must be object")
    return {
        "relevant": bool(obj.get("relevant")),
        "factual_ok": bool(obj.get("factual_ok")),
        "rationale": str(obj.get("rationale") or "").strip(),
    }
