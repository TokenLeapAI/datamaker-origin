
from __future__ import annotations
from lib.json_extract import extract_json_value

def parse_clean(raw: str)->dict:
    obj=extract_json_value(raw)
    if isinstance(obj, str) and obj.strip():
        return {"cleaned_text": obj.strip(), "notes": ""}
    if not isinstance(obj, dict): raise ValueError("clean object")
    text=obj.get("cleaned_text") or obj.get("text") or obj.get("content")
    if not isinstance(text,str) or not text.strip(): raise ValueError("cleaned_text")
    return {"cleaned_text": text.strip(), "notes": str(obj.get("notes") or "").strip()}

def parse_quality(raw: str)->dict:
    obj=extract_json_value(raw)
    if not isinstance(obj, dict): raise ValueError("quality object")
    score=obj.get("score")
    score=int(score)
    if score<1 or score>5: raise ValueError("score range")
    return {"score": score, "rationale": str(obj.get("rationale") or "").strip()}
