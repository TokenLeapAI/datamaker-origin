
from __future__ import annotations
from lib.json_extract import extract_json_value

def parse_classifier(raw: str)->dict:
    obj=extract_json_value(raw)
    if not isinstance(obj, dict): raise ValueError("classifier must be object")
    should=obj.get("should_filter")
    if not isinstance(should, bool):
        if str(should).strip().lower() in {"true","1","yes"}: should=True
        elif str(should).strip().lower() in {"false","0","no"}: should=False
        else: raise ValueError("should_filter")
    score=obj.get("score", 1.0 if should else 0.0)
    try: score=float(score)
    except (TypeError,ValueError): score=1.0 if should else 0.0
    return {"should_filter": should, "score": score, "rationale": str(obj.get("rationale") or "").strip()}
