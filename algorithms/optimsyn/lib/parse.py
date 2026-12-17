
from __future__ import annotations
import json
from lib.json_extract import extract_json_value

def parse_rubric(raw: str)->dict:
    obj=extract_json_value(raw)
    if not isinstance(obj, dict): raise ValueError("rubric must be object")
    # normalize keys
    out={}
    mapping={
        "Prompt-related":"Prompt-related",
        "prompt-related":"Prompt-related",
        "prompt_related":"Prompt-related",
        "Response-related":"Response-related",
        "response-related":"Response-related",
        "response_related":"Response-related",
        "Prompt-Response alignment":"Prompt-Response alignment",
        "prompt-response alignment":"Prompt-Response alignment",
        "prompt_response_alignment":"Prompt-Response alignment",
        "Technical/trainability aspects":"Technical/trainability aspects",
        "technical/trainability aspects":"Technical/trainability aspects",
        "trainability":"Technical/trainability aspects",
    }
    for k,v in obj.items():
        nk=mapping.get(k, k)
        out[nk]=v if isinstance(v,str) else json.dumps(v, ensure_ascii=False)
    # ensure required-ish fields
    for req in ["Prompt-related","Response-related"]:
        if req not in out or not str(out[req]).strip():
            raise ValueError(f"rubric missing {req}")
    out.setdefault("Prompt-Response alignment", "Question and answer must align.")
    out.setdefault("Technical/trainability aspects", "Valid JSON, no PII, concise.")
    return out

def parse_qa_messages(raw: str)->dict:
    obj=extract_json_value(raw)
    if not isinstance(obj, dict): raise ValueError("qa must be object")
    messages=obj.get("messages")
    if not isinstance(messages, list) or len(messages)<2:
        # tolerate question/answer
        q=obj.get("question") or obj.get("user")
        a=obj.get("answer") or obj.get("assistant")
        if isinstance(q,str) and isinstance(a,str) and q.strip() and a.strip():
            messages=[
                {"role":"system","content":"you are a helpful assistent."},
                {"role":"user","content":q.strip()},
                {"role":"assistant","content":a.strip()},
            ]
        else:
            raise ValueError("missing messages")
    user=next((m.get("content") for m in messages if isinstance(m,dict) and m.get("role")=="user"), "")
    asst=next((m.get("content") for m in messages if isinstance(m,dict) and m.get("role")=="assistant"), "")
    if not isinstance(user,str) or not user.strip() or not isinstance(asst,str) or not asst.strip():
        raise ValueError("invalid user/assistant")
    return {"messages": messages, "question": user.strip(), "answer": asst.strip()}

def valid_qa(qa: dict)->bool:
    q,a=qa.get("question",""), qa.get("answer","")
    if len(q)<8 or len(a)<8: return False
    if q.lower()==a.lower(): return False
    return True
