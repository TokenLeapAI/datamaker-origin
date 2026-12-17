from __future__ import annotations
import json, re
from typing import Any

_THINK=re.compile(r"(?is)<(?:think|thinking|reasoning)>.*?</(?:think|thinking|reasoning)>")
_BLOCK=re.compile(r"```json\s*(.*?)```", re.DOTALL|re.I)
FIELDS={"patient_info","chief_complaint","history_of_present_illness","hospital_course","discharge_diagnosis","discharge_instructions"}

def strip_think(t: str)->str:
    return _THINK.sub("", t or "").strip()

def extract_json(raw: str) -> Any:
    text=strip_think(raw)
    for block in reversed(_BLOCK.findall(text)):
        try: return json.loads(block.strip())
        except Exception: pass
    s,e=text.find('{'), text.rfind('}')
    if s>=0 and e>s:
        try: return json.loads(text[s:e+1])
        except Exception: pass
    raise ValueError('no json')

def parse_emr(raw: str) -> dict:
    obj=extract_json(raw)
    if not isinstance(obj, dict): raise ValueError('emr')
    out={}
    for f in FIELDS:
        if f not in obj or not isinstance(obj[f], str) or not obj[f].strip():
            raise ValueError(f'missing {f}')
        out[f]=obj[f].strip()
    return out

def parse_critic(raw: str) -> dict:
    obj=extract_json(raw)
    if not isinstance(obj, dict) or 'meets_requirement' not in obj: raise ValueError('critic')
    return {'meets_requirement': bool(obj['meets_requirement'])}

def parse_adviser(raw: str) -> dict:
    obj=extract_json(raw)
    if not isinstance(obj, dict): raise ValueError('adviser')
    field=obj.get('field_to_modify'); sug=obj.get('modification_suggestion')
    if not isinstance(field,str) or not isinstance(sug,str): raise ValueError('adviser fields')
    return {'field_to_modify': field.strip(), 'modification_suggestion': sug.strip()}

def parse_field_patch(raw: str, field: str) -> dict:
    obj=extract_json(raw)
    if not isinstance(obj, dict): raise ValueError('patch')
    if field in obj and isinstance(obj[field], str):
        return {field: obj[field].strip()}
    # if full emr returned
    if field in obj: return {field: str(obj[field]).strip()}
    raise ValueError('patch field')
