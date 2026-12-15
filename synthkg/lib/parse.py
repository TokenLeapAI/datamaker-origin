
from __future__ import annotations
from lib.json_extract import extract_json_value

def parse_decontext(raw: str)->str:
    obj=extract_json_value(raw)
    if isinstance(obj, dict):
        t=obj.get("rewritten") or obj.get("text")
        if isinstance(t,str) and t.strip(): return t.strip()
    raise ValueError("bad decontext")

def parse_entities(raw: str)->list[dict]:
    obj=extract_json_value(raw)
    ents=obj.get("entities") if isinstance(obj,dict) else obj
    if not isinstance(ents,list): raise ValueError("entities")
    out=[]
    for e in ents:
        if not isinstance(e,dict): continue
        name=e.get("name"); typ=e.get("type") or "Entity"
        if isinstance(name,str) and name.strip():
            out.append({"name":name.strip(),"type":str(typ).strip() or "Entity"})
    return out

def parse_propositions(raw: str)->list[dict]:
    obj=extract_json_value(raw)
    items=obj.get("items") if isinstance(obj,dict) else obj
    if not isinstance(items,list): raise ValueError("items")
    out=[]
    for it in items:
        if not isinstance(it,dict): continue
        src,pred,tgt,prop=it.get("source"),it.get("predicate"),it.get("target"),it.get("proposition")
        if all(isinstance(x,str) and x.strip() for x in (src,pred,tgt,prop)):
            out.append({"source":src.strip(),"predicate":pred.strip(),"target":tgt.strip(),"proposition":prop.strip()})
    return out
