from __future__ import annotations
import json, re

def extract_json(raw: str):
    text=(raw or '').strip()
    fence=re.search(r'```(?:json)?\s*(\{.*\}|\[.*\])\s*```', text, re.S)
    blob=fence.group(1) if fence else text
    for a,b in (('{','}'),('[',']')):
        s,e=blob.find(a), blob.rfind(b)
        if s>=0 and e>s:
            try: return json.loads(blob[s:e+1])
            except json.JSONDecodeError:
                pass
    return None

def rule_check(traj: dict) -> tuple[bool,str]:
    tools=traj.get('tools') or []
    names=set()
    for t in tools:
        fn=(t.get('function') or t)
        name=fn.get('name')
        params=(fn.get('parameters') or {})
        if not name or params.get('type') not in (None,'object'):
            return False, 'bad tool schema'
        names.add(name)
    msgs=traj.get('messages') or []
    if not msgs or msgs[0].get('role')!='system':
        return False, 'missing system'
    for m in msgs:
        role=m.get('role')
        if role not in {'system','user','assistant','tool'}:
            return False, f'bad role {role}'
        for call in m.get('tool_calls') or []:
            fn=(call.get('function') or {})
            if fn.get('name') not in names:
                return False, f"unknown tool {fn.get('name')}"
            args=fn.get('arguments')
            if isinstance(args,str):
                try: json.loads(args)
                except json.JSONDecodeError:
                    return False, 'bad arguments json'
    return True, 'ok'
