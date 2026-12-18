from __future__ import annotations

import json
import re
from typing import Any


def parse_yes_no(raw: str) -> bool | None:
    if not raw:
        return None
    t = raw.strip().lower()
    if re.search(r"\byes\b", t) and not re.search(r"\bno\b", t):
        return True
    if t.startswith("yes"):
        return True
    if re.search(r"\bno\b", t) or t.startswith("no"):
        return False
    if "tutorial" in t and "not" not in t:
        return True
    return None


def extract_json(raw: str) -> Any | None:
    if not raw:
        return None
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{[\s\S]*\}", text)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None


def parse_success(raw: str) -> bool | None:
    if not raw:
        return None
    t = raw.strip().lower()
    if re.search(r"success\s*[:=]\s*true", t) or re.search(r"\bsuccess\b", t) and "fail" not in t[:40]:
        if "success: false" in t or "success=false" in t or "failed" in t:
            # check explicit
            m = re.search(r"success\s*[:=]\s*(true|false)", t)
            if m:
                return m.group(1) == "true"
        m = re.search(r"success\s*[:=]\s*(true|false)", t)
        if m:
            return m.group(1) == "true"
        if "fail" in t:
            return False
        return True
    m = re.search(r"success\s*[:=]\s*(true|false|yes|no)", t)
    if m:
        return m.group(1) in ("true", "yes")
    if t.startswith("fail") or "failed" in t:
        return False
    return None
