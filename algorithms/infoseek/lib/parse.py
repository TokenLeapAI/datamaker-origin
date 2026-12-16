"""Parse Planner / Browser / quality LLM outputs (InfoSeek upstream formats)."""

from __future__ import annotations

import json
import re
from typing import Any

from lib.json_extract import extract_json_value

_ACTION = re.compile(r"\\Actionboxed\{(.*?)\}", re.DOTALL)
_ENTITY = re.compile(r"\\Entityboxed\{(.*?)\}", re.DOTALL)
_HREF = re.compile(r'\\href_boxed\{.*?href="([^"]+)".*?\}', re.DOTALL | re.IGNORECASE)
_HREF_DONE = re.compile(r"\\href_boxed\{(.*?)\}", re.DOTALL)


def extract_action_and_entity(output: str) -> tuple[str, str]:
    action_match = _ACTION.search(output)
    if not action_match:
        action_match = re.search(r"Actionboxed\{(.*?)\}", output, re.DOTALL)
    entity_match = _ENTITY.search(output)
    if not entity_match:
        entity_match = re.search(r"Entityboxed\{(.*?)\}", output, re.DOTALL)
    action = action_match.group(1).strip() if action_match else ""
    entity = entity_match.group(1).strip().strip('"') if entity_match else ""
    if not action:
        # Fallback: last explicit "Action N" mention near the end of the response.
        mentions = list(re.finditer(r"Action\s*([1-4])", output, re.IGNORECASE))
        if mentions:
            action = f"Action {mentions[-1].group(1)}"
    return action, entity


def _extract_tree_boxed(browser_output: str) -> dict[str, Any] | None:
    start_marker = r"\tree_boxed{"
    start_index = browser_output.find(start_marker)
    if start_index == -1:
        # tolerate missing backslash
        start_marker = "tree_boxed{"
        start_index = browser_output.find(start_marker)
        if start_index == -1:
            return None
    content_start = start_index + len(start_marker)
    json_start = browser_output.find("{", content_start)
    if json_start == -1:
        return None
    brace = 0
    json_end = -1
    for i in range(json_start, len(browser_output)):
        ch = browser_output[i]
        if ch == "{":
            brace += 1
        elif ch == "}":
            brace -= 1
            if brace == 0:
                json_end = i
                break
    if json_end == -1:
        return None
    blob = browser_output[json_start : json_end + 1]
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        # fallback: json_extract on the slice
        data = extract_json_value(blob)
    if not isinstance(data, dict):
        raise ValueError("tree_boxed payload is not an object")
    return data


def extract_tree_and_href(browser_output: str) -> tuple[dict[str, Any] | None, str | None]:
    tree = _extract_tree_boxed(browser_output)
    href: str | None = None
    href_match = _HREF.search(browser_output)
    if href_match:
        href = href_match.group(1).strip()
    else:
        raw = _HREF_DONE.search(browser_output)
        if raw:
            inner = raw.group(1).strip()
            if inner.lower() in {"done", "none", "null"}:
                href = inner
            elif 'href="' in inner:
                m = re.search(r'href="([^"]+)"', inner)
                if m:
                    href = m.group(1).strip()
    return tree, href


def parse_quality_decision(raw: str) -> tuple[str, str]:
    try:
        obj = extract_json_value(raw)
    except Exception:  # noqa: BLE001
        obj = None
    analysis = ""
    decision = ""
    if isinstance(obj, dict):
        analysis = str(obj.get("Analysis") or obj.get("analysis") or "").strip()
        decision = str(obj.get("Decision") or obj.get("decision") or "").strip()
    if not decision:
        lowered = raw.lower()
        if '"decision": "pass"' in lowered or "decision: pass" in lowered:
            decision = "Pass"
        elif '"decision": "fail"' in lowered or "decision: fail" in lowered:
            decision = "Fail"
    decision = decision.strip().capitalize()
    if decision not in {"Pass", "Fail"}:
        raise ValueError(f"Could not parse quality Decision from response: {raw[:200]}")
    return decision, analysis


def find_href_for_entity(tree: dict[str, Any], entity: str) -> str | None:
    root = tree.get("root") if isinstance(tree.get("root"), dict) else tree

    def dfs(node: dict[str, Any]) -> str | None:
        if str(node.get("entity", "")).strip() == entity:
            href = node.get("href")
            return str(href) if isinstance(href, str) and href.strip() else None
        for child in node.get("children") or []:
            if isinstance(child, dict):
                found = dfs(child)
                if found:
                    return found
        return None

    if not isinstance(root, dict):
        return None
    return dfs(root)


def normalize_tree_record(tree: dict[str, Any]) -> dict[str, Any]:
    if "root" not in tree and isinstance(tree.get("entity"), str):
        return {"root": tree}
    return tree
