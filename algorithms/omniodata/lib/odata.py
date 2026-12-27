from __future__ import annotations

import re
from urllib.parse import parse_qs, unquote, urlparse


def _cast(value: str):
    value = value.strip()
    if (value.startswith("'") and value.endswith("'")) or (value.startswith('"') and value.endswith('"')):
        return value[1:-1]
    if re.fullmatch(r"-?\d+", value):
        return int(value)
    if re.fullmatch(r"-?\d+\.\d+", value):
        return float(value)
    return value


def _cmp(left, op: str, right) -> bool:
    if op == "eq":
        return left == right
    if op == "ne":
        return left != right
    if op == "gt":
        return left > right
    if op == "ge":
        return left >= right
    if op == "lt":
        return left < right
    if op == "le":
        return left <= right
    raise ValueError(f"unsupported operator {op}")


def _eval_pred(row: dict, expr: str, service: dict, entity: str) -> bool:
    expr = expr.strip()
    if expr.startswith("(") and expr.endswith(")"):
        return _eval_pred(row, expr[1:-1], service, entity)
    for glue, fn in ((" or ", any), (" and ", all)):
        if glue in expr:
            return fn(_eval_pred(row, part, service, entity) for part in expr.split(glue))
    m = re.fullmatch(r"contains\((\w+),\s*'([^']*)'\)", expr)
    if m:
        return m.group(2).lower() in str(row.get(m.group(1), "")).lower()
    m = re.fullmatch(r"(\w+)/any\((\w+):\s*(.+)\)", expr)
    if m:
        nav_name, alias, inner = m.group(1), m.group(2), m.group(3)
        related = expand_nav(service, entity, row, nav_name)
        inner = inner.replace(f"{alias}/", "")
        return any(_eval_pred(child, inner, service, _nav_target(service, entity, nav_name)) for child in related)
    m = re.fullmatch(r"(\w+)\s+(eq|ne|gt|ge|lt|le)\s+(.+)", expr)
    if not m:
        raise ValueError(f"cannot parse filter: {expr}")
    prop, op, raw = m.group(1), m.group(2), m.group(3)
    if prop not in row:
        raise KeyError(f"invalid property {prop}")
    return _cmp(row.get(prop), op, _cast(raw))


def _nav_target(service: dict, entity: str, nav_name: str) -> str:
    for nav in service["navigations"]:
        if nav["from"] == entity and nav["name"] == nav_name:
            return nav["to"]
    raise KeyError(f"unauthorized navigation {entity}.{nav_name}")


def expand_nav(service: dict, entity: str, row: dict, nav_name: str) -> list[dict]:
    nav = next((n for n in service["navigations"] if n["from"] == entity and n["name"] == nav_name), None)
    if not nav:
        raise KeyError(f"unauthorized navigation {entity}.{nav_name}")
    target = service["entities"][nav["to"]]
    if nav["cardinality"] == "one":
        fk = row.get(nav["fk"])
        return [r for r in target["rows"] if r.get(target["key"]) == fk]
    src_key = row.get(service["entities"][entity]["key"])
    return [r for r in target["rows"] if r.get(nav["fk"]) == src_key]


def _apply_groupby(source_rows: list[dict], apply: str) -> list[dict] | None:
    m = re.search(r"groupby\(\((\w+)\)(?:,\s*aggregate\((.+)\))?\)", apply)
    if not m:
        return None
    key, agg = m.group(1), m.group(2) or "$count as Total"
    buckets: dict = {}
    for row in source_rows:
        buckets.setdefault(row.get(key), []).append(row)
    specs = []
    for part in [p.strip() for p in agg.split(",") if p.strip()]:
        if re.fullmatch(r"\$count as (\w+)", part):
            specs.append(("count", None, re.fullmatch(r"\$count as (\w+)", part).group(1)))
            continue
        mm = re.fullmatch(r"(\w+) with (sum|avg|min|max|count) as (\w+)", part)
        if not mm:
            return None
        specs.append((mm.group(2), mm.group(1), mm.group(3)))
    out = []
    for group_key, items in buckets.items():
        rec = {key: group_key}
        for op, prop, alias in specs:
            if op == "count":
                rec[alias] = len(items)
            else:
                vals = [float(r.get(prop) or 0) for r in items]
                rec[alias] = {"sum": sum(vals), "avg": (sum(vals) / len(vals) if vals else 0), "min": min(vals) if vals else 0, "max": max(vals) if vals else 0}[op]
        out.append(rec)
    return out


def execute(service: dict, query: str) -> dict:
    try:
        raw = (query or "").strip()
        if raw.startswith("http"):
            parsed = urlparse(raw)
            path, qs = parsed.path, parsed.query
        else:
            if "?" in raw:
                path, qs = raw.split("?", 1)
            else:
                path, qs = raw, ""
        path = unquote(path).strip()
        if not path.startswith("/"):
            path = "/" + path
        entity = path.strip("/").split("/")[0]
        if entity not in service["entities"]:
            return {"ok": False, "error": f"invalid entity set {entity}", "result": []}
        params = {k: v[0] for k, v in parse_qs(qs, keep_blank_values=True).items()}
        rows = [dict(r) for r in service["entities"][entity]["rows"]]
        if "$filter" in params:
            rows = [r for r in rows if _eval_pred(r, params["$filter"], service, entity)]
        if "$expand" in params:
            navs = [x.strip() for x in params["$expand"].split(",") if x.strip()]
            expanded = []
            for row in rows:
                item = dict(row)
                for nav in navs:
                    nav_name = nav.split("(")[0]
                    item[nav_name] = expand_nav(service, entity, row, nav_name)
                expanded.append(item)
            rows = expanded
        if "$select" in params:
            fields = [x.strip() for x in params["$select"].split(",") if x.strip()]
            missing = [f for f in fields if f not in service["entities"][entity]["rows"][0] and f not in {p["name"] for p in service["entities"][entity]["properties"]}]
            if missing:
                return {"ok": False, "error": f"invalid property {missing[0]}", "result": []}
            rows = [{k: r.get(k) for k in fields} for r in rows]
        if "$top" in params:
            rows = rows[: int(params["$top"])]
        if "$apply" in params:
            apply = params["$apply"]
            grouped = _apply_groupby(service["entities"][entity]["rows"], apply)
            if grouped is None:
                return {"ok": False, "error": f"unsupported $apply {apply}", "result": []}
            rows = grouped
        return {"ok": True, "error": "", "result": rows}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc), "result": []}


def normalize_result(result: list) -> str:
    return str(sorted((str(sorted(r.items())) for r in result)))
