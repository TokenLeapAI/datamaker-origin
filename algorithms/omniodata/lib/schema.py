from __future__ import annotations

import re
from datetime import date

DOMAIN_KEYWORDS = {
    "healthcare": {"patient", "clinic", "diagnosis", "hospital", "drug"},
    "finance": {"invoice", "payment", "account", "ledger", "price", "order"},
    "logistics": {"shipment", "warehouse", "carrier", "route", "product"},
}


def infer_type(values: list) -> str:
    nonempty = [v for v in values if v is not None and str(v) != ""]
    if nonempty and all(re.fullmatch(r"-?\d+", str(v)) for v in nonempty):
        return "Edm.Int32"
    if nonempty and all(re.fullmatch(r"-?\d+(\.\d+)?", str(v)) for v in nonempty):
        return "Edm.Decimal"
    if nonempty and all(re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(v)) for v in nonempty):
        return "Edm.Date"
    return "Edm.String"


def classify_domain(table: dict) -> str:
    hint = str(table.get("domain_hint") or "").strip().lower()
    if hint in DOMAIN_KEYWORDS:
        return hint
    blob = " ".join(
        [table.get("table_name") or "", hint] + [str(c) for c in table.get("columns") or []]
    ).lower()
    scores = {name: sum(1 for kw in kws if kw in blob) for name, kws in DOMAIN_KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] else (hint or "enterprise")


def build_service(table: dict) -> dict:
    entity = table["table_name"]
    columns = list(table.get("columns") or [])
    rows = [dict(r) for r in table.get("rows") or []]
    key = "Id" if "Id" in columns or "id" in columns else columns[0]
    if key == "id":
        key = "Id"
        columns = ["Id" if c == "id" else c for c in columns]
        for row in rows:
            if "id" in row and "Id" not in row:
                row["Id"] = row.pop("id")
    props = []
    for col in columns:
        props.append(
            {
                "name": col,
                "type": infer_type([r.get(col) for r in rows]),
                "description": f"{col} of {entity}",
            }
        )
    for extra, typ, desc in (
        ("CreatedDate", "Edm.Date", "Record creation date"),
        ("ModifiedBy", "Edm.String", "Last modifier"),
        ("Rating", "Edm.Decimal", "Quality rating"),
    ):
        if extra not in columns:
            props.append({"name": extra, "type": typ, "description": desc})
            for i, row in enumerate(rows, start=1):
                row.setdefault(extra, "2024-01-0%d" % min(i, 9) if extra == "CreatedDate" else ("system" if extra == "ModifiedBy" else 4.5))

    categories = sorted({str(r.get("Category") or r.get("Status") or "General") for r in rows})
    cat_rows = [{"Id": i, "Name": name, "CreatedDate": "2024-01-01", "ModifiedBy": "system", "Rating": 5.0} for i, name in enumerate(categories, start=1)]
    cat_ids = {row["Name"]: row["Id"] for row in cat_rows}
    hist_rows = []
    for i, row in enumerate(rows, start=1):
        row.setdefault("CategoryId", cat_ids.get(str(row.get("Category") or row.get("Status") or "General"), 1))
        hist_rows.append(
            {
                "Id": i,
                "EntityId": row.get(key),
                "Action": "created",
                "CreatedDate": row.get("CreatedDate") or str(date(2024, 1, 1)),
                "ModifiedBy": "system",
                "Rating": 4.0,
            }
        )
    if "CategoryId" not in [p["name"] for p in props]:
        props.append({"name": "CategoryId", "type": "Edm.Int32", "description": f"Foreign key to {entity}Categories"})

    entities = {
        entity: {"key": key, "properties": props, "rows": rows},
        f"{entity}Categories": {
            "key": "Id",
            "properties": [
                {"name": "Id", "type": "Edm.Int32", "description": "Category id"},
                {"name": "Name", "type": "Edm.String", "description": "Category name"},
                {"name": "CreatedDate", "type": "Edm.Date", "description": "Record creation date"},
                {"name": "ModifiedBy", "type": "Edm.String", "description": "Last modifier"},
                {"name": "Rating", "type": "Edm.Decimal", "description": "Quality rating"},
            ],
            "rows": cat_rows,
        },
        f"{entity}History": {
            "key": "Id",
            "properties": [
                {"name": "Id", "type": "Edm.Int32", "description": "History id"},
                {"name": "EntityId", "type": infer_type([r.get(key) for r in rows]), "description": f"Related {entity} key"},
                {"name": "Action", "type": "Edm.String", "description": "Audit action"},
                {"name": "CreatedDate", "type": "Edm.Date", "description": "Record creation date"},
                {"name": "ModifiedBy", "type": "Edm.String", "description": "Last modifier"},
                {"name": "Rating", "type": "Edm.Decimal", "description": "Quality rating"},
            ],
            "rows": hist_rows,
        },
    }
    navigations = [
        {"from": entity, "name": "Category", "to": f"{entity}Categories", "cardinality": "one", "fk": "CategoryId"},
        {"from": f"{entity}Categories", "name": entity, "to": entity, "cardinality": "many", "fk": "CategoryId"},
        {"from": entity, "name": "History", "to": f"{entity}History", "cardinality": "many", "fk": "EntityId"},
        {"from": f"{entity}History", "name": entity, "to": entity, "cardinality": "one", "fk": "EntityId"},
    ]
    return {
        "id": table["id"],
        "domain": classify_domain(table),
        "context": f"{classify_domain(table)} service synthesized from {entity}",
        "entities": entities,
        "navigations": navigations,
    }


def schema_text(service: dict) -> str:
    lines = [f"Service {service['id']} domain={service['domain']}"]
    for name, ent in service["entities"].items():
        props = ", ".join(f"{p['name']}:{p['type']}" for p in ent["properties"])
        lines.append(f"Entity {name} key={ent['key']} props=[{props}]")
        for row in ent["rows"][:5]:
            lines.append(f"  sample {row}")
    for nav in service["navigations"]:
        lines.append(f"Nav {nav['from']}.{nav['name']} -> {nav['to']} ({nav['cardinality']})")
    return "\n".join(lines)
