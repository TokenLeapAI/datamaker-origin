from __future__ import annotations

import re

_LABEL_RE = re.compile(r"\([^)]*:([A-Za-z_][A-Za-z0-9_]*)")
_REL_RE = re.compile(r"\[:([A-Za-z_][A-Za-z0-9_|]*)")
_PROP_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)")
_VAR_BIND_RE = re.compile(r"\(([A-Za-z_][A-Za-z0-9_]*)\s*:")
_REL_VAR_RE = re.compile(r"\[([A-Za-z_][A-Za-z0-9_]*)\s*:")
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")

_CYPHER_KEYWORDS = {
    "match",
    "optional",
    "where",
    "return",
    "with",
    "unwind",
    "order",
    "by",
    "limit",
    "skip",
    "create",
    "merge",
    "delete",
    "detach",
    "set",
    "remove",
    "call",
    "yield",
    "union",
    "all",
    "as",
    "and",
    "or",
    "not",
    "in",
    "is",
    "null",
    "true",
    "false",
    "case",
    "when",
    "then",
    "else",
    "end",
    "distinct",
    "count",
    "avg",
    "sum",
    "min",
    "max",
    "collect",
    "exists",
    "starts",
    "ends",
    "contains",
    "asc",
    "desc",
    "xor",
}


def _balanced(text: str, left: str, right: str) -> bool:
    depth = 0
    in_str = None
    escape = False
    for ch in text:
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in {"'", '"'}:
            in_str = ch
            continue
        if ch == left:
            depth += 1
        elif ch == right:
            depth -= 1
            if depth < 0:
                return False
    return depth == 0 and in_str is None


def syntax_ok(query: str) -> tuple[bool, str]:
    q = (query or "").strip()
    if not q:
        return False, "empty"
    if not _balanced(q, "(", ")"):
        return False, "unbalanced_parens"
    if not _balanced(q, "[", "]"):
        return False, "unbalanced_brackets"
    if not _balanced(q, "{", "}"):
        return False, "unbalanced_braces"
    upper = re.sub(r"\s+", " ", q).upper()
    if "RETURN" not in upper:
        return False, "missing_return"
    if not re.search(r"\b(MATCH|OPTIONAL MATCH|CALL|UNWIND|WITH)\b", upper):
        return False, "missing_clause"
    if re.search(r"\(\s*[A-Za-z_][A-Za-z0-9_]*\s*:[^)]*\bstatus\s*:", q):
        return False, "malformed_node_pattern"
    return True, "ok"


def _ontology_terms(ontology: str) -> set[str]:
    return {tok.lower() for tok in _IDENT_RE.findall(ontology or "")}


def alignment_ok(query: str, ontology: str) -> tuple[bool, str]:
    terms = _ontology_terms(ontology)
    if not terms:
        return False, "empty_ontology"
    labels = [m.group(1) for m in _LABEL_RE.finditer(query)]
    rels = []
    for m in _REL_RE.finditer(query):
        rels.extend(part for part in m.group(1).split("|") if part)
    props = [(m.group(1), m.group(2)) for m in _PROP_RE.finditer(query)]
    missing = []
    for label in labels:
        if label.lower() not in terms:
            missing.append(f"label:{label}")
    for rel in rels:
        if rel.lower() not in terms:
            missing.append(f"rel:{rel}")
    bound = {m.group(1) for m in _VAR_BIND_RE.finditer(query)}
    bound.update(m.group(1) for m in _REL_VAR_RE.finditer(query))
    for var, prop in props:
        if prop.lower() in _CYPHER_KEYWORDS:
            continue
        if prop.lower() not in terms:
            missing.append(f"prop:{prop}")
        if var not in bound and var.lower() not in _CYPHER_KEYWORDS:
            # allow unbound vars only if they appear as identifiers in RETURN aliases? still flag
            if var.lower() not in {v.lower() for v in bound}:
                missing.append(f"unbound:{var}")
    if missing:
        return False, ",".join(missing[:8])
    return True, "ok"
