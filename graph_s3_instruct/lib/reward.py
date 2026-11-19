"""Rule-based stepwise rewards (paper Eq. 8)."""

from __future__ import annotations

from lib.graph import Triple
from lib.parse import VALID_ACTIONS


def is_invalid_action(
    *,
    action: str,
    objects: list[str],
    current_triples: list[Triple],
    question_entities: list[str],
    graph_entities: set[str],
) -> bool:
    """Inv(a): structural invalidity."""
    if action not in VALID_ACTIONS:
        return True
    if not objects:
        return True
    if action == "Explore Entity":
        allowed = set(question_entities) | {
            t.head for t in current_triples
        } | {t.tail for t in current_triples}
        for ent in objects:
            if ent not in graph_entities:
                return True
            if current_triples and ent not in allowed:
                return True
        return False
    if action == "Choose Relation":
        current_keys = {t.format() for t in current_triples}
        for obj in objects:
            if obj not in current_keys:
                # tolerate parse-normalized lookup
                parsed = Triple.parse(obj)
                if parsed is None or parsed.format() not in current_keys:
                    return True
        return False
    # Finish: objects are answers (free-form strings) — format checked separately
    return False


def is_format_ok(action: str, objects: list[str]) -> bool:
    """Fmt(a): JSON-level / type format correctness."""
    if action not in VALID_ACTIONS:
        return False
    if not objects:
        return False
    if action == "Choose Relation":
        return all(Triple.parse(o) is not None for o in objects)
    return True


def is_correct(
    *,
    action: str,
    objects: list[str],
    golden_action: str,
    golden_objects: list[str],
) -> bool:
    """Corr(a): exact match to golden action + object set."""
    if action != golden_action:
        return False
    return _norm_obj_set(action, objects) == _norm_obj_set(golden_action, golden_objects)


def is_partial(
    *,
    action: str,
    objects: list[str],
    golden_action: str,
    golden_objects: list[str],
) -> bool:
    """Part(a): same action type with partial object overlap."""
    if action != golden_action:
        return False
    pred = _norm_obj_set(action, objects)
    gold = _norm_obj_set(golden_action, golden_objects)
    if not pred or not gold:
        return False
    return bool(pred & gold) and pred != gold


def _norm_obj_set(action: str, objects: list[str]) -> set[str]:
    if action == "Choose Relation":
        out: set[str] = set()
        for obj in objects:
            parsed = Triple.parse(obj)
            out.add(parsed.format() if parsed else obj.strip().casefold())
        return out
    if action == "Explore Entity":
        return {o.strip() for o in objects}
    return {o.strip().casefold() for o in objects}


def stepwise_reward(
    *,
    action: str,
    objects: list[str],
    golden_action: str,
    golden_objects: list[str],
    current_triples: list[Triple],
    question_entities: list[str],
    graph_entities: set[str],
    c1: float,
    c2: float,
) -> float:
    """Eq. 8 graded reward against golden action a*_t."""
    if is_invalid_action(
        action=action,
        objects=objects,
        current_triples=current_triples,
        question_entities=question_entities,
        graph_entities=graph_entities,
    ):
        return 0.0
    if is_correct(
        action=action,
        objects=objects,
        golden_action=golden_action,
        golden_objects=golden_objects,
    ):
        return 1.0
    if is_partial(
        action=action,
        objects=objects,
        golden_action=golden_action,
        golden_objects=golden_objects,
    ):
        return float(c2)
    if is_format_ok(action, objects):
        return float(c1)
    return 0.0
