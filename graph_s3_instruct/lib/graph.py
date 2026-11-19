"""Textual graph index and Explore / Choose helpers."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Triple:
    head: str
    relation: str
    tail: str

    def format(self) -> str:
        return f"({self.head}, {self.relation}, {self.tail})"

    @staticmethod
    def parse(text: str) -> Triple | None:
        raw = text.strip()
        if raw.startswith("(") and raw.endswith(")"):
            raw = raw[1:-1]
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) != 3:
            return None
        head, relation, tail = parts
        if not head or not relation or not tail:
            return None
        return Triple(head=head, relation=relation, tail=tail)


class TextualGraph:
    """Undirected adjacency over textual triples (paper Eq. 1)."""

    def __init__(self, triples: list[Triple]) -> None:
        self.triples: list[Triple] = list(triples)
        self._by_key: dict[str, Triple] = {t.format(): t for t in self.triples}
        self._by_entity: dict[str, list[Triple]] = defaultdict(list)
        for triple in self.triples:
            self._by_entity[triple.head].append(triple)
            self._by_entity[triple.tail].append(triple)

    def explore(self, entities: list[str]) -> list[Triple]:
        seen: set[str] = set()
        out: list[Triple] = []
        for entity in entities:
            for triple in self._by_entity.get(entity, []):
                key = triple.format()
                if key in seen:
                    continue
                seen.add(key)
                out.append(triple)
        return out

    def lookup(self, formatted: str) -> Triple | None:
        return self._by_key.get(formatted.strip())

    def has_entity(self, entity: str) -> bool:
        return entity in self._by_entity

    def entities(self) -> set[str]:
        return set(self._by_entity.keys())


def format_triple_list(triples: list[Triple]) -> str:
    if not triples:
        return "[]"
    return "[" + ", ".join(t.format() for t in triples) + "]"


def format_entity_list(entities: list[str]) -> str:
    if not entities:
        return "[]"
    return "[" + ", ".join(repr(e) for e in entities) + "]"
