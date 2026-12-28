from __future__ import annotations

from collections import defaultdict


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return ordered[low] * (1 - frac) + ordered[high] * frac


def top_answer(post: dict) -> dict:
    answers = list(post.get("answers") or [])
    if not answers:
        return {"text": "", "votes": 0}
    return max(answers, key=lambda row: int(row.get("votes") or 0))


def fallback_edges(nodes: list[dict]) -> list[dict]:
    question_ids = [n["id"] for n in nodes if n["type"] == "question"]
    answer_ids = [n["id"] for n in nodes if n["type"] in {"claim", "question"} and n["id"] not in question_ids]
    if not question_ids or not answer_ids:
        return []
    edges = [{"src": question_ids[0], "rel": "Answer", "dst": answer_ids[0]}]
    for prev, cur in zip(answer_ids, answer_ids[1:]):
        edges.append({"src": prev, "rel": "Level_of_Detail", "dst": cur})
    return edges


def children_map(edges: list[dict]) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = defaultdict(list)
    for edge in edges:
        out[edge["src"]].append(edge)
    return out


def parents_map(edges: list[dict]) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = defaultdict(list)
    for edge in edges:
        out[edge["dst"]].append(edge)
    return out


def upstream_ids(node_id: int, parents: dict[int, list[dict]], types: dict[int, str], wanted: set[str]) -> list[int]:
    found = []
    stack = [node_id]
    seen = set()
    while stack:
        cur = stack.pop()
        for edge in parents.get(cur, []):
            src = edge["src"]
            if src in seen:
                continue
            seen.add(src)
            if types.get(src) in wanted:
                found.append(src)
                stack.append(src)
    return found


def descendants(root: int, children: dict[int, list[dict]]) -> list[int]:
    out = []
    stack = [root]
    seen = {root}
    while stack:
        cur = stack.pop()
        for edge in children.get(cur, []):
            dst = edge["dst"]
            if dst in seen:
                continue
            seen.add(dst)
            out.append(dst)
            stack.append(dst)
    return out


def keep_main_question(nodes: list[dict]) -> list[dict]:
    """Keep one question-origin main question; drop extra asker questions as subquestions."""
    question_nodes = [n for n in nodes if n.get("origin") == "question" and str(n.get("type")).lower() == "question"]
    if len(question_nodes) <= 1:
        return nodes
    with_mark = [n for n in question_nodes if "?" in (n.get("text") or "")]
    main = (with_mark or question_nodes)[-1]
    drop_ids = {n["id"] for n in question_nodes if n["id"] != main["id"]}
    kept = [n for n in nodes if n["id"] not in drop_ids]
    for i, node in enumerate(kept):
        node["id"] = i
    return kept


def ground_background(nodes: list[dict], edges: list[dict]) -> list[dict]:
    """Attach background nodes that cannot reach the Q/A graph to the main question."""
    types = {n["id"]: str(n["type"]).lower() for n in nodes}
    question_ids = [n["id"] for n in nodes if types[n["id"]] == "question"]
    if not question_ids:
        return edges
    qid = question_ids[0]
    children = children_map(edges)

    def reaches_question(start: int) -> bool:
        stack = [start]
        seen = {start}
        while stack:
            cur = stack.pop()
            if cur == qid and cur != start:
                return True
            for edge in children.get(cur, []):
                dst = edge["dst"]
                if dst not in seen:
                    seen.add(dst)
                    stack.append(dst)
        return False

    extra = []
    existing = {(e["src"], e["dst"]) for e in edges}
    for node in nodes:
        if types[node["id"]] != "background":
            continue
        if reaches_question(node["id"]):
            continue
        if (node["id"], qid) in existing:
            continue
        extra.append({"src": node["id"], "rel": "Background", "dst": qid})
    return edges + extra


def sanitize_edges(nodes: list[dict], edges: list[dict]) -> list[dict]:
    """Keep a single rhetorical parent on answer nodes; allow many Background/Belief links."""
    ids = {n["id"] for n in nodes}
    types = {n["id"]: str(n["type"]).lower() for n in nodes}
    bg_types = {"background", "belief"}
    qa_types = {"question", "claim"}
    cleaned = []
    seen = set()
    rhetorical_parent: dict[int, int] = {}
    bg_parent: dict[int, int] = {}
    for edge in edges:
        src, dst = edge["src"], edge["dst"]
        if src not in ids or dst not in ids or src == dst:
            continue
        src_t, dst_t = types.get(src, ""), types.get(dst, "")
        rel = edge["rel"]
        if src_t in bg_types and dst_t in qa_types:
            rel = "Background" if src_t == "background" else "Belief"
        elif src_t in bg_types and dst_t in bg_types:
            if dst in bg_parent:
                continue
            bg_parent[dst] = src
        elif src_t in qa_types and dst_t in qa_types:
            if dst in rhetorical_parent:
                continue
            rhetorical_parent[dst] = src
        else:
            continue
        key = (src, rel.lower(), dst)
        if key in seen:
            continue
        seen.add(key)
        cleaned.append({"src": src, "rel": rel, "dst": dst})
    question_ids = [n["id"] for n in nodes if str(n["type"]).lower() == "question"]
    answer_ids = [
        n["id"]
        for n in nodes
        if str(n["type"]).lower() in {"claim", "question"} and n["id"] not in question_ids
    ]
    if question_ids and answer_ids:
        qid = question_ids[0]
        answer_edge = next((e for e in cleaned if e["src"] == qid and e["rel"].lower() == "answer"), None)
        if answer_edge is None:
            cleaned.insert(0, {"src": qid, "rel": "Answer", "dst": answer_ids[0]})
            rhetorical_parent[answer_ids[0]] = qid
            answer_edge = cleaned[0]
        root = answer_edge["dst"]
        for nid in answer_ids:
            if nid == root or nid in rhetorical_parent:
                continue
            cleaned.append({"src": root, "rel": "Level_of_Detail", "dst": nid})
            rhetorical_parent[nid] = root
    return cleaned


def format_nodes(nodes: list[dict]) -> str:
    return "\n".join(f"{n['id']} - {n['text']}" for n in nodes)


def format_edges(edges: list[dict]) -> str:
    return "\n".join(f"{e['src']} -- {e['rel']} --> {e['dst']}" for e in edges)
