from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict


TOKEN_RE = re.compile(r"[A-Za-z0-9']+")


def tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in TOKEN_RE.findall(text)]


def bow_vector(tokens: list[str]) -> Counter:
    return Counter(tokens)


def cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(a[k] * b[k] for k in a if k in b)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def build_neighbors(docs: list[dict], k: int) -> dict[str, list[dict]]:
    vecs = {row["doc_id"]: bow_vector(tokenize(row["text"])) for row in docs}
    ids = [row["doc_id"] for row in docs]
    neighbors: dict[str, list[dict]] = {}
    for src in ids:
        scored = []
        for dst in ids:
            if dst == src:
                continue
            scored.append({"doc_id": dst, "similarity": cosine(vecs[src], vecs[dst])})
        scored.sort(key=lambda item: (-item["similarity"], item["doc_id"]))
        neighbors[src] = scored[:k]
    return neighbors


def greedy_similarity_search(doc_ids: list[str], neighbors: dict[str, list[dict]], rng: random.Random) -> list[str]:
    remaining = set(doc_ids)
    order: list[str] = []
    while remaining:
        current = rng.choice(sorted(remaining))
        order.append(current)
        remaining.remove(current)
        while True:
            nxt = None
            for item in neighbors.get(current, []):
                if item["doc_id"] in remaining:
                    nxt = item["doc_id"]
                    break
            if nxt is None:
                break
            current = nxt
            order.append(current)
            remaining.remove(current)
    return order


def split_batches(order: list[str], batch_size: int) -> list[list[str]]:
    return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]


class BigramLM:
    def __init__(self, texts: list[str], add_k: float = 0.1) -> None:
        self.add_k = add_k
        self.unigram: Counter = Counter()
        self.bigram: Counter = Counter()
        self.vocab: set[str] = set()
        for text in texts:
            toks = ["<s>"] + tokenize(text) + ["</s>"]
            self.vocab.update(toks)
            self.unigram.update(toks[:-1])
            self.bigram.update(zip(toks[:-1], toks[1:]))
        self.vocab_size = max(len(self.vocab), 1)

    def perplexity(self, text: str) -> float:
        toks = ["<s>"] + tokenize(text) + ["</s>"]
        if len(toks) < 2:
            return 1e9
        log_prob = 0.0
        n = 0
        for prev, cur in zip(toks[:-1], toks[1:]):
            num = self.bigram[(prev, cur)] + self.add_k
            den = self.unigram[prev] + self.add_k * self.vocab_size
            log_prob += math.log(num / den)
            n += 1
        return math.exp(-log_prob / max(n, 1))


def sample_chunks(tokens: list[str], n_chunks: int, chunk_size: int) -> list[list[str]]:
    if not tokens:
        return [["empty"]]
    size = max(1, min(chunk_size, len(tokens)))
    starts = list(range(0, max(len(tokens) - size + 1, 1), size))
    if not starts:
        starts = [0]
    if len(starts) <= n_chunks:
        chosen = starts
    else:
        step = len(starts) / n_chunks
        chosen = [starts[min(int(i * step), len(starts) - 1)] for i in range(n_chunks)]
    return [tokens[s : s + size] or tokens[:size] for s in chosen]


def pair_ppl(lm: BigramLM, left: str, right: str, n_chunks: int, chunk_size: int) -> float:
    left_chunks = sample_chunks(tokenize(left), n_chunks, chunk_size)
    right_chunks = sample_chunks(tokenize(right), n_chunks, chunk_size)
    n = min(len(left_chunks), len(right_chunks), n_chunks)
    total = 0.0
    for i in range(n):
        concat = " ".join(left_chunks[i] + right_chunks[i])
        total += lm.perplexity(concat)
    return total / max(n, 1)


def dependency_edges(batch_docs: list[dict], lm: BigramLM, n_chunks: int, chunk_size: int) -> tuple[list[dict], list[dict]]:
    by_id = {row["doc_id"]: row["text"] for row in batch_docs}
    ids = [row["doc_id"] for row in batch_docs]
    pair_rows = []
    edges = []
    for i, di in enumerate(ids):
        for dj in ids[i + 1 :]:
            p_ij = pair_ppl(lm, by_id[di], by_id[dj], n_chunks, chunk_size)
            p_ji = pair_ppl(lm, by_id[dj], by_id[di], n_chunks, chunk_size)
            pair_rows.append({"di": di, "dj": dj, "ppl_ij": p_ij, "ppl_ji": p_ji})
            if p_ij < p_ji:
                # di should precede dj: edge dj -> di
                weight = p_ij / max(p_ji, 1e-12)
                edges.append({"src": dj, "dst": di, "weight": weight, "precede": di, "follow": dj})
            elif p_ji < p_ij:
                weight = p_ji / max(p_ij, 1e-12)
                edges.append({"src": di, "dst": dj, "weight": weight, "precede": dj, "follow": di})
            else:
                edges.append({"src": dj, "dst": di, "weight": 1.0, "precede": di, "follow": dj, "tie": True})
    return pair_rows, edges


def _find_cycle(nodes: list[str], adj: dict[str, list[str]]) -> list[str] | None:
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {n: WHITE for n in nodes}
    parent: dict[str, str | None] = {n: None for n in nodes}

    def dfs(u: str) -> list[str] | None:
        color[u] = GRAY
        for v in adj.get(u, []):
            if color[v] == WHITE:
                parent[v] = u
                found = dfs(v)
                if found:
                    return found
            elif color[v] == GRAY:
                cycle = [v, u]
                cur = u
                while cur != v and parent[cur] is not None:
                    cur = parent[cur]  # type: ignore[assignment]
                    cycle.append(cur)
                cycle.reverse()
                return cycle
        color[u] = BLACK
        return None

    for node in nodes:
        if color[node] == WHITE:
            found = dfs(node)
            if found:
                return found
    return None


def remove_cycles(nodes: list[str], edges: list[dict]) -> tuple[list[dict], list[dict]]:
    kept = [dict(edge) for edge in edges]
    removed = []
    while True:
        adj: dict[str, list[str]] = defaultdict(list)
        for edge in kept:
            adj[edge["src"]].append(edge["dst"])
        cycle = _find_cycle(nodes, adj)
        if not cycle:
            break
        cycle_pairs = set(zip(cycle, cycle[1:]))
        candidates = [edge for edge in kept if (edge["src"], edge["dst"]) in cycle_pairs]
        if not candidates:
            break
        weakest = min(candidates, key=lambda edge: (edge["weight"], edge["src"], edge["dst"]))
        kept.remove(weakest)
        removed.append(weakest)
    return kept, removed


def reorder_batch(nodes: list[str], edges: list[dict]) -> list[str]:
    out_deg = {n: 0 for n in nodes}
    incoming: dict[str, list[str]] = defaultdict(list)
    for edge in edges:
        out_deg[edge["src"]] += 1
        incoming[edge["dst"]].append(edge["src"])
    orig_otd = dict(out_deg)
    remaining = set(nodes)
    order: list[str] = []
    while remaining:
        cands = [n for n in remaining if out_deg[n] == 0]
        if not cands:
            # fallback if a cycle remains
            cands = list(remaining)
        chosen = max(cands, key=lambda n: (orig_otd[n], n))
        order.append(chosen)
        remaining.remove(chosen)
        for pred in incoming[chosen]:
            if pred in remaining:
                out_deg[pred] -= 1
    return order


def pack_contexts(order: list[str], by_id: dict[str, str], context_tokens: int, batch_id: int) -> list[dict]:
    pieces = []
    for doc_id in order:
        pieces.append((doc_id, tokenize(by_id[doc_id]), by_id[doc_id]))
    contexts = []
    buf_ids: list[str] = []
    buf_toks: list[str] = []
    buf_texts: list[str] = []
    idx = 0
    for doc_id, toks, text in pieces:
        if buf_toks and len(buf_toks) + len(toks) > context_tokens:
            contexts.append(
                {
                    "context_id": f"b{batch_id}-c{idx}",
                    "batch_id": batch_id,
                    "doc_ids": buf_ids,
                    "text": "\n\n".join(buf_texts),
                    "n_tokens": len(buf_toks),
                }
            )
            idx += 1
            buf_ids, buf_toks, buf_texts = [], [], []
        buf_ids.append(doc_id)
        buf_toks.extend(toks)
        buf_texts.append(text)
    if buf_ids:
        contexts.append(
            {
                "context_id": f"b{batch_id}-c{idx}",
                "batch_id": batch_id,
                "doc_ids": buf_ids,
                "text": "\n\n".join(buf_texts),
                "n_tokens": len(buf_toks),
            }
        )
    return contexts
