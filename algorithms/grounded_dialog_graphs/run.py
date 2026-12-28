#!/usr/bin/env python3
"""Grounded dialog graphs: filter posts, build graphs, traverse into dialogs."""

from __future__ import annotations

import argparse
import logging
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))

from lib.config import bind_run_output_dir, load_config
from lib.graph import (
    children_map,
    descendants,
    fallback_edges,
    format_edges,
    format_nodes,
    ground_background,
    keep_main_question,
    parents_map,
    percentile,
    sanitize_edges,
    top_answer,
    upstream_ids,
)
from lib.io_utils import fill, load_jsonl, load_prompt, write_json, write_jsonl
from lib.parse import (
    parse_chosen,
    parse_clarify,
    parse_edges,
    parse_keep,
    parse_statements,
    promote_main_question,
    sentence_count,
)
from common_lib.llm import make_client

logger = logging.getLogger(__name__)
DROP_TYPES = {"meta", "anecdote", "subquestion"}
SKIP_FOLLOW_RELS = {"background", "belief", "answer"}
SKIP_FOLLOW_TYPES = {"background", "belief", "question"}


def setup_logging(config) -> None:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    logger.handlers.clear()
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    logger.addHandler(console)
    file_handler = logging.FileHandler(config.run_log, "w", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    logger.addHandler(file_handler)


def chat(client, *, prompt, name, model, temperature, max_tokens, reasoning, print_llm_io) -> str:
    last = None
    for attempt in range(1, 4):
        if print_llm_io:
            logger.info("=== %s PROMPT BEGIN ===\n%s\n=== %s PROMPT END ===", name.upper(), prompt, name.upper())
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body={"reasoning": {"effort": "none"}},
                timeout=90,
            )
            raw = (resp.choices[0].message.content or "") if resp.choices else ""
        except Exception as exc:  # noqa: BLE001
            last = exc
            logger.warning("%s fail %d: %s", name, attempt, exc)
            continue
        if not isinstance(raw, str):
            raw = str(raw)
        if not raw.strip() and getattr(resp, "reasoning", None):
            raw = str(resp.reasoning)
        if print_llm_io:
            logger.info("=== %s RESPONSE BEGIN ===\n%s\n=== %s RESPONSE END ===", name.upper(), raw, name.upper())
        if raw.strip():
            return raw.strip()
        last = RuntimeError("empty response")
        logger.warning("%s empty response %d", name, attempt)
    raise RuntimeError(f"{name}: {last}")


def ask(client, config, prompt: str, name: str, print_llm_io: bool) -> str:
    return chat(
        client,
        prompt=prompt,
        name=name,
        model=config.model,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        reasoning=config.reasoning,
        print_llm_io=print_llm_io,
    )


def transcript_text(turns: list[dict]) -> str:
    return "\n".join(f"{t['speaker']}:\n{t['text']}" for t in turns)


def close_parents(chosen: list[int], parents: dict, allowed: set[int]) -> list[int]:
    selected = set(chosen)
    changed = True
    while changed:
        changed = False
        for node_id in list(selected):
            for edge in parents.get(node_id, []):
                src = edge["src"]
                if src in allowed and src not in selected:
                    selected.add(src)
                    changed = True
    ordered = [nid for nid in chosen if nid in selected]
    ordered.extend(nid for nid in selected if nid not in ordered)
    return ordered


def traverse(client, config, graph: dict, print_llm_io: bool, rng: random.Random) -> tuple[list[dict], list[dict]]:
    root = config.project_root
    nodes = {n["id"]: n for n in graph["nodes"]}
    edges = graph["edges"]
    children = children_map(edges)
    parents = parents_map(edges)
    types = {n["id"]: n["type"] for n in graph["nodes"]}
    question_id = next(n["id"] for n in graph["nodes"] if n["type"] == "question")
    answer_roots = [e["dst"] for e in children.get(question_id, []) if e["rel"].lower() == "answer"]
    if not answer_roots:
        answer_roots = [e["dst"] for e in children.get(question_id, [])][:1]
    turns: list[dict] = []
    trace: list[dict] = []
    visited: set[int] = set()
    recent: list[int] = []
    queue: list[dict] = []
    queued: set[int] = set()

    def enqueue_from(node_ids: list[int]) -> None:
        for nid in reversed(node_ids):
            for edge in children.get(nid, []):
                dst = edge["dst"]
                if dst in visited or dst in queued or dst not in nodes:
                    continue
                if types.get(dst) in SKIP_FOLLOW_TYPES or edge["rel"].lower() in SKIP_FOLLOW_RELS:
                    continue
                raw = ask(
                    client,
                    config,
                    fill(
                        load_prompt(root, "prune_edge.txt"),
                        question=nodes[question_id]["text"],
                        transcript=transcript_text(turns),
                        target=nodes[dst]["text"],
                        relation=edge["rel"],
                    ),
                    f"prune_{graph['post_id']}_{dst}",
                    print_llm_io,
                )
                keep = parse_keep(raw)
                trace.append({"event": "prune", "edge": edge, "keep": keep})
                if keep:
                    queue.append(edge)
                    queued.add(dst)

    def answer_exchange(root_answer: int) -> list[int]:
        allowed = set([root_answer] + descendants(root_answer, children))
        subtree_nodes = [nodes[i] for i in sorted(allowed) if i in nodes]
        subtree_edges = [e for e in edges if e["src"] in allowed and e["dst"] in allowed]
        raw = ask(
            client,
            config,
            fill(
                load_prompt(root, "select_answers.txt"),
                transcript=transcript_text(turns),
                nodes=format_nodes(subtree_nodes),
                edges=format_edges(subtree_edges),
            ),
            f"select_{graph['post_id']}_{root_answer}",
            print_llm_io,
        )
        try:
            chosen = parse_chosen(raw)
        except Exception:
            chosen = [root_answer]
        if root_answer not in chosen:
            chosen = [root_answer] + chosen
        chosen = [i for i in close_parents(chosen, parents, allowed) if i in allowed]
        missing_bg = []
        for nid in chosen:
            for src in upstream_ids(nid, parents, types, {"background"}):
                if src not in visited and src not in missing_bg:
                    missing_bg.append(src)
        if missing_bg:
            raw_c = ask(
                client,
                config,
                fill(
                    load_prompt(root, "clarify.txt"),
                    transcript=transcript_text(turns),
                    background="\n".join(f"- {nodes[i]['text']}" for i in missing_bg),
                ),
                f"clarify_{graph['post_id']}_{root_answer}",
                print_llm_io,
            )
            assistant, user = parse_clarify(raw_c)
            if assistant:
                turns.append({"speaker": "Assistant", "text": assistant, "node_ids": []})
            if user:
                turns.append({"speaker": "User", "text": user, "node_ids": missing_bg})
            visited.update(missing_bg)
            recent.extend(missing_bg)
        statements = "\n".join(f"- {nodes[i]['text']}" for i in chosen if i in nodes)
        answer = ask(
            client,
            config,
            fill(load_prompt(root, "write_answer.txt"), transcript=transcript_text(turns), answer_statements=statements),
            f"answer_{graph['post_id']}_{root_answer}",
            print_llm_io,
        )
        turns.append({"speaker": "Assistant", "text": answer, "node_ids": chosen})
        visited.update(chosen)
        recent.extend(chosen)
        enqueue_from(chosen)
        trace.append({"event": "answer", "root": root_answer, "chosen": chosen, "missing_background": missing_bg})
        return chosen

    bg_ids = upstream_ids(question_id, parents, types, {"background", "belief"})
    q_text = ask(
        client,
        config,
        fill(
            load_prompt(root, "write_question.txt"),
            background="\n".join(f"- {nodes[i]['text']}" for i in bg_ids) or "- (none)",
            question=nodes[question_id]["text"],
        ),
        f"question_{graph['post_id']}",
        print_llm_io,
    )
    turns.append({"speaker": "User", "text": q_text, "node_ids": bg_ids + [question_id]})
    visited.update(bg_ids + [question_id])
    recent.extend(bg_ids + [question_id])
    if not answer_roots:
        return turns, trace
    answer_exchange(answer_roots[0])

    followups = 0
    while followups < config.max_followups:
        if rng.random() < config.stop_prob:
            trace.append({"event": "stop", "reason": "geometric"})
            break
        if not queue:
            trace.append({"event": "stop", "reason": "no_edges"})
            break
        chosen_edge = queue.pop(0)
        target_id = chosen_edge["dst"]
        if target_id in visited:
            continue
        beliefs = [nodes[i] for i in upstream_ids(target_id, parents, types, {"belief"}) if i not in visited]
        follow = ask(
            client,
            config,
            fill(
                load_prompt(root, "followup.txt"),
                beliefs="\n".join(f"- {b['text']}" for b in beliefs) or "- (none)",
                target_statement=nodes[chosen_edge["src"]]["text"] if chosen_edge["src"] in nodes else "",
                question_type=chosen_edge["rel"],
                transcript=transcript_text(turns),
                next_turn=f"- {nodes[target_id]['text']}",
            ),
            f"follow_{graph['post_id']}_{target_id}",
            print_llm_io,
        )
        belief_ids = [b["id"] for b in beliefs]
        turns.append({"speaker": "User", "text": follow, "node_ids": belief_ids + [target_id]})
        visited.update(belief_ids)
        recent.extend(belief_ids)
        answer_exchange(target_id)
        followups += 1
        trace.append({"event": "followup", "edge": chosen_edge, "beliefs": belief_ids})
    return turns, trace


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--print-llm-io", action="store_true")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    bind_run_output_dir(config, run_dir)
    setup_logging(config)
    client = make_client()
    rng = random.Random(config.seed)
    root = config.project_root

    logger.info("=== Stage 1: Load and filter posts ===")
    posts = load_jsonl(config.posts)
    write_jsonl(run_dir / "loaded_posts.jsonl", posts)
    votes = [int(top_answer(p).get("votes") or 0) for p in posts]
    threshold = percentile(votes, config.vote_percentile)
    decisions, filtered = [], []
    for post in posts:
        answer = top_answer(post)
        n_sent = sentence_count(answer.get("text") or "")
        keep = int(answer.get("votes") or 0) >= threshold and n_sent >= config.min_answer_sentences
        reason = "ok" if keep else ("votes" if int(answer.get("votes") or 0) < threshold else "sentences")
        decisions.append(
            {
                "post_id": post["post_id"],
                "votes": answer.get("votes"),
                "sentences": n_sent,
                "threshold": threshold,
                "keep": keep,
                "reason": reason,
            }
        )
        logger.info(
            "filter %s votes=%s sentences=%s keep=%s reason=%s",
            post["post_id"],
            answer.get("votes"),
            n_sent,
            keep,
            reason,
        )
        if keep:
            item = dict(post)
            item["top_answer"] = answer
            filtered.append(item)
    write_jsonl(run_dir / "filter_decisions.jsonl", decisions)
    write_jsonl(run_dir / "filtered_posts.jsonl", filtered)
    logger.info("stage 1 in=%d out=%d threshold=%.2f", len(posts), len(filtered), threshold)

    logger.info("=== Stage 2: Decompose statements ===")
    raw_rows, stmt_rows = [], []
    for post in filtered:
        q_raw = ask(
            client,
            config,
            fill(load_prompt(root, "decompose_question.txt"), question=post["question"]),
            f"dq_{post['post_id']}",
            args.print_llm_io,
        )
        a_raw = ask(
            client,
            config,
            fill(load_prompt(root, "decompose_answer.txt"), question=post["question"], answer=post["top_answer"]["text"]),
            f"da_{post['post_id']}",
            args.print_llm_io,
        )
        raw_rows.append({"post_id": post["post_id"], "question_raw": q_raw, "answer_raw": a_raw})
        try:
            q_stmts = promote_main_question(parse_statements(q_raw))
        except Exception:
            q_stmts = [{"text": post["question"], "type": "question"}]
        try:
            a_stmts = parse_statements(a_raw)
        except Exception:
            a_stmts = [{"text": post["top_answer"]["text"], "type": "claim"}]
        kept_q = [s for s in q_stmts if s["type"] not in DROP_TYPES]
        kept_a = [s for s in a_stmts if s["type"] not in DROP_TYPES]
        if not any(s["type"] == "question" for s in kept_q):
            kept_q.insert(0, {"text": post["question"], "type": "question"})
        nodes = []
        for stmt in kept_q:
            nodes.append({"id": len(nodes), "text": stmt["text"], "type": stmt["type"], "origin": "question"})
        for stmt in kept_a:
            nodes.append({"id": len(nodes), "text": stmt["text"], "type": stmt["type"], "origin": "answer"})
        before = len(nodes)
        nodes = keep_main_question(nodes)
        stmt_rows.append(
            {
                "post_id": post["post_id"],
                "question_statements": q_stmts,
                "answer_statements": a_stmts,
                "nodes": nodes,
            }
        )
        logger.info(
            "decompose %s nodes=%d dropped=%d",
            post["post_id"],
            len(nodes),
            len(q_stmts) + len(a_stmts) - len(nodes),
        )
        if len(nodes) != before:
            logger.info("kept one main question for %s", post["post_id"])
    write_jsonl(run_dir / "statements_raw.jsonl", raw_rows)
    write_jsonl(run_dir / "statements.jsonl", stmt_rows)

    logger.info("=== Stage 3: Build graphs ===")
    graph_raw, graphs = [], []
    stmt_by_id = {row["post_id"]: row for row in stmt_rows}
    for post in filtered:
        nodes = stmt_by_id[post["post_id"]]["nodes"]
        core = [n for n in nodes if n["origin"] == "question" and n["type"] == "question"] + [
            n for n in nodes if n["origin"] == "answer" and n["type"] in {"claim", "question"}
        ]
        core_nodes = [{"id": i, "text": n["text"], "type": n["type"]} for i, n in enumerate(core)]
        raw = ask(
            client,
            config,
            fill(
                load_prompt(root, "build_graph.txt"),
                question=post["question"],
                answer=post["top_answer"]["text"],
                nodes=format_nodes(core_nodes),
            ),
            f"graph_{post['post_id']}",
            args.print_llm_io,
        )
        edges = parse_edges(raw)
        if not edges:
            logger.warning("graph parse failed %s; using fallback tree", post["post_id"])
            edges = fallback_edges(core_nodes)
        extras = [n for n in nodes if n["type"] in {"background", "belief"}]
        extra_nodes = []
        next_id = len(core_nodes)
        for node in extras:
            extra_nodes.append({"id": next_id, "text": node["text"], "type": node["type"]})
            next_id += 1
        raw_bg = ""
        if extra_nodes:
            raw_bg = ask(
                client,
                config,
                fill(
                    load_prompt(root, "add_background.txt"),
                    question=post["question"],
                    answer=post["top_answer"]["text"],
                    nodes=format_nodes(core_nodes + extra_nodes),
                    graph=format_edges(edges),
                    background_nodes=format_nodes([n for n in extra_nodes if n["type"] == "background"]) or "(none)",
                    belief_nodes=format_nodes([n for n in extra_nodes if n["type"] == "belief"]) or "(none)",
                ),
                f"bg_{post['post_id']}",
                args.print_llm_io,
            )
            edges = edges + parse_edges(raw_bg)
        all_nodes = core_nodes + extra_nodes
        edges = sanitize_edges(all_nodes, edges)
        edges = ground_background(all_nodes, edges)
        graph = {"post_id": post["post_id"], "nodes": all_nodes, "edges": edges}
        graph_raw.append({"post_id": post["post_id"], "graph_raw": raw, "background_raw": raw_bg})
        graphs.append(graph)
        logger.info("graph %s nodes=%d edges=%d", post["post_id"], len(graph["nodes"]), len(edges))
    write_jsonl(run_dir / "graphs_raw.jsonl", graph_raw)
    write_jsonl(run_dir / "graphs.jsonl", graphs)

    logger.info("=== Stage 4: Traverse and generate dialogs ===")
    traversals, final_rows = [], []
    now = datetime.now(timezone.utc).isoformat()
    for graph in graphs:
        turns, trace = traverse(client, config, graph, args.print_llm_io, rng)
        traversals.append({"post_id": graph["post_id"], "trace": trace, "n_turns": len(turns)})
        final_rows.append(
            {
                "post_id": graph["post_id"],
                "turns": turns,
                "graph": graph,
                "model": config.model,
                "generated_at": now,
            }
        )
        logger.info("dialog %s turns=%d", graph["post_id"], len(turns))
    write_jsonl(run_dir / "traversals.jsonl", traversals)
    write_jsonl(run_dir / "final.jsonl", final_rows)
    summary = {
        "loaded": len(posts),
        "filtered": len(filtered),
        "graphs": len(graphs),
        "final": len(final_rows),
        "vote_threshold": threshold,
        "model": config.model,
        "stop_prob": config.stop_prob,
        "max_followups": config.max_followups,
        "artifacts": [
            "loaded_posts.jsonl",
            "filter_decisions.jsonl",
            "filtered_posts.jsonl",
            "statements_raw.jsonl",
            "statements.jsonl",
            "graphs_raw.jsonl",
            "graphs.jsonl",
            "traversals.jsonl",
            "final.jsonl",
            "run_summary.json",
            "run.log",
        ],
    }
    write_json(run_dir / "run_summary.json", summary)
    logger.info("done final=%d run_dir=%s", len(final_rows), run_dir)
    return 0 if final_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
