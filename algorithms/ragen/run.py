#!/usr/bin/env python3
"""RAGen: domain-specific QAC generation for RAG adaptation."""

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

from lib.cluster import kmeans_concepts
from lib.config import bind_run_output_dir, load_config
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.parse import as_list, extract_json
from lib.text import chunk_document, overlap_score, sentence_window
from common_lib.llm import make_client

logger = logging.getLogger(__name__)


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
        return raw
    raise RuntimeError(f"{name}: {last}")


def evidence_ids(contexts) -> list[str]:
    ids = []
    if isinstance(contexts, str):
        return [contexts]
    if not isinstance(contexts, list):
        return ids
    for ctx in contexts:
        if isinstance(ctx, str):
            ids.append(ctx)
            continue
        if not isinstance(ctx, dict):
            continue
        raw_vals = []
        for key, value in ctx.items():
            if "evidence" in str(key).lower():
                raw_vals.append(value)
        for raw in raw_vals:
            if isinstance(raw, str):
                ids.append(raw)
            elif isinstance(raw, list):
                ids.extend(str(item) for item in raw)
    return ids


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
    random.seed(config.seed)
    client = make_client()
    llm = dict(
        model=config.model,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        reasoning=config.reasoning,
        print_llm_io=args.print_llm_io,
    )
    now = datetime.now(timezone.utc).isoformat()

    logger.info("=== Stage 1: Chunk documents ===")
    docs = load_jsonl(config.documents)
    chunks = []
    for doc in docs:
        for idx, text in enumerate(chunk_document(str(doc.get("text") or ""), group=1)):
            chunks.append({"doc_id": doc["id"], "chunk_idx": str(idx), "text": text})
            logger.info("chunk %s-%s chars=%d", doc["id"], idx, len(text))
    write_jsonl(run_dir / "chunks.jsonl", chunks)

    logger.info("=== Stage 2: Chunk-level concepts ===")
    concept_prompt = load_text_prompt(config.project_root, "concept_extract")
    chunk_concepts = []
    for chunk in chunks:
        raw = chat(client, prompt=fill(concept_prompt, excerpt=chunk["text"]), name=f"concept:{chunk['chunk_idx']}", **llm)
        try:
            payload = as_list(extract_json(raw))
        except Exception:  # noqa: BLE001
            payload = []
        concepts = []
        for item in payload:
            if isinstance(item, dict) and item.get("concept"):
                concepts.append(str(item["concept"]).strip())
            elif isinstance(item, str):
                concepts.append(item.strip())
        chunk_concepts.append({**chunk, "concepts": concepts, "raw": payload})
        logger.info("concepts chunk=%s n=%d %s", chunk["chunk_idx"], len(concepts), concepts)
    write_jsonl(run_dir / "chunk_concepts.jsonl", chunk_concepts)

    logger.info("=== Stage 3: Document concepts ===")
    all_concepts = [concept for row in chunk_concepts for concept in row["concepts"]]
    doc_concepts = kmeans_concepts(all_concepts, config.n_clusters, seed=config.seed)
    write_json(run_dir / "doc_concepts.json", {"concepts": doc_concepts, "k": config.n_clusters})
    logger.info("doc concepts=%s", doc_concepts)

    logger.info("=== Stage 4: Evidence stems ===")
    stems = []
    for concept in doc_concepts:
        ranked = sorted(chunks, key=lambda row: (-overlap_score(concept, row["text"]), row["chunk_idx"]))
        chosen = ranked[: config.top_chunks]
        stem_chunks = []
        for chunk in chosen:
            evidences = sentence_window(chunk["text"], concept, window=config.window)
            stem_chunks.append(
                {
                    "chunk_idx": chunk["chunk_idx"],
                    "doc_id": chunk["doc_id"],
                    "evidences": evidences,
                    "evidence_id": f"EVIDENCE-{chunk['chunk_idx']}",
                }
            )
        stems.append({"concept": concept, "chunks": stem_chunks})
        logger.info("stem %s chunks=%s", concept, [c["chunk_idx"] for c in stem_chunks])
    write_jsonl(run_dir / "stems.jsonl", stems)

    def stem_evidence_text(stem: dict, prefix: str = "") -> str:
        blocks = []
        for chunk in stem["chunks"]:
            eid = f"{prefix}{chunk['evidence_id']}" if prefix else chunk["evidence_id"]
            blocks.append(eid + "\n" + "\n".join(f"* {item}" for item in chunk["evidences"]))
        return "\n".join(blocks)

    def stem_map(stem: dict, prefix: str = "") -> dict[str, str]:
        mapping = {}
        for chunk in stem["chunks"]:
            eid = f"{prefix}{chunk['evidence_id']}" if prefix else chunk["evidence_id"]
            mapping[eid] = "\n".join(chunk["evidences"])
        return mapping

    logger.info("=== Stage 5: Single-stem QA ===")
    single_prompt = load_text_prompt(config.project_root, "single_stem")
    qa_single = []
    for stem in stems[: config.max_single]:
        raw = chat(
            client,
            prompt=fill(single_prompt, concept=stem["concept"], evidences=stem_evidence_text(stem), max_single=config.max_single),
            name=f"single:{stem['concept']}",
            **llm,
        )
        try:
            items = as_list(extract_json(raw))
        except Exception:  # noqa: BLE001
            items = []
        mapping = stem_map(stem)
        kept = 0
        for item in items:
            if not isinstance(item, dict) or not item.get("question") or not item.get("answer"):
                continue
            ids = evidence_ids(item.get("contexts"))
            if ids and not all(eid in mapping for eid in ids):
                logger.info("drop single invalid evidence %s", ids)
                continue
            if not ids:
                ids = list(mapping)
            contexts = [{"type": "fully_supportive" if len(ids) == 1 else "partial_supportive", "evidence_ids": eid, "text": mapping[eid]} for eid in ids if eid in mapping]
            qa_single.append(
                {
                    "question": str(item["question"]).strip(),
                    "answer": str(item["answer"]).strip(),
                    "level": str(item.get("level") or "C2"),
                    "contexts": contexts,
                    "metadata": {"concept": stem["concept"], "doc_idx": chunks[0]["doc_id"], "ev_idxs": ids, "kind": "single"},
                }
            )
            kept += 1
            if kept >= config.max_single:
                break
        logger.info("single stem %s kept=%d", stem["concept"], kept)
    write_jsonl(run_dir / "qa_single.jsonl", qa_single)

    logger.info("=== Stage 6: Multi-stem QA ===")
    multi_prompt = load_text_prompt(config.project_root, "multi_stem")
    qa_multi = []
    if len(stems) >= 2:
        left, right = stems[0], stems[1]
        evidences = stem_evidence_text(left, "TOPIC-1-") + "\n" + stem_evidence_text(right, "TOPIC-2-")
        raw = chat(
            client,
            prompt=fill(multi_prompt, concepts=f"TOPIC-1: {left['concept']}; TOPIC-2: {right['concept']}", evidences=evidences),
            name="multi",
            **llm,
        )
        try:
            items = as_list(extract_json(raw))
        except Exception:  # noqa: BLE001
            items = []
        mapping = {**stem_map(left, "TOPIC-1-"), **stem_map(right, "TOPIC-2-")}
        for item in items[:1]:
            if not isinstance(item, dict) or not item.get("question"):
                continue
            ids = evidence_ids(item.get("contexts"))
            if not ids or not all(eid in mapping for eid in ids):
                logger.info("drop multi invalid evidence %s", ids)
                continue
            blob = (str(item.get("question") or "") + " " + str(item.get("answer") or "")).lower()
            missing = []
            for stem in (left, right):
                keys = [tok for tok in stem["concept"].lower().replace("-", " ").split() if len(tok) > 3]
                if keys and not any(tok in blob for tok in keys):
                    missing.append(stem["concept"])
            if missing:
                logger.info("drop multi unrelated concepts %s", missing)
                continue
            contexts = [{"type": "partial_supportive", "evidence_ids": eid, "text": mapping[eid]} for eid in ids]
            qa_multi.append(
                {
                    "question": str(item["question"]).strip(),
                    "answer": str(item.get("answer") or "").strip(),
                    "level": str(item.get("level") or "C4"),
                    "contexts": contexts,
                    "metadata": {
                        "concept": f"{left['concept']}+{right['concept']}",
                        "doc_idx": chunks[0]["doc_id"],
                        "ev_idxs": ids,
                        "kind": "multi",
                    },
                }
            )
        logger.info("multi kept=%d", len(qa_multi))
    write_jsonl(run_dir / "qa_multi.jsonl", qa_multi)

    logger.info("=== Stage 7: Distractor contexts ===")
    distract_prompt = load_text_prompt(config.project_root, "distractor")
    doc_ev = {}
    for stem in stems:
        doc_ev.update(stem_map(stem))
    enriched = []
    for i, qa in enumerate(qa_single + qa_multi):
        raw = chat(
            client,
            prompt=fill(distract_prompt, question=qa["question"], word_limit=config.distractor_words),
            name=f"distract:{i}",
            **llm,
        )
        contexts = list(qa["contexts"])
        contexts.append({"type": "distractive", "evidence_ids": "GenAI", "text": raw.strip()})
        used = set()
        for eid in qa["metadata"]["ev_idxs"]:
            digits = "".join(ch for ch in str(eid) if ch.isdigit())
            if digits:
                used.add(int(digits))
        candidates = []
        for eid, text in doc_ev.items():
            idx = int(eid.split("-")[-1])
            if idx not in used and (idx - 1) not in used and (idx + 1) not in used:
                candidates.append((eid, text))
        if not candidates:
            candidates = [(eid, text) for eid, text in doc_ev.items() if int(eid.split("-")[-1]) not in used]
        for eid, text in candidates[:1]:
            contexts.append({"type": "irrelevant", "evidence_ids": eid, "text": text})
        row = dict(qa)
        row["contexts"] = contexts
        enriched.append(row)
        logger.info("contexts q=%d n=%d", i, len(contexts))
    write_jsonl(run_dir / "qa_with_contexts.jsonl", enriched)

    logger.info("=== Stage 8: Split ===")
    final_rows = []
    eval_rows = []
    for i, qa in enumerate(enriched):
        row = {
            "id": f"ragen-{i+1}",
            "question": qa["question"],
            "answer": qa["answer"],
            "level": qa["level"],
            "contexts": qa["contexts"],
            "metadata": qa["metadata"],
            "model": config.model,
            "generated_at": now,
        }
        if i == len(enriched) - 1 and len(enriched) > 1:
            row["split"] = "eval"
            eval_rows.append(row)
        else:
            row["split"] = "train"
            final_rows.append(row)
    write_jsonl(run_dir / "eval.jsonl", eval_rows)
    write_jsonl(run_dir / "final.jsonl", final_rows + eval_rows)
    write_json(
        run_dir / "run_summary.json",
        {
            "chunks": len(chunks),
            "doc_concepts": doc_concepts,
            "stems": len(stems),
            "single": len(qa_single),
            "multi": len(qa_multi),
            "final": len(final_rows) + len(eval_rows),
            "model": config.model,
        },
    )
    logger.info("done final=%d run_dir=%s", len(final_rows) + len(eval_rows), run_dir)
    return 0 if (final_rows or eval_rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
