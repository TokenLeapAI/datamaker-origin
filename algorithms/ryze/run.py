#!/usr/bin/env python3
"""Ryze: evidence-enriched QA synthesis from biomedical papers."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))

from lib.config import bind_run_output_dir, load_config
from lib.extract import bind_evidence, layout_from_paper, markdown_table_to_html, overlap_ratio
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.parse import as_dict, as_list, extract_json
from common_lib.llm import make_client

logger = logging.getLogger(__name__)

CATEGORY_CUES = {
    "FigQA": "interpret a figure or blot using caption, OCR annotation, and referring text",
    "TableQA": "read a table with headers and numeric cells",
    "ChartQA": "read chart values and trends",
    "LitQA2": "answer a literature question grounded in the paper",
}


def setup_logging(config) -> None:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root.addHandler(console)
    file_handler = logging.FileHandler(config.run_log, "w", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root.addHandler(file_handler)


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


def repair_terminology(text: str) -> str:
    return (text or "").replace("V6OOE", "V600E").replace("V6O0E", "V600E")


def paper_signature(paper: dict) -> str:
    title = " ".join((paper.get("title") or "").lower().replace("duplicate", "").split()[:5])
    return title or (paper.get("id") or "")


def synthesize_for_element(client, config, prompts, paper, element, category, print_llm_io, tag: str, skip_questions: set[str] | None = None) -> list[dict]:
    referring = "\n".join(element.get("referring") or [])
    raw_q = chat(
        client,
        prompt=fill(
            prompts["questions"],
            title=paper.get("title") or paper["id"],
            category=category,
            cue=CATEGORY_CUES.get(category, category),
            label=element["label"],
            caption=element.get("caption") or "",
            structure=element.get("structure") or element.get("visual") or "",
            referring=referring,
        ),
        name=f"q:{tag}:{element['element_id']}",
        model=config.model,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        reasoning=config.reasoning,
        print_llm_io=print_llm_io,
    )
    try:
        questions = as_list(extract_json(raw_q))
    except Exception as exc:  # noqa: BLE001
        logger.warning("question parse fail %s: %s", element["element_id"], exc)
        questions = []
    out = []
    skip_questions = skip_questions or set()
    for idx, item in enumerate(questions, start=1):
        question = str((item or {}).get("question") or "").strip()
        qkey = " ".join(question.lower().split())
        if len(question) < 8 or qkey in skip_questions:
            continue
        if out:
            break
        raw_a = chat(
            client,
            prompt=fill(
                prompts["answer"],
                visual=element.get("visual") or "",
                caption=element.get("caption") or "",
                structure=element.get("structure") or "",
                referring=referring,
                question=question,
            ),
            name=f"a:{tag}:{element['element_id']}:{idx}",
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=print_llm_io,
        )
        try:
            answer = str(as_dict(extract_json(raw_a)).get("answer") or "").strip()
        except Exception as exc:  # noqa: BLE001
            logger.warning("answer parse fail %s: %s", element["element_id"], exc)
            answer = ""
        prompt = (
            f"<img>{element.get('visual') or ''}</img>\n"
            f"<Caption>{element.get('caption') or ''}</Caption>\n"
            f"<OCR Annotation>{element.get('structure') or ''}</OCR Annotation>\n"
            f"<Related Paragraph>{referring}</Related Paragraph>\n"
            f"<Question>{question}</Question>"
        )
        out.append(
            {
                "paper_id": paper["id"],
                "element_id": element["element_id"],
                "category": category,
                "question": question,
                "answer": answer,
                "evidence": {
                    "visual": element.get("visual") or "",
                    "caption": element.get("caption") or "",
                    "structure": element.get("structure") or "",
                    "referring": element.get("referring") or [],
                },
                "prompt": prompt,
            }
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--print-llm-io", action="store_true")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    config = bind_run_output_dir(config, run_dir)
    setup_logging(config)
    client = make_client()
    now = datetime.now(timezone.utc).isoformat()
    prompts = {
        "cleanse": load_text_prompt(config.project_root, "cleanse"),
        "questions": load_text_prompt(config.project_root, "questions"),
        "answer": load_text_prompt(config.project_root, "answer"),
    }

    logger.info("=== Stage 1: Load ===")
    papers = load_jsonl(config.documents)
    forbidden = load_jsonl(config.forbidden)
    write_jsonl(run_dir / "loaded.jsonl", papers)
    logger.info("loaded %d papers forbidden=%d", len(papers), len(forbidden))

    logger.info("=== Stage 2: Layout + Markdown ===")
    kept_papers = []
    seen_sig = set()
    layout_rows = []
    for paper in papers:
        sig = paper_signature(paper)
        if sig in seen_sig:
            logger.info("drop near-duplicate paper %s", paper["id"])
            continue
        seen_sig.add(sig)
        layout = layout_from_paper(paper)
        kept_papers.append(paper)
        layout_rows.append({"id": paper["id"], "title": paper.get("title"), "blocks": layout, "markdown": paper.get("markdown")})
        logger.info("layout %s blocks=%d", paper["id"], len(layout))
    write_jsonl(run_dir / "layout.jsonl", layout_rows)

    logger.info("=== Stage 3: Cross-reference binding ===")
    bound_rows = []
    for paper, layout_row in zip(kept_papers, layout_rows):
        elements = bind_evidence(paper, layout_row["blocks"])
        bound_rows.append({"id": paper["id"], "title": paper.get("title"), "elements": elements})
        logger.info("bound %s elements=%d", paper["id"], len(elements))
    write_jsonl(run_dir / "bound.jsonl", bound_rows)

    logger.info("=== Stage 4: Chart/table extraction ===")
    extracted_rows = []
    for row in bound_rows:
        elements = []
        for el in row["elements"]:
            item = dict(el)
            if item["kind"] == "table" and item.get("visual") and not str(item.get("structure") or "").startswith("<table"):
                item["structure"] = markdown_table_to_html(item["visual"])
            if item["kind"] == "figure" and not item.get("structure"):
                item["structure"] = item.get("visual") or item.get("caption") or ""
            elements.append(item)
        extracted_rows.append({**row, "elements": elements})
        logger.info("extracted %s elements=%d", row["id"], len(elements))
    write_jsonl(run_dir / "extracted.jsonl", extracted_rows)

    logger.info("=== Stage 5: Three-pass cleansing ===")
    cleansed_rows, dropped = [], []
    paper_by_id = {p["id"]: p for p in kept_papers}
    for row in extracted_rows:
        kept_els = []
        for el in row["elements"]:
            referring = "\n".join(el.get("referring") or [])
            raw = chat(
                client,
                prompt=fill(
                    prompts["cleanse"],
                    title=row.get("title") or row["id"],
                    label=el["label"],
                    caption=el.get("caption") or "",
                    visual=el.get("visual") or "",
                    structure=el.get("structure") or "",
                    referring=referring,
                ),
                name=f"cleanse:{el['element_id']}",
                model=config.model,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            try:
                payload = as_dict(extract_json(raw))
            except Exception as exc:  # noqa: BLE001
                logger.warning("cleanse parse fail %s: %s; keeping repaired source", el["element_id"], exc)
                payload = {"keep": True}
            if payload.get("keep") is False:
                dropped.append({"element_id": el["element_id"], "issues": payload.get("issues") or [], "raw": raw})
                logger.info("cleanse drop %s", el["element_id"])
                continue
            cleaned = dict(el)
            cleaned["caption"] = repair_terminology(str(payload.get("caption") or el.get("caption") or ""))
            cleaned["visual"] = repair_terminology(str(payload.get("visual") or el.get("visual") or ""))
            cleaned["structure"] = repair_terminology(str(payload.get("structure") or el.get("structure") or ""))
            refs = payload.get("referring") if isinstance(payload.get("referring"), list) else el.get("referring") or []
            cleaned["referring"] = [repair_terminology(str(x)) for x in refs]
            cleaned["repairs"] = payload.get("repairs") or []
            kept_els.append(cleaned)
            logger.info("cleansed %s repairs=%s", el["element_id"], cleaned["repairs"])
        cleansed_rows.append({**row, "elements": kept_els})
    write_jsonl(run_dir / "cleansed.jsonl", cleansed_rows)
    write_jsonl(run_dir / "cleanse_dropped.jsonl", dropped)

    logger.info("=== Stage 6-7: Task-aware questions and evidence-grounded answers ===")
    questions_log, qa_raw = [], []
    for row in cleansed_rows:
        paper = paper_by_id[row["id"]]
        chosen = row["elements"][: config.questions_per_paper]
        for el in chosen:
            category = "FigQA" if el["kind"] == "figure" else "TableQA"
            produced = synthesize_for_element(client, config, prompts, paper, el, category, args.print_llm_io, "main")
            questions_log.extend({"paper_id": paper["id"], "element_id": el["element_id"], "category": category, "question": q["question"]} for q in produced)
            qa_raw.extend(produced)
            logger.info("qa %s %s n=%d", paper["id"], el["element_id"], len(produced))
    write_jsonl(run_dir / "questions.jsonl", questions_log)
    write_jsonl(run_dir / "qa_raw.jsonl", qa_raw)

    logger.info("=== Stage 8: Filter, dedup, benchmark exclusion ===")
    decisions, kept_qa, seen_q = [], [], set()
    for item in qa_raw:
        reasons = []
        qkey = " ".join(item["question"].lower().split())
        if not (item.get("answer") or "").strip():
            reasons.append("empty_answer")
        if qkey in seen_q:
            reasons.append("duplicate_question")
        for hold in forbidden:
            if overlap_ratio(item["question"], hold.get("question") or "") >= 0.5:
                reasons.append("benchmark_overlap")
        evidence_blob = " ".join(
            [
                item["evidence"].get("caption") or "",
                item["evidence"].get("structure") or "",
                " ".join(item["evidence"].get("referring") or []),
            ]
        )
        if item.get("answer") and overlap_ratio(item["answer"], evidence_blob, n=3) == 0 and len(item["answer"].split()) > 6:
            reasons.append("ungrounded_answer")
        decision = {"question": item["question"], "keep": not reasons, "reasons": reasons}
        decisions.append(decision)
        if reasons:
            logger.info("drop QA reasons=%s q=%s", reasons, item["question"][:80])
            continue
        seen_q.add(qkey)
        kept_qa.append(item)
    write_jsonl(run_dir / "filter_decisions.jsonl", decisions)

    logger.info("=== Stage 9: Weakness-driven extra synthesis ===")
    augmented = []
    weak = config.weak_category
    fig_target = None
    fig_paper = None
    for row in cleansed_rows:
        for el in row["elements"]:
            if el["kind"] == "figure":
                fig_target, fig_paper = el, paper_by_id[row["id"]]
                break
        if fig_target:
            break
    if fig_target and fig_paper:
        extra = synthesize_for_element(
            client, config, prompts, fig_paper, fig_target, weak, args.print_llm_io, "weak", skip_questions=seen_q
        )
        for item in extra:
            qkey = " ".join(item["question"].lower().split())
            if qkey in seen_q or not (item.get("answer") or "").strip():
                continue
            seen_q.add(qkey)
            augmented.append(item)
            kept_qa.append(item)
        logger.info("weak category %s extra=%d", weak, len(augmented))
    write_jsonl(run_dir / "augmented_qa.jsonl", augmented)

    final_rows = []
    for idx, item in enumerate(kept_qa, start=1):
        final_rows.append({**item, "id": f"ryze-{idx}", "model": config.model, "generated_at": now})
    write_jsonl(run_dir / "final.jsonl", final_rows)
    write_json(
        run_dir / "run_summary.json",
        {
            "loaded": len(papers),
            "papers_kept": len(kept_papers),
            "elements": sum(len(r["elements"]) for r in cleansed_rows),
            "qa_raw": len(qa_raw),
            "final": len(final_rows),
            "model": config.model,
            "artifacts": [
                "loaded.jsonl",
                "layout.jsonl",
                "bound.jsonl",
                "extracted.jsonl",
                "cleansed.jsonl",
                "cleanse_dropped.jsonl",
                "questions.jsonl",
                "qa_raw.jsonl",
                "filter_decisions.jsonl",
                "augmented_qa.jsonl",
                "final.jsonl",
            ],
        },
    )
    logger.info("done final=%d run_dir=%s", len(final_rows), run_dir)
    return 0 if final_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
