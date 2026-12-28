#!/usr/bin/env python3
"""Biomed-Enriched: paragraph annotation, filtering, and upsampling."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))

from lib.config import bind_run_output_dir, load_config
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.language import detect_language
from lib.parse import parse_annotation
from lib.segment import clean_paragraph, is_textual, paragraphs_from_xml, token_count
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


def prefix_text(row: dict) -> str:
    return (
        f"[type={row['document_type']}|domain={row['domain']}|"
        f"edu={row['educational_score']}|lang={row['language']}] {row['text']}"
    )


def article_records(paragraphs: list[dict], prefix: bool = False) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for row in paragraphs:
        item = dict(row)
        if prefix:
            item["text"] = prefix_text(row)
        grouped.setdefault(row["article_id"], []).append(item)
    return [{"article_id": article_id, "paragraphs": items} for article_id, items in grouped.items()]


def upsample(records: list[dict], predicate, factor: int) -> list[dict]:
    out = []
    for record in records:
        copies = factor if predicate(record) else 1
        for i in range(copies):
            item = dict(record)
            item["copy"] = i
            out.append(item)
    return out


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
    llm = dict(
        model=config.model,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        reasoning=config.reasoning,
        print_llm_io=args.print_llm_io,
    )
    now = datetime.now(timezone.utc).isoformat()

    logger.info("=== Stage 1: Load articles ===")
    articles = load_jsonl(config.articles)
    if config.xml_articles and config.xml_articles.exists():
        xml_text = config.xml_articles.read_text(encoding="utf-8")
        for chunk in xml_text.split("</article>"):
            if "<article" not in chunk:
                continue
            article_id = "pmc-xml"
            marker = 'article-id="'
            if marker in chunk:
                article_id = chunk.split(marker, 1)[1].split('"', 1)[0]
            articles.append({"article_id": article_id, "paragraphs": paragraphs_from_xml(chunk)})
            logger.info("xml article %s paragraphs=%d", article_id, len(paragraphs_from_xml(chunk)))
    write_jsonl(run_dir / "articles.jsonl", articles)
    logger.info("articles=%d", len(articles))

    logger.info("=== Stage 2: Segment and filter paragraphs ===")
    paragraphs = []
    decisions = []
    for article in articles:
        for i, para in enumerate(article.get("paragraphs") or []):
            raw_text = str(para.get("text") or "")
            text = clean_paragraph(raw_text)
            tokens = token_count(text)
            keep = is_textual(text) and tokens >= config.min_tokens
            decisions.append(
                {
                    "article_id": article["article_id"],
                    "index": i,
                    "tokens": tokens,
                    "textual": is_textual(text),
                    "keep": keep,
                }
            )
            if keep:
                paragraphs.append(
                    {
                        "id": f"{article['article_id']}-p{i}",
                        "article_id": article["article_id"],
                        "section_title": para.get("section_title") or "",
                        "text": text,
                        "tokens": tokens,
                    }
                )
            logger.info("para %s-p%d tokens=%d keep=%s", article["article_id"], i, tokens, keep)
    write_jsonl(run_dir / "filter_decisions.jsonl", decisions)
    write_jsonl(run_dir / "paragraphs.jsonl", paragraphs)

    logger.info("=== Stage 3: Stage-1 annotation ===")
    prompt = load_text_prompt(config.project_root, "annotate")
    raw_rows = []
    annotated = []
    for row in paragraphs:
        raw = chat(client, prompt=fill(prompt, extract=row["text"]), name=f"annotate:{row['id']}", **llm)
        parsed = parse_annotation(raw)
        raw_rows.append({"id": row["id"], "raw": raw, **parsed})
        if parsed["educational_score"] is None or not parsed["domain"] or not parsed["document_type"]:
            logger.warning("parse fail %s", row["id"])
            continue
        annotated.append({**row, **parsed})
        logger.info(
            "annotate %s type=%s domain=%s edu=%s",
            row["id"],
            parsed["document_type"],
            parsed["domain"],
            parsed["educational_score"],
        )
    write_jsonl(run_dir / "annotations_raw.jsonl", raw_rows)
    write_jsonl(run_dir / "annotations.jsonl", annotated)

    logger.info("=== Stage 4: Language identification ===")
    labeled = []
    for row in annotated:
        language = detect_language(row["text"])
        labeled.append({**row, "language": language, "generated_at": now, "model": config.model})
        logger.info("lang %s %s", row["id"], language)
    write_jsonl(run_dir / "labeled_paragraphs.jsonl", labeled)

    logger.info("=== Stage 5: Corpus variants ===")
    base = article_records(labeled)
    educational_paras = [row for row in labeled if float(row["educational_score"]) >= config.edu_threshold]
    educational = article_records(educational_paras)
    clinical = upsample(
        base,
        lambda rec: sum(p["domain"] == "Clinical" for p in rec["paragraphs"]) > len(rec["paragraphs"]) / 2,
        config.upsample,
    )
    clinical_case = upsample(
        base,
        lambda rec: any(p["document_type"] == "Clinical Case" for p in rec["paragraphs"]),
        config.upsample,
    )
    french = upsample(base, lambda rec: any(p["language"] == "fr" for p in rec["paragraphs"]), config.upsample)
    prefixed = article_records(labeled, prefix=True)
    be_all_paras = educational_paras
    be_all = article_records(be_all_paras, prefix=True)
    be_all = upsample(
        be_all,
        lambda rec: (
            sum(p["domain"] == "Clinical" for p in rec["paragraphs"]) > len(rec["paragraphs"]) / 2
            or any(p["document_type"] == "Clinical Case" for p in rec["paragraphs"])
            or any(p["language"] == "fr" for p in rec["paragraphs"])
        ),
        config.upsample,
    )
    variant_dir = run_dir / "variants"
    write_jsonl(variant_dir / "be_base.jsonl", base)
    write_jsonl(variant_dir / "be_educational.jsonl", educational)
    write_jsonl(variant_dir / "be_clinical.jsonl", clinical)
    write_jsonl(variant_dir / "be_clinical_case.jsonl", clinical_case)
    write_jsonl(variant_dir / "be_french.jsonl", french)
    write_jsonl(variant_dir / "be_prefix.jsonl", prefixed)
    write_jsonl(variant_dir / "be_all.jsonl", be_all)
    logger.info(
        "variants base=%d edu=%d clinical=%d case=%d french=%d all=%d",
        len(base),
        len(educational),
        len(clinical),
        len(clinical_case),
        len(french),
        len(be_all),
    )

    logger.info("=== Stage 6: Clinical-case extract ===")
    cases = [row for row in labeled if row["document_type"] == "Clinical Case"]
    write_jsonl(run_dir / "clinical_cases.jsonl", cases)
    write_jsonl(run_dir / "final.jsonl", be_all)
    write_json(
        run_dir / "run_summary.json",
        {
            "articles": len(articles),
            "paragraphs": len(paragraphs),
            "labeled": len(labeled),
            "educational": len(educational_paras),
            "clinical_cases": len(cases),
            "be_all": len(be_all),
            "model": config.model,
        },
    )
    logger.info("done final=%d run_dir=%s", len(be_all), run_dir)
    return 0 if be_all and labeled else 1


if __name__ == "__main__":
    raise SystemExit(main())
