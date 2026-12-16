#!/usr/bin/env python3
"""Download wiki18 JSONL (cached), sample 100k docs, and build a dense GTE+FAISS index."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent.parent
_SCRIPTS = Path(__file__).resolve().parent

DEFAULT_REPO = "Shenzy2/HopWeaver_Data"
DEFAULT_FILE = "wiki18_fulldoc_trimmed_4096.jsonl"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-doc-chars", type=int, default=200)
    parser.add_argument(
        "--method",
        choices=("reservoir", "first"),
        default="first",
        help=(
            "first = stop after N eligible docs (fast stream); "
            "reservoir = uniform over full wiki18 file (needs full ~10GB scan/download)"
        ),
    )
    parser.add_argument(
        "--embedding-model",
        default="Alibaba-NLP/gte-multilingual-base",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Reuse existing local raw JSONL if present",
    )
    parser.add_argument(
        "--skip-sample",
        action="store_true",
        help="Reuse existing wiki18_100k.jsonl",
    )
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="Skip FAISS embedding/index build",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter used for child scripts",
    )
    args = parser.parse_args()

    raw_dir = _PROJECT / "io_data" / "input_data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / DEFAULT_FILE
    out_corpus = _PROJECT / "io_data" / "input_data" / "wiki18_100k.jsonl"
    out_index = _PROJECT / "io_data" / "input_data" / "wiki18_100k.faiss"
    out_ids = _PROJECT / "io_data" / "input_data" / "wiki18_100k.ids.jsonl"
    out_emb = _PROJECT / "io_data" / "input_data" / "wiki18_100k.npy"

    hf_url = (
        f"https://huggingface.co/datasets/{DEFAULT_REPO}/resolve/main/{DEFAULT_FILE}"
    )
    sample_source = hf_url

    if not args.skip_download:
        if raw_path.exists() and raw_path.stat().st_size > 1_000_000_000:
            print(f"Reusing cached raw corpus: {raw_path}")
            sample_source = str(raw_path)
        elif args.method == "reservoir":
            print(f"Downloading {DEFAULT_REPO}/{DEFAULT_FILE} via huggingface_hub ...")
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id=DEFAULT_REPO,
                filename=DEFAULT_FILE,
                repo_type="dataset",
                local_dir=str(raw_dir),
            )
            downloaded_path = Path(downloaded)
            if downloaded_path.resolve() != raw_path.resolve() and not raw_path.exists():
                raw_path.symlink_to(downloaded_path)
            print(f"Raw corpus ready: {raw_path} ({raw_path.stat().st_size} bytes)")
            sample_source = str(raw_path)
        else:
            print(
                "Skipping full ~10GB download; streaming sample from HF URL "
                f"({args.method})"
            )
            sample_source = hf_url
    elif raw_path.exists():
        sample_source = str(raw_path)
    elif args.method == "reservoir":
        print(
            f"Missing raw corpus for reservoir sampling: {raw_path}",
            file=sys.stderr,
        )
        return 1

    if not args.skip_sample:
        cmd = [
            args.python,
            str(_SCRIPTS / "sample_wiki_corpus.py"),
            "--source",
            sample_source,
            "--output",
            str(out_corpus),
            "--sample-size",
            str(args.sample_size),
            "--seed",
            str(args.seed),
            "--min-doc-chars",
            str(args.min_doc_chars),
            "--method",
            args.method,
        ]
        print("Running:", " ".join(cmd))
        subprocess.check_call(cmd)
    elif not out_corpus.exists():
        print(f"Missing sampled corpus: {out_corpus}", file=sys.stderr)
        return 1

    if not args.skip_index:
        cmd = [
            args.python,
            str(_SCRIPTS / "build_dense_index.py"),
            "--corpus",
            str(out_corpus),
            "--output-index",
            str(out_index),
            "--output-ids",
            str(out_ids),
            "--output-embeddings",
            str(out_emb),
            "--embedding-model",
            args.embedding_model,
            "--batch-size",
            str(args.batch_size),
            "--device",
            args.device,
        ]
        print("Running:", " ".join(cmd))
        subprocess.check_call(cmd)

    print("Prepare complete.")
    print(f"  corpus:     {out_corpus}")
    print(f"  faiss:      {out_index}")
    print(f"  ids:        {out_ids}")
    print(f"  embeddings: {out_emb}")
    print(
        "Next: "
        f"{args.python} run.py --config io_data/config/wiki100k.yaml"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
