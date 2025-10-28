#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ask.py — thin wrapper around query.py (REST-only)

Example:
  python ask.py "Why does Andrew say evolution doesn’t follow the scientific method?" ^
    --collection crucible --speaker Andrew --budget balanced

Creates:
  C:\query-projects\<collection>\<topic>\<timestamp>_<slug>.md
  C:\query-projects\<collection>\<topic>\<timestamp>_<slug>.json
and streams pretty console output from query.py.
"""

from __future__ import annotations

import os
import re
import sys
import argparse
import subprocess
from datetime import datetime
from pathlib import Path


def default_base_dir() -> Path:
    if os.name == "nt":
        return Path(r"C:\query-projects")
    return Path("./query-projects").resolve()


def slugify(text: str, max_len: int = 120) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^\w\s-]+", "", text, flags=re.UNICODE)
    text = re.sub(r"\s+", "-", text)
    text = text.strip("-")
    return text[:max_len] if max_len else text


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", help="Your natural-language question")
    ap.add_argument("--collection", required=True, help="Qdrant collection (e.g., crucible)")
    ap.add_argument("--speaker", default=None, help="Optional filter: speaker_primary")
    ap.add_argument("--episode_id", default=None, help="Optional filter: episode_id")
    ap.add_argument("--topic", default="adhoc", help="Folder under collection to group queries (default: adhoc)")

    # Budget + optional overrides
    ap.add_argument("--budget", choices=["quick", "balanced", "exhaustive"], default="balanced")
    ap.add_argument("--topk_vector", type=int, default=None)
    ap.add_argument("--rerank_keep", type=int, default=None)
    ap.add_argument("--topk_final", type=int, default=None)

    # REST-only connection knobs (match query.py defaults)
    ap.add_argument("--qdrant_url", default=os.getenv("QDRANT_URL", "http://127.0.0.1:6333"))
    ap.add_argument("--timeout", type=int, default=300)

    # Optional base directory override
    ap.add_argument("--out_root", default=str(default_base_dir()), help="Root folder for outputs")
    return ap.parse_args()


def main():
    args = parse_args()

    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    slug = slugify(args.question)
    out_dir = Path(args.out_root) / args.collection / args.topic
    out_dir.mkdir(parents=True, exist_ok=True)

    md_out = out_dir / f"{ts}_{slug}.md"
    json_out = out_dir / f"{ts}_{slug}.json"

    print("🧠  Querying collection '{}' (topic: {})".format(args.collection, args.topic))
    print("  Speaker  : {}".format(args.speaker or "—"))
    print("  Question : {}".format(args.question))
    print("  Output MD: {}".format(str(md_out)))
    print("  Output JS: {}".format(str(json_out)))
    print()

    cmd = [
        sys.executable, "-u",
        str(Path(__file__).with_name("query.py")),
        "--q", args.question,
        "--collection", args.collection,
        "--json_out", str(json_out),
        "--md_out", str(md_out),
        "--pretty",
        "--budget", args.budget,
        "--qdrant_url", args.qdrant_url,
        "--timeout", str(args.timeout),
    ]
    if args.speaker:
        cmd += ["--speaker", args.speaker]
    if args.episode_id:
        cmd += ["--episode_id", args.episode_id]
    if args.topk_vector is not None:
        cmd += ["--topk_vector", str(args.topk_vector)]
    if args.rerank_keep is not None:
        cmd += ["--rerank_keep", str(args.rerank_keep)]
    if args.topk_final is not None:
        cmd += ["--topk_final", str(args.topk_final)]

    print("Running:", " ".join(f"'{c}'" if " " in c else c for c in cmd))
    print()

    try:
        proc = subprocess.run(cmd, check=False)
        rc = proc.returncode
    except KeyboardInterrupt:
        print("\nAborted.")
        rc = 130

    if rc == 0:
        print("\n✅ Done.")
        print("Results saved:")
        print("  •", md_out)
        print("  •", json_out)
    else:
        print("\n❌ query.py exited with", rc)
        print("If you expected results, double-check:")
        print("  - Collection name")
        print("  - That the collection has points")
        print("  - Speaker filter isn’t too restrictive")


if __name__ == "__main__":
    main()
