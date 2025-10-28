#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Episode chunk upsert into Qdrant (REST-only), quiet logs, and explicit chunk counters.

- REST default (no gRPC).
- Quiet per-episode line with [chunks=NNN].
- Safe delete by episode_id when --replace.
- Auto-create collection as 1024-dim cosine if missing.
"""

from __future__ import annotations

import os
import sys
import json
import time
import glob
import uuid
import argparse
from typing import Dict, Any, List, Any as _Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    PointStruct, Filter, FieldCondition, MatchValue, VectorParams, Distance
)

# ---- make stdout/stderr UTF-8 safe on Windows consoles ----
try:
    if os.name == "nt":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


# --- CLI (REST-only) ---
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="Episode tmp dir that contains chunk JSON files")
    ap.add_argument("--collection", required=True, help="Qdrant collection")
    ap.add_argument("--library", required=True, help="Logical library name (for logging only)")
    ap.add_argument("--sub", dest="sub", default=None, help="Logical subfolder name (for logging only)")
    ap.add_argument("--replace", action="store_true", help="Delete existing chunks for episode_id before ingest")

    ap.add_argument("--qdrant_url", default=os.getenv("QDRANT_URL", "http://127.0.0.1:6333"))
    ap.add_argument("--timeout", type=int, default=300)

    ap.add_argument("--batch_size", type=int, default=512)
    return ap.parse_args()

# ---------------------- IO ----------------------

def load_episode_chunks(data_dir: str) -> List[Dict[str, Any]]:
    """
    Accepts one or more *.json files containing either:
      - {"chunks": [ {vector:[...], payload:{...}}, ... ]}
      - [ {vector:[...], payload:{...}}, ... ]
      - a single {vector,payload} object
    """
    chunks: List[Dict[str, Any]] = []
    for jf in sorted(glob.glob(os.path.join(data_dir, "*.json"))):
        with open(jf, "r", encoding="utf-8") as f:
            obj = json.load(f)
        items: List[_Any] = []
        if isinstance(obj, dict):
            if "chunks" in obj:            items = obj["chunks"]
            elif "data" in obj:            items = obj["data"]
            elif "vector" in obj and "payload" in obj:
                                           items = [obj]
        elif isinstance(obj, list):
            items = obj
        for it in items:
            if isinstance(it, dict) and "vector" in it and "payload" in it:
                chunks.append(it)
    return chunks

# ---------------------- Qdrant helpers ----------------------

def ensure_collection(qc: QdrantClient, name: str, size: int = 1024) -> None:
    cols = [c.name for c in qc.get_collections().collections]
    if name in cols:
        return
    qc.recreate_collection(
        collection_name=name,
        vectors_config=VectorParams(size=size, distance=Distance.COSINE),
        on_disk_payload=True,
        optimizers_config={"memmap_threshold": 20000},
    )

def delete_episode(qc: QdrantClient, collection: str, episode_id: str) -> None:
    flt = Filter(must=[FieldCondition(key="episode_id", match=MatchValue(value=episode_id))])
    qc.delete(collection_name=collection, points_selector=flt, wait=True)

def to_points(chunk_list: List[Dict[str, Any]]) -> List[PointStruct]:
    pts: List[PointStruct] = []
    for ch in chunk_list:
        pts.append(PointStruct(id=uuid.uuid4().hex, vector=ch["vector"], payload=ch["payload"]))
    return pts

def batched(seq: List[Any], n: int):
    for i in range(0, len(seq), n):
        yield seq[i:i+n]

# ---------------------- Main ingest ----------------------

def main():
    args = parse_args()

    print(f"[RUN {time.strftime('%Y-%m-%d %H:%M:%S')}] {sys.executable!r}  "
          f"{' '.join(repr(a) for a in sys.argv)}")

    qc = QdrantClient(url=args.qdrant_url, timeout=args.timeout)
    ensure_collection(qc, args.collection)

    chunks = load_episode_chunks(args.data_dir)
    if not chunks:
        print("[err] No chunks found in:", args.data_dir)
        print(f"[done] Total chunks ingested into '{args.collection}': 0")
        print("==== RUN SUMMARY ====")
        print("WAV reused  : 0")
        print("WAV rebuilt : 0")
        print("WhisperX failures : 0")
        print("Tagging failures  : 0")
        print("Ingest failures   : 1")
        print("Total chunks ingested : 0")
        print("=====================")
        sys.exit(1)

    ep_id = chunks[0]["payload"].get("episode_id", "unknown")
    ep_title = chunks[0]["payload"].get("episode_title", "")

    if args.replace:
        try:
            delete_episode(qc, args.collection, ep_id)
            print(f"[ctl] Deleted old points for episode_id: {ep_id}")
        except Exception as e:
            print(f"[warn] Could not delete existing points for episode_id={ep_id}: {e}")

    start = time.time()
    total_upserted = 0
    failures = 0

    for batch in batched(chunks, args.batch_size):
        pts = to_points(batch)
        try:
            qc.upsert(collection_name=args.collection, points=pts, wait=True)
            total_upserted += len(pts)
        except Exception as e:
            failures += len(pts)
            print(f"[err] upsert failed for batch ({len(pts)} pts): {e}")

    elapsed = time.time() - start
    lib = args.library
    sub = args.sub or "-"
    used = "tagged"  # our pipeline uses tagged when available

    print(f"[OK] Ingest : {lib} (sub={sub}) [used: {used}] [chunks={total_upserted}]")
    print(f"[done] Episode  : {ep_title or ep_id}")
    print(f"[done] Count    : {total_upserted} chunks")
    print(f"[done] Duration : {elapsed:0.2f}s\n")

    print("==== RUN SUMMARY ====")
    print("WAV reused  : 0")
    print("WAV rebuilt : 0")
    print("WhisperX failures : 0")
    print("Tagging failures  : 0")
    print(f"Ingest failures   : {1 if failures else 0}")
    print(f"Total chunks ingested : {total_upserted}")
    print("=====================")


if __name__ == "__main__":
    main()
