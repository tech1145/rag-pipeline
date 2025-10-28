#!/usr/bin/env python3
# mk_state_from_archive.py
# Seed a rag_download state.json from an existing yt-dlp archive.txt

import argparse, json, re
from pathlib import Path

RE_ARCHIVE = re.compile(r'^\s*(youtube)\s+([A-Za-z0-9_-]{6,})\s*$')

def parse_args():
    ap = argparse.ArgumentParser(description="Seed rag_download state from yt-dlp archive.txt")
    ap.add_argument("--archive", required=True, help="Path to yt-dlp archive.txt")
    ap.add_argument("--state",   required=True, help="Path to rag_download state JSON to create/update")
    return ap.parse_args()

def load_state(p: Path) -> set:
    if not p.exists():
        return set()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return set(data.get("seen", []))
    except Exception:
        return set()

def save_state(p: Path, seen: set):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"seen": sorted(seen)}, indent=2), encoding="utf-8")

def main():
    a = parse_args()
    arch = Path(a.archive)
    state_path = Path(a.state)

    if not arch.exists():
        raise SystemExit(f"archive not found: {arch}")

    seen = load_state(state_path)
    before = len(seen)

    added = 0
    for line in arch.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = RE_ARCHIVE.match(line)
        if not m:
            continue
        src, vid = m.group(1), m.group(2)
        key = f"{src}:{vid}"  # e.g., youtube:JpLGXAmPEnc
        if key not in seen:
            seen.add(key)
            added += 1

    save_state(state_path, seen)
    after = len(seen)
    print(f"[ok] imported {added} entries -> state size: {before} -> {after}")
    print(f"[ok] state path: {state_path}")

if __name__ == "__main__":
    main()
