#!/usr/bin/env python3
# mk_state_from_manifest.py
# Seed a rag_download state.json from a "Title|URL" (optionally date-prefixed) manifest.

import argparse, json, re
from pathlib import Path
from urllib.parse import urlparse

DATE_PREFIX = re.compile(r"^\s*(\d{2}|\d{4})-\d{2}-\d{2}\s*-\s*", re.I)

def parse_args():
    ap = argparse.ArgumentParser(description="Seed rag_download state from a Title|URL manifest")
    ap.add_argument("--manifest", required=True, help="Path to manifest (lines like 'YYYY-MM-DD - Title|URL' or 'Title|URL')")
    ap.add_argument("--state", help="Path to rag_download state JSON to create/update (default: <manifest>.state.json)")
    ap.add_argument("--skip-first", type=int, default=0, help="Skip the first N lines in the manifest")
    ap.add_argument("--before", help="Only import lines with date < YYYY-MM-DD (if date prefix exists)")
    ap.add_argument("--since", help="Only import lines with date >= YYYY-MM-DD (if date prefix exists)")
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

def split_manifest_line(line: str):
    """Returns (date_or_None, title, url) or (None, None, None) if invalid."""
    raw = line.strip()
    if not raw or raw.startswith("#"):
        return None, None, None

    # Strip optional leading date prefix "YYYY-MM-DD - " or "YY-MM-DD - "
    date = None
    m = DATE_PREFIX.match(raw)
    if m:
        # normalize to YYYY-MM-DD when possible (keep as-is if 2-digit year)
        date = raw[:m.end()].split("-")[0].strip()
        raw = raw[m.end():]

    if "|" not in raw:
        return None, None, None
    title, url = raw.split("|", 1)
    return date, title.strip(), url.strip()

def canonical_key_from_url(url: str) -> str:
    """
    Build a stable key from a URL by ignoring volatile query strings and
    normalizing common Rumble/Crucible variants (playlist.m3u8 vs caa.mp4).
    """
    u = urlparse(url.strip())
    host = u.netloc.lower()
    path = u.path

    # Drop trailing file variants so different fetch forms map to the same key
    # Examples:
    #   /.../playlist.m3u8    -> /.../
    #   /.../index.m3u8       -> /.../
    #   /.../manifest.m3u8    -> /.../
    #   /.../caa.mp4          -> /.../
    path = re.sub(r"/(playlist\.m3u8|index\.m3u8|manifest\.m3u8|caa\.mp4)$", "", path, flags=re.I)

    # Normalize any doubling of slashes and remove trailing slash
    path = re.sub(r"//+", "/", path).rstrip("/")

    # Build the key as host+path only (drop query + fragment)
    # Use simple source tags if you want (rumble:, crucible:, youtube:) — optional:
    if "rumble.com" in host:
        prefix = "rumble"
    elif "ar-1791.com" in host or "1791.com" in host:
        prefix = "crucible"
    elif "youtube.com" in host or "youtu.be" in host:
        prefix = "youtube"
    else:
        prefix = "url"

    return f"{prefix}:{host}{path}"

def date_from_line_head(line: str):
    # Return YYYY-MM-DD or YY-MM-DD string if present, else None
    raw = line.strip()
    m = DATE_PREFIX.match(raw)
    if not m:
        return None
    return raw[:m.end()].split(" - ", 1)[0].strip()

def main():
    a = parse_args()
    manifest = Path(a.manifest)
    if not manifest.exists():
        raise SystemExit(f"manifest not found: {manifest}")

    state_path = Path(a.state) if a.state else Path(str(manifest) + ".state.json")
    seen = load_state(state_path)
    before = len(seen)

    lines = manifest.read_text(encoding="utf-8", errors="ignore").splitlines()
    added = 0

    # Optional positional filters without editing the file
    start_idx = max(0, a.skip_first)

    for idx, line in enumerate(lines):
        if idx < start_idx:
            continue

        date_str, title, url = split_manifest_line(line)
        if not url:
            continue

        # Optional date filters if the line starts with a date
        if a.before and date_str and (date_str >= a.before):
            continue
        if a.since and date_str and (date_str < a.since):
            continue

        key = canonical_key_from_url(url)
        if key not in seen:
            seen.add(key)
            added += 1

    save_state(state_path, seen)
    after = len(seen)
    print(f"[ok] imported {added} entries -> state size: {before} -> {after}")
    print(f"[ok] state path: {state_path}")

if __name__ == "__main__":
    main()
