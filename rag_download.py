#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
rag_download.py

Idempotent downloader for manifests, playlists, and single URLs.

Console style per file:
  [i/N] <title or label>
  [generic] Extracting URL: ...
  [download] Destination: ...
  [download]  28.6% of ...
  [completed] <filename> (mm:ss)

Key points
- Default audio: MP3 (yt-dlp -x)
- Single source of truth for idempotency: state JSON
  * Manifests: state key derived from each line’s URL
  * YouTube playlists: pre-expand to per-video entries (via yt-dlp --flat-playlist),
    add each video's youtube:<id> into the same state JSON (no yt-dlp archive)
  * Single URLs: tracked in state like manifests
- Library-wide state path (auto): <library>/manifests/<library>.state.json
- Quiet skip behavior with optional --list-skips / --skips-limit
- Runfile written to <library>/logs (list of basenames actually processed)
"""

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import unicodedata

# ---------- utils ----------
def log(msg: str): print(msg, flush=True)
def ensure_dir(p: Path) -> Path: p.mkdir(parents=True, exist_ok=True); return p
def sanitize_name(s: str) -> str:
    """
    Safe filename normalizer (keeps spaces). Mirrors SafeRename.ps1 behavior:
    - NFKC normalize (folds FULLWIDTH punctuation to ASCII)
    - Strip invisible/control/bidi chars
    - Map colon -> ' - ', slashes/pipes -> '-', '&' -> ' and '
    - Remove Windows-unsafe: ? * # < > "
    - Collapse repeated dots/spaces, trim
    """
    # Compatibility normalization (fold FULLWIDTH to ASCII)
    s = unicodedata.normalize("NFKC", s)

    # Replace common oddities
    s = re.sub(r"\u3000", " ", s)              # ideographic space
    s = re.sub(r"[\u30FB\u00B7]", " ", s)      # middle dots

    # Remove invisible/control/bidi nuisances
    s = re.sub(r"\uFFFD", "", s)               # replacement char
    s = re.sub(r"\uFEFF", "", s)               # BOM/ZWNBSP
    s = re.sub(r"\u00AD", "", s)               # soft hyphen
    s = re.sub(r"[\u200C\u200D]", "", s)       # ZWJ/ZWNJ
    s = re.sub(r"[\u200E\u200F]", "", s)       # LRM/RLM
    s = re.sub(r"[\u202A-\u202E]", "", s)      # bidi controls
    s = re.sub(r"[\u2066-\u2069]", "", s)      # isolates
    s = re.sub(r"[\u2000-\u200B]", " ", s)     # odd spaces -> space
    s = re.sub(r"[\u2028\u2029]", " ", s)      # line/para seps -> space

    # Tidy punctuation (preserve spaces)
    s = re.sub(r"[\u2018\u2019\u02BC]", "'", s)         # curly apostrophes
    s = re.sub(r"[\u201C\u201D]", '"', s)               # curly quotes
    s = re.sub(r"[\u2010\u2012\u2013\u2014\u2212]", "-", s)  # dashes -> hyphen

    # Mappings / removals
    s = s.replace("&", " and ")
    s = re.sub(r":", " - ", s)
    s = re.sub(r"[\\/|]", "-", s)
    s = re.sub(r'[?*#<>]', "", s)
    s = s.replace('"', "")

    # Dots & whitespace
    s = re.sub(r"\.{2,}", ".", s)
    s = re.sub(r"\.", " ", s)
    s = re.sub(r"\s{2,}", " ", s).strip()

    return s if s else "Untitled"

# ---------- state ----------
def load_state(p: Path | None) -> set[str]:
    if not p or not p.exists(): return set()
    try: return set(json.loads(p.read_text(encoding="utf-8")).get("seen", []))
    except Exception: return set()

def save_state(p: Path, seen: set[str]):
    ensure_dir(p.parent)
    p.write_text(json.dumps({"seen": sorted(seen)}, indent=2), encoding="utf-8")

# ---------- URL canonicalization ----------
_YT_HOSTS = ("youtube.com","www.youtube.com","m.youtube.com","youtu.be")
DATE_PREFIX = re.compile(r"^\s*(\d{2}|\d{4})-\d{2}-\d{2}\s*-\s*", re.I)

def canonical_key_from_url(url: str) -> str:
    u = urlparse(url.strip()); host = u.netloc.lower(); path = u.path
    # YouTube: prefer stable per-video keys when possible
    if host in _YT_HOSTS:
        vid = None
        if host == "youtu.be":
            vid = path.lstrip("/").split("/")[0] or None
        else:
            q = parse_qs(u.query); vid = (q.get("v") or [None])[0]
        return f"youtube:{vid}" if vid else f"youtube:{host}{path}"
    # Rumble/Crucible: normalize noisy tails
    path = re.sub(r"/(playlist\.m3u8|index\.m3u8|manifest\.m3u8|caa\.rec\.mp4|caa\.mp4)$","",path,flags=re.I)
    path = re.sub(r"//+","/",path).rstrip("/")
    if "rumble.com" in host: prefix="rumble"
    elif "ar-1791.com" in host or host.endswith("1791.com"): prefix="crucible"
    else: prefix="url"
    return f"{prefix}:{host}{path}"

def is_youtube(u: str) -> bool:
    host = urlparse(u).netloc.lower()
    return ("youtube.com" in host) or ("youtu.be" in host)

def is_youtube_playlist(u: str) -> bool:
    pu = urlparse(u)
    if "playlist" in pu.path.lower(): return True
    q = parse_qs(pu.query)
    return "list" in q

# ---------- manifests ----------
def parse_manifest_line(line: str):
    raw = line.strip()
    if not raw or raw.startswith("#"): return None, None, None
    date_str = None
    m = DATE_PREFIX.match(raw)
    if m:
        date_str = raw[:m.end()].split(" - ",1)[0].strip()
        raw = raw[m.end():]
    if "|" not in raw: return None, None, None
    title, url = raw.split("|",1)
    title, url = title.strip(), url.strip()
    if not url: return None, None, None
    return date_str, title, url

# ---------- yt-dlp (filtered output) ----------
def run_ytdlp_filtered(url: str,
                       output_template: str,
                       audio_format: str = "mp3",
                       no_overwrite: bool = True,
                       concurrent_fragments: int | None = None,
                       cookies_args: list[str] | None = None) -> bool:
    """
    Spawn yt-dlp and stream stdout; print selected lines.
    Progress collapses to a single in-place line (padded to max width).
    """
    base_args = [
        "-x", "--audio-format", audio_format,
        "--audio-quality", "0",
        "--no-keep-video",
        "-o", output_template, url
    ]
    if no_overwrite:
        base_args = ["--no-overwrites", "--no-post-overwrites"] + base_args
    if concurrent_fragments and concurrent_fragments > 1:
        base_args = ["-N", str(int(concurrent_fragments))] + base_args
    if cookies_args:
        base_args = cookies_args + base_args

    def spawn(cmd):
        return subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1
        )

    # try: python -m yt_dlp, else yt-dlp
    p = None
    try:
        p = spawn([sys.executable, "-m", "yt_dlp"] + base_args)
    except Exception:
        p = None
    if p is None:
        try:
            p = spawn(["yt-dlp"] + base_args)
        except FileNotFoundError:
            log("[err] yt-dlp not found. Install with: python -m pip install yt-dlp")
            return False

    assert p.stdout is not None

    pct_last_print = -1.0
    t_last_print = 0.0
    max_len = 0
    last_progress_text = ""

    def redraw(line: str):
        nonlocal max_len, last_progress_text
        s = re.sub(r"\s+", " ", line.strip())
        last_progress_text = s
        max_len = max(max_len, len(s))
        print("\r" + s + " " * (max_len - len(s)), end="", flush=True)

    def maybe_print_progress(line: str):
        nonlocal pct_last_print, t_last_print
        m = re.search(r"\[download\]\s+(\d+(?:\.\d)?)%", line)
        if not m: return False
        pct = float(m.group(1))
        now = time.time()
        if pct >= 100.0 or (pct - pct_last_print >= 1.0) or (now - t_last_print >= 2.0):
            redraw(line)
            pct_last_print = pct
            t_last_print = now
        return True

    try:
        for raw in p.stdout:
            for seg in raw.replace("\r", "\n").splitlines():
                s = seg.strip()
                if not s: continue
                if s.lower().startswith("[generic] extracting url"):
                    print(s, flush=True); continue
                if s.lower().startswith("[download] destination:"):
                    print(s, flush=True); continue
                if s.lower().startswith("[download]"):
                    if maybe_print_progress(s): continue
        ret = p.wait()
    finally:
        # redraw final progress line in place (no newline)
        if last_progress_text:
            s = last_progress_text
            pad = max(0, max_len - len(s))
            print("\r" + s + " " * pad, end="", flush=True)

    return ret == 0

# ---------- playlist prepass (YouTube -> state) ----------
def enumerate_youtube_playlist(url: str, cookies_args: list[str]) -> list[dict]:
    """
    Use yt-dlp --flat-playlist -J to get per-video entries without downloading.
    Returns: [{"id": "...", "title": "...", "upload_date": "YYYYMMDD" or ""}, ...]
    """
    import json as _json
    import subprocess as _sp

    # Correct order: interpreter + module + cookies + options + URL
    cmd = [sys.executable, "-m", "yt_dlp"]
    if cookies_args:
        cmd += cookies_args
    cmd += ["--flat-playlist", "-J", url]

    # Run yt-dlp (python -m yt_dlp), fallback to bare "yt-dlp" if needed
    try:
        p = _sp.run(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        cmd = ["yt-dlp"] + (cookies_args or []) + ["--flat-playlist", "-J", url]
        p = _sp.run(cmd, capture_output=True, text=True)

    if p.returncode != 0:
        raise RuntimeError(f"yt-dlp playlist prepass failed: {p.stderr.strip() or p.stdout.strip()}")

    data = _json.loads(p.stdout)
    entries = data.get("entries") or []
    out = []
    for e in entries:
        vid = e.get("id")
        title = (e.get("title") or "untitled").strip()
        ud = (e.get("upload_date") or "").strip()
        out.append({"id": vid, "title": title, "upload_date": ud})
    return out

# ---------- CLI ----------
def build_argparser():
    ap = argparse.ArgumentParser(description="Download audio from manifests/playlists/URLs (idempotent via state).")
    ap.add_argument("--manifest", action="append", help="Path to a manifest file (can pass multiple).")
    ap.add_argument("--url", action="append", help="Single URL or playlist URL (can pass multiple).")
    ap.add_argument("--outdir", required=True, help="Output directory for audio files.")
    ap.add_argument("--sub", help="Optional run label for logs.")
    ap.add_argument("--audio-format", default="mp3", choices=["mp3","m4a","wav","flac","opus"])
    # State
    ap.add_argument("--state", help="Path to state JSON. If omitted, auto-pick <library>/manifests/<library>.state.json.")
    ap.add_argument("--no-state", action="store_true", help="Do not read or write any state (one-off runs).")
    ap.add_argument("--reset-state", action="store_true", help="Ignore existing state for this run.")
    ap.add_argument("--skip-existing", action="store_true", help="Skip if fixed target exists (manifest/single).")
    ap.add_argument("--since", help="Only consider manifest lines with date >= YYYY-MM-DD (if lines are date-prefixed).")
    ap.add_argument("--dry-run", action="store_true", help="Plan only; write runfile but do not download.")
    # Skips listing (optional)
    ap.add_argument("--list-skips", action="store_true", help="List names of skipped items.")
    ap.add_argument("--skips-limit", type=int, default=0, help="Cap listed skips when --list-skips (0 = unlimited).")
    # Network/speed (optional)
    ap.add_argument("--concurrency", type=int, default=0, help="yt-dlp concurrent fragments for HLS (0=default).")
    # Cookies (optional but recommended for YT playlists/age-restricted)
    ap.add_argument("--cookies", help="Path to cookies.txt for yt-dlp.")
    ap.add_argument("--cookies-from-browser", help="Browser for yt-dlp cookies (edge|chrome|firefox).")
    return ap

# ---------- library inference ----------
def infer_library_root_and_name(outdir: Path):
    parts = outdir.resolve().parts
    for i in range(len(parts)-1, -1, -1):
        seg = parts[i].lower()
        if seg in ("audio","video","wav"):
            if i-1 >= 0:
                lib_root = Path(*parts[:i]); lib_name = Path(parts[i-1]).name
                return lib_root, lib_name
    return None, None

def default_state_path_for_run(outdir: Path, manifest_paths: list[Path], cli_state: str | None):
    per_manifest_state = {}
    if cli_state:
        spath = Path(cli_state)
        for m in manifest_paths: per_manifest_state[m] = spath
        return spath, per_manifest_state
    lib_root, lib_name = infer_library_root_and_name(outdir)
    if lib_root and lib_name:
        library_state = lib_root / "manifests" / f"{lib_name}.state.json"
        for m in manifest_paths: per_manifest_state[m] = library_state
        return library_state, per_manifest_state
    fallback = ensure_dir(outdir / "logs") / "rag_download.state.json"
    for m in manifest_paths: per_manifest_state[m] = fallback
    return fallback, per_manifest_state

def _finalize_downloaded_file(outdir: Path, audio_ext: str, expected_path: Path | None) -> Path | None:
    """
    Given the output directory and audio extension, find the downloaded file and
    rename it using sanitize_name(), preserving spaces. If expected_path is known
    (fixed template), use that; otherwise pick the newest file with the right ext.
    Returns the final Path, or None if not found.
    """
    try:
        if expected_path and expected_path.exists():
            src = expected_path
        else:
            # newest file with that ext in outdir
            candidates = sorted(outdir.glob(f"*.{audio_ext}"), key=lambda p: p.stat().st_mtime, reverse=True)
            src = candidates[0] if candidates else None
        if not src:
            return None

        base = sanitize_name(src.stem)
        # keep a generous length for safety
        if len(base) > 180:
            base = base[:180].rstrip(" -_.")
        dst = src.with_name(base + src.suffix)
        if dst != src:
            # collision-safe: add (2), (3)...
            i = 2
            while dst.exists():
                dst = src.with_name(f"{base} ({i}){src.suffix}")
                i += 1
            src.rename(dst)
        return dst
    except Exception:
        return None
    
# ---------- main ----------
def main():
    a = build_argparser().parse_args()

    # cookies for both prepass and download
    cookies_args: list[str] = []
    if a.cookies_from_browser:
        cookies_args += ["--cookies-from-browser", a.cookies_from_browser]
    if a.cookies:
        cookies_args += ["--cookies", a.cookies]

    outdir = ensure_dir(Path(a.outdir))
    lib_root, lib_name = infer_library_root_and_name(outdir)
    logs_dir = ensure_dir(lib_root / "logs") if lib_root else ensure_dir(outdir / "logs")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    runfile = logs_dir / f"dl_{ts}.txt"

    manifest_paths = [Path(p) for p in (a.manifest or []) if p]
    url_items = [u for u in (a.url or []) if u]

    candidates = []  # dict: key,url,title,tmpl,use_state,source
    # --- manifests (fixed names from the line) ---
    for mpath in manifest_paths:
        if not mpath.exists():
            log(f"[warn] manifest not found: {mpath}"); continue
        for line in mpath.read_text(encoding="utf-8", errors="ignore").splitlines():
            d, title, url = parse_manifest_line(line)
            if not url: continue
            if a.since and d and (d < a.since): continue
            key = canonical_key_from_url(url)
            parts = ([d] if d else []) + [title or "untitled"]
            base = sanitize_name(" - ".join(parts))
            tmpl = str((outdir / base).with_suffix("")) + ".%(ext)s"
            candidates.append({
                "key": key, "url": url, "title": title or base,
                "tmpl": tmpl, "use_state": True, "source": f"manifest:{mpath}"
            })

    # --- URLs (single or playlist) ---
    for u in url_items:
        if is_youtube_playlist(u):
            # Pre-expand playlist to per-video entries and track in state
            try:
                entries = enumerate_youtube_playlist(u, cookies_args)
            except Exception as e:
                log(f"[err] playlist prepass failed: {e}")
                continue
            for it in entries:
                vid = it.get("id"); title = it.get("title") or "untitled"
                if not vid: continue
                key = f"youtube:{vid}"

                # Console label only
                display = title

                # Let yt-dlp resolve date + fulltitle at download time
                tmpl = str(outdir / "%(upload_date>%Y-%m-%d,release_date>%Y-%m-%d,modified_date>%Y-%m-%d,epoch>%Y-%m-%d)s - %(fulltitle)s.%(ext)s")

                candidates.append({
                    "key": key,
                    "url": f"https://www.youtube.com/watch?v={vid}",
                    "title": sanitize_name(display),
                    "tmpl": tmpl,
                    "use_state": True,
                    "source": "url",
                })
        else:
            # single URL
            key = canonical_key_from_url(u)

            if is_youtube(u):
                # Same dynamic template as playlists (date + fulltitle)
                tmpl = str(outdir / "%(upload_date>%Y-%m-%d,release_date>%Y-%m-%d,modified_date>%Y-%m-%d,epoch>%Y-%m-%d)s - %(fulltitle)s.%(ext)s")
                display = "youtube item"
            else:
                # Non-YouTube: keep fixed stable name
                title_stub = key.split(":",1)[-1].rsplit("/",1)[-1] or "untitled"
                base = sanitize_name(title_stub)
                tmpl = str(outdir / f"{base}.%(ext)s")
                display = base

            candidates.append({
                "key": key, "url": u, "title": sanitize_name(display),
                "tmpl": tmpl, "use_state": True, "source": "url"
            })

    if not candidates:
        log("[done] Nothing to do (no candidates)."); return 0

    # --- state paths ---
    if a.no_state:
        per_manifest_state = {m: None for m in manifest_paths}  # type: ignore
        url_state_path = None
    else:
        url_state_path, per_manifest_state = default_state_path_for_run(outdir, manifest_paths, a.state)

    totals = {"queued":0,"skipped_state":0,"skipped_existing":0,"ok":0,"fail":0}
    skipped_names = []

    # group by state path
    groups: dict[Path|None, list] = {}
    for c in candidates:
        if isinstance(c["source"], str) and c["source"].startswith("manifest:"):
            mpath = Path(c["source"].split(":",1)[1]); spath = per_manifest_state.get(mpath)
        else:
            spath = url_state_path
        groups.setdefault(spath, []).append(c)

    # pre-count for [i/N]
    total_to_download = 0
    for state_path, items in groups.items():
        seen_probe = set() if (a.no_state or a.reset_state) else (load_state(state_path) if state_path else set())
        for c in items:
            totals["queued"] += 1
            if (state_path is not None) and (not a.reset_state) and (c["key"] in seen_probe):
                continue
            if a.skip_existing and "%(" not in c["tmpl"]:
                out_mp3 = Path(c["tmpl"].replace(".%(ext)s",".mp3"))
                if out_mp3.exists(): continue
            total_to_download += 1

    done_count = 0

    with runfile.open("w", encoding="utf-8") as rf:
        for state_path, items in groups.items():
            if state_path is not None:
                seen = set() if a.reset_state else load_state(state_path)
                log(f"[state] {state_path} (loaded {len(seen)})")
            else:
                seen = set(); log("[state] (no-state mode)")

            for c in items:
                # state skip
                if (state_path is not None) and (not a.reset_state) and (c["key"] in seen):
                    totals["skipped_state"] += 1
                    if a.list_skips and (a.skips_limit==0 or len(skipped_names)<a.skips_limit):
                        skipped_names.append(c['title'])
                    continue

                # existing file skip (only when fixed template)
                if a.skip_existing and "%(" not in c["tmpl"]:
                    out_mp3 = Path(c["tmpl"].replace(".%(ext)s",".mp3"))
                    if out_mp3.exists():
                        totals["skipped_existing"] += 1
                        if (state_path is not None):
                            seen.add(c["key"]); save_state(state_path, seen)
                        if a.list_skips and (a.skips_limit==0 or len(skipped_names)<a.skips_limit):
                            skipped_names.append(out_mp3.name)
                        rf.write(out_mp3.stem + "\n")
                        continue

                if a.dry_run:
                    done_count += 1
                    log(""); log(f"[{done_count}/{total_to_download}] (plan) {c['title']}")
                    if "%(" not in c["tmpl"]:
                        rf.write(Path(c["tmpl"].replace(".%(ext)s","")).name + "\n")
                    else:
                        rf.write(c["title"] + "\n")
                    continue

                # ---- actual download ----
                done_count += 1
                log("")  # spacer
                log(f"[{done_count}/{total_to_download}] {c['title']}")

                start = time.time()
                ok = run_ytdlp_filtered(
                    c["url"], c["tmpl"], audio_format=a.audio_format,
                    no_overwrite=True,
                    concurrent_fragments=(a.concurrency if a.concurrency>0 else None),
                    cookies_args=cookies_args
                )
                elapsed = time.time() - start
                print()  # newline after in-place progress

                mm, ss = divmod(int(elapsed), 60)
                if ok:
                    totals["ok"] += 1
                    if (state_path is not None):
                        seen.add(c["key"]); save_state(state_path, seen)

                    # Post-download filename normalization (single URL / playlist safe names)
                    expected = None
                    if "%(" not in c["tmpl"]:
                        expected = Path(c["tmpl"].replace(".%(ext)s", f".{a.audio_format}"))
                    final_path = _finalize_downloaded_file(outdir, a.audio_format, expected)

                    # Write runfile entry (prefer the final sanitized basename)
                    if final_path and final_path.exists():
                        rf.write(final_path.stem + "\n")
                    else:
                        # fallback: previous behavior
                        if "%(" not in c["tmpl"]:
                            rf.write(Path(c["tmpl"].replace(".%(ext)s","")).name + "\n")
                        else:
                            rf.write(c["title"] + "\n")

                    log(f"[completed] { (final_path.name if final_path else c['title']) } ({mm:02d}:{ss:02d})")
                else:
                    totals["fail"] += 1
                    log(f"[err] failed: {c['title']} ({mm:02d}:{ss:02d})")

    # summary
    log("-"*64)
    if a.list_skips and skipped_names:
        log(f"[skips] showing {len(skipped_names)} item(s):")
        for name in skipped_names: log(f"  - {name}")
        log("-"*64)
    log(f"[sum] queued={totals['queued']}  ok={totals['ok']}  fail={totals['fail']}  "
        f"skip_state={totals['skipped_state']}  skip_exist={totals['skipped_existing']}")
    log(f"[log] runfile: {runfile}")
    log("")
    sugg_lib = (infer_library_root_and_name(outdir)[1] or "library")
    log("Next step suggestion:")
    log(f'python .\\rag_process.py --library {sugg_lib} --collection {sugg_lib} --bases-file "{runfile}"')
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
