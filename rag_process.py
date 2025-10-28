#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
rag_process.py — WhisperX (transcribe+diarize) → optional speaker tagging → Markdown → optional ingest (Qdrant).

Key features:
- REST-only pipeline; forwards --qdrant_url/--timeout to ingest.py
- Builds vector chunks from WhisperX JSON (using embed.embed_query) before ingest
- Deletes the WAV after use to save disk space
- Transcription freshness based on a marker vs MP3 mtime (deleting WAV won’t force re-transcribe)
- Per-episode chunk counts in terminal output
- Summary footer includes total chunks ingested
"""

from __future__ import annotations
import argparse, json, os, shlex, subprocess, sys, time, shutil
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from embed import embed_query  # >>> vectorizer

ROOT_DEFAULT = r"C:\transcript-projects"
WHISPERX_BIN = "whisperx"
WX_MODEL     = "large-v3"
WX_LANG      = "en"
WX_COMPUTE   = "float16"
WX_ALIGN     = "WAV2VEC2_ASR_LARGE_LV60K_960H"
WX_VAD_ON    = 0.5
WX_VAD_OFF   = 0.4

TAGGER_PY_DEFAULT = str((Path(__file__).parent / "tag_speakers.py").resolve())
QUIET_STATUS_INTERVAL_SEC = 10

@dataclass
class Stats:
    wav_used: list[str] = field(default_factory=list)
    wav_rebuilt: list[str] = field(default_factory=list)
    wx_failed: list[str] = field(default_factory=list)
    tag_failed: list[str] = field(default_factory=list)
    ingest_failed: list[str] = field(default_factory=list)
    total_chunks: int = 0   # <<< NEW

def ts() -> str: return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def ensure_dir(p: Path) -> None: p.mkdir(parents=True, exist_ok=True)

def write_marker(marker_path: Path, payload: dict) -> None:
    try:
        marker_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except Exception as e:
        print(f"[warn] failed to write marker {marker_path}: {e}")

def _fmt_elapsed(start: float) -> str:
    secs = int(time.time() - start); h, r = divmod(secs, 3600); m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def _progress(i: int, n: int) -> str: return f"[{i:02d}/{n:02d}]"

def _status_line(progress: str, base: str, stage: str, attempt: int, max_attempt: int, device: str, start_t: float) -> str:
    left = f"{progress} {base} ({stage})"
    right = f"running, attempt {attempt}/{max_attempt}, device={device}"
    return f"[PROCESS] {left:<46} | {right:<35} {_fmt_elapsed(start_t)}"

def run_cmd(cmd: List[str], log_path: Path, progress: str, base: str, stage: str,
            attempt: int, max_attempt: int, device: str, dry: bool=False, extra_env: Optional[dict]=None) -> int:
    pretty = " ".join(shlex.quote(c) for c in cmd); start_t = time.time()
    if dry:
        with log_path.open("a", encoding="utf-8") as lf: lf.write(f"[DRY {ts()}] {pretty}\n")
        return 0
    with log_path.open("a", encoding="utf-8") as lf: lf.write(f"[RUN {ts()}] {pretty}\n")
    env = os.environ.copy()
    if extra_env: env.update(extra_env)
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", env=env,
    )
    assert proc.stdout is not None
    last = 0.0
    while True:
        line = proc.stdout.readline()
        if not line and proc.poll() is not None: break
        if line:
            with log_path.open("a", encoding="utf-8") as lf: lf.write(line)
        now = time.time()
        if now - last >= QUIET_STATUS_INTERVAL_SEC:
            print(_status_line(progress, base, stage, attempt, max_attempt, device, start_t), end="\r", flush=True)
            last = now
    rc = proc.wait(); print()
    return rc

def whisperx_json_to_md(json_file: Path, md_file: Path, source_url: Optional[str]=None) -> None:
    data = json.loads(json_file.read_text(encoding="utf-8")); segs = data.get("segments", [])
    title = json_file.stem; out = [f"# {title}"]
    if source_url: out += ["", f"*Source:* {source_url}"]
    for s in segs:
        text = (s.get("text") or "").strip()
        if not text: continue
        spk = s.get("name") or s.get("speaker") or "UNKNOWN"
        start = float(s.get("start") or 0.0)
        h = int(start // 3600); m = int((start % 3600) // 60); sec = start - (h*3600 + m*60)
        ts_label = f"{h:02d}:{m:02d}:{sec:06.3f}"
        out += ["", f"[{ts_label}] **{spk}** — {text}"]
    ensure_dir(md_file.parent); md_file.write_text("\n".join(out) + "\n", encoding="utf-8")

def derive_roots(root: Path, library: str, sub: Optional[str]) -> Tuple[Path, Path]:
    audio_root = root / library / "audio"; transcripts_root = root / library / "transcripts"
    if sub: audio_root = audio_root / sub; transcripts_root = transcripts_root / sub
    return audio_root, transcripts_root

def list_basenames_from_runfile(runfile: Path) -> List[str]:
    return [ln.strip() for ln in runfile.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]

def find_new_basenames(audio_root: Path, transcripts_root: Path, force: bool=False) -> List[str]:
    basenames = []
    for mp3 in audio_root.rglob("*.mp3"):
        base = mp3.stem
        trans_marker = transcripts_root / "json" / f"{base}.json.__done_transcribe"
        ingest_marker1 = transcripts_root / "json" / f"{base}.json.__done_ingest"
        ingest_marker2 = transcripts_root / "json_tagged" / f"{base}.json.__done_ingest"
        if force or (not trans_marker.exists() or not (ingest_marker1.exists() or ingest_marker2.exists())):
            basenames.append(base)
    return sorted(basenames)

def choose_json_for_downstream(transcripts_root: Path, base: str, prefer_tagged: bool=True) -> Path:
    tagged = transcripts_root / "json_tagged" / f"{base}.json"; raw = transcripts_root / "json" / f"{base}.json"
    return tagged if (prefer_tagged and tagged.exists()) else raw

def cuda_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"

def build_whisperx_cmd(audio_path: Path, out_json_dir: Path, args, device: str) -> List[str]:
    cmd = [
        args.whisperx, str(audio_path),
        "--model", args.wx_model, "--language", args.wx_lang, "--compute_type", args.wx_compute,
        "--output_dir", str(out_json_dir), "--output_format", "json",
        "--vad_onset", str(args.wx_vad_onset), "--vad_offset", str(args.wx_vad_offset),
        "--align_model", args.wx_align, "--diarize", "--device", device
    ]
    if args.hf_token: cmd += ["--hf_token", args.hf_token]
    return cmd

# -------- ffprobe & WAV creation --------
def probe_duration_seconds(path: Path) -> float | None:
    try:
        cmd = ["ffprobe", "-v", "error", "-select_streams", "a:0",
               "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)]
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        return float(out.strip())
    except Exception:
        return None

def ensure_clean_wav(audio_root: Path, base: str, log_path: Path,
                     progress: str, device: str, dry: bool=False) -> tuple[Path, bool]:
    mp3 = audio_root / f"{base}.mp3"
    wav = audio_root / f"{base}.wav"
    tmp = audio_root / f"{base}.tmp.wav"

    if not mp3.exists() and not wav.exists():
        raise FileNotFoundError(f"No audio found for base '{base}'")

    def _wav_is_sane() -> bool:
        if not wav.exists(): return False
        mp3_dur = probe_duration_seconds(mp3) if mp3.exists() else None
        wav_dur = probe_duration_seconds(wav)
        if wav_dur is None: return False
        if mp3_dur is not None:
            return wav_dur >= 0.98 * mp3_dur
        return True

    if _wav_is_sane():
        print(f"[use] WAV fresh: {wav.name}")
        return wav, False

    if mp3.exists():
        if wav.exists(): print(f"[pre] Rebuilding WAV: {wav.name}")
        else:            print(f"[pre] Creating WAV: {wav.name}")
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
               "-i", str(mp3), "-map", "a:0?", "-vn", "-sn", "-dn",
               "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(tmp)]
        rc = run_cmd(cmd, log_path, progress, base, "pre", 1, 1, device, dry=dry)
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed to create WAV for {base} (rc={rc})")

        ok = True
        wav_dur = probe_duration_seconds(tmp); mp3_dur = probe_duration_seconds(mp3)
        if wav_dur is None or (mp3_dur is not None and wav_dur < 0.98 * mp3_dur): ok = False
        if ok:
            try:
                if wav.exists(): os.remove(wav)
                shutil.move(str(tmp), str(wav))
            finally:
                if tmp.exists():
                    try: os.remove(tmp)
                    except Exception: pass
            print(f"[OK] WAV       : {wav}")
            return wav, True
        else:
            if tmp.exists():
                try: os.remove(tmp)
                except Exception: pass
            raise RuntimeError(f"WAV sanity check failed for {base}")

    if wav.exists():
        print(f"[use] WAV exists: {wav.name}")
        return wav, False

    raise FileNotFoundError(f"Cannot create WAV for '{base}': no MP3 present.")

# ---------- chunking helpers (embed + payloads) ----------
def _primary_speaker_from_segments(segments: list[dict]) -> Optional[str]:
    from collections import defaultdict
    dur = defaultdict(float)
    for s in segments:
        name = s.get("name") or s.get("speaker") or s.get("Speaker")
        if not name: continue
        st = float(s.get("start") or 0.0)
        en = float(s.get("end")   or st)
        if en > st: dur[name] += (en - st)
    return max(dur.items(), key=lambda kv: kv[1])[0] if dur else None

def _make_chunks_for_ingest(transcript_json: Path, library: str, sub_for_payload: Optional[str],
                            episode_id: str, episode_title: str,
                            target_chars: int = 1200, overlap_chars: int = 200) -> list[dict]:
    obj = json.loads(transcript_json.read_text(encoding="utf-8"))
    segs = obj.get("segments") or []
    speaker_primary = _primary_speaker_from_segments(segs)

    chunks: list[dict] = []
    buf_txt, buf_start, buf_end = "", None, None

    def _flush():
        nonlocal buf_txt, buf_start, buf_end
        txt = buf_txt.strip()
        if not txt: return
        vec = embed_query(txt)
        payload = {
            "episode_id": episode_id,
            "episode_title": episode_title,
            "speaker_primary": speaker_primary,
            "start": float(buf_start or 0.0),
            "end": float(buf_end or (buf_start or 0.0)),
            "library": library,
            "sub": sub_for_payload or "",
            "text": txt,
        }
        chunks.append({"vector": vec, "payload": payload})
        tail = txt[-overlap_chars:].split(" ", 1)
        buf_txt = tail[1] if len(tail) == 2 else txt[-overlap_chars:]
        buf_start = buf_end

    for s in segs:
        t = (s.get("text") or "").strip()
        if not t: continue
        st = float(s.get("start") or 0.0)
        en = float(s.get("end") or st)
        if buf_start is None: buf_start = st
        buf_end = en
        buf_txt += ((" " if buf_txt else "") + t)
        if len(buf_txt) >= target_chars: _flush()
    _flush()
    return chunks

def _write_chunks_json(chunks: list[dict], out_path: Path) -> None:
    out_path.write_text(json.dumps({"chunks": chunks}, ensure_ascii=False, indent=2), encoding="utf-8")

# ------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="WhisperX → (optional tag) → Markdown → (optional ingest)")
    ap.add_argument("--library", required=True)
    ap.add_argument("--collection")
    ap.add_argument("--root", default=ROOT_DEFAULT)
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--bases-file"); grp.add_argument("--scan-new", action="store_true")
    ap.add_argument("--sub")

    # WhisperX
    ap.add_argument("--whisperx", default=WHISPERX_BIN)
    ap.add_argument("--wx-model", default=WX_MODEL)
    ap.add_argument("--wx-lang", default=WX_LANG)
    ap.add_argument("--wx-compute", default=WX_COMPUTE)
    ap.add_argument("--wx-align", default=WX_ALIGN)
    ap.add_argument("--wx-vad-onset", type=float, default=WX_VAD_ON)
    ap.add_argument("--wx-vad-offset", type=float, default=WX_VAD_OFF)
    ap.add_argument("--hf-token", dest="hf_token", default=os.getenv("HUGGINGFACE_TOKEN"))

    # Tagging
    ap.add_argument("--voicebank")
    ap.add_argument("--tag-speakers", dest="tag_speakers", default=TAGGER_PY_DEFAULT)
    ap.add_argument("--tag-threshold", type=float, default=0.35)
    ap.add_argument("--tag-min-sec", type=float, default=0.5)

    # Behavior
    ap.add_argument("--no-ingest", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")

    # Retries
    ap.add_argument("--wx-retries", type=int, default=3)
    ap.add_argument("--ingest-retries", type=int, default=3)

    # REST-only Qdrant knobs (forwarded to ingest.py)
    ap.add_argument("--qdrant_url", default=os.getenv("QDRANT_URL", "http://127.0.0.1:6333"))
    ap.add_argument("--timeout", type=int, default=300)
    return ap.parse_args(argv)

def main(argv=None) -> int:
    a = parse_args(argv); device = cuda_device()

    tagger_path = Path(a.tag_speakers)
    if tagger_path.is_dir():
        tagger_path = tagger_path / "tag_speakers.py"
    a.tag_speakers = str(tagger_path)

    root = Path(a.root); library = a.library
    if a.bases_file:
        audio_root = root / library / "audio"; transcripts_root = root / library / "transcripts"
        basenames = list_basenames_from_runfile(Path(a.bases_file).resolve()); sub_for_payload = a.sub
    else:
        audio_root, transcripts_root = derive_roots(root, library, a.sub)
        basenames = find_new_basenames(audio_root, transcripts_root, force=a.force)
        sub_for_payload = a.sub

    print(f"[info] scan-new under: {audio_root}")
    print(f"[info] found {len(basenames)} candidate base(s)")

    out_json_dir = transcripts_root / "json"
    out_md_dir   = transcripts_root / "markdown"
    out_tag_dir  = transcripts_root / "json_tagged"
    logs_dir     = transcripts_root / "logs"
    tmp_dir_root = transcripts_root / "tmp"
    for d in (out_json_dir, out_md_dir, logs_dir, tmp_dir_root): ensure_dir(d)
    if a.voicebank: ensure_dir(out_tag_dir)

    log_path = logs_dir / f"proc_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    log_path.write_text(f"Process started {ts()} | device={device}\n", encoding="utf-8")

    stats = Stats()

    if not a.no_ingest and not a.collection:
        print("[error] --collection is required when ingesting"); return 2

    total = len(basenames)
    for idx, base in enumerate(basenames, 1):
        progress = _progress(idx, total); print(f"\n===== {progress} PROCESS: {base} =====")

        # Ensure we have a clean WAV next to the MP3; use it downstream
        try:
            audio_wav, was_rebuilt = ensure_clean_wav(audio_root, base, log_path, progress, device, dry=a.dry_run)
            (stats.wav_rebuilt if was_rebuilt else stats.wav_used).append(base)
        except Exception as e:
            print(f"[err] WAV preprocess failed for {base}: {e}")
            continue

        mp3_path   = (audio_root / f"{base}.mp3")
        out_json   = out_json_dir / f"{base}.json"
        trans_marker = out_json_dir / f"{base}.json.__done_transcribe"

        def _mtime(p: Path) -> float | None:
            try: return p.stat().st_mtime
            except Exception: return None

        mp3_mtime = _mtime(mp3_path)
        marker_mtime = _mtime(trans_marker)

        wx_ok = False
        if (not a.force) and out_json.exists() and trans_marker.exists():
            if mp3_mtime is None or marker_mtime is None or (mp3_mtime <= marker_mtime):
                wx_ok = True

        fresh_attempted = False
        if wx_ok:
            print(f"[skip] transcription is fresh (marker): {out_json.name}")
        else:
            fresh_attempted = True
            for attempt in range(1, a.wx_retries + 1):
                rc = run_cmd(
                    build_whisperx_cmd(audio_wav, out_json_dir, a, device),
                    log_path, progress, base, "wx", attempt, a.wx_retries, device, a.dry_run,
                    extra_env={"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
                )
                if rc == 0 and not a.dry_run and out_json.exists():
                    write_marker(trans_marker, {"ts": datetime.now().isoformat(),
                                                "wx_model": a.wx_model, "compute": a.wx_compute,
                                                "align": a.wx_align, "device": device,
                                                "audio": "wav16k"})
                    wx_ok = True
                    break
        if not wx_ok:
            if fresh_attempted:
                stats.wx_failed.append(base)
                print(f"[err] WhisperX failed or no JSON produced for {base}; skipping downstream.")
            else:
                print(f"[err] Stale or missing transcription for {base}; skipping.")
            try:
                if audio_wav.exists():
                    audio_wav.unlink(); print(f"[clean] deleted WAV after failure: {audio_wav.name}")
            except Exception as e:
                print(f"[warn] could not delete WAV {audio_wav.name}: {e}")
            continue

        print(f"[OK] JSON      : {out_json}")

        # Tagging
        use_json = out_json
        did_tag = False
        if a.voicebank:
            tagged_json = out_tag_dir / f"{base}.json"
            tag_marker  = out_tag_dir / f"{base}.json.__done_tagged"
            need_tag = a.force or not (tagged_json.exists() and tag_marker.exists())
            if need_tag:
                rc = run_cmd([sys.executable, a.tag_speakers, "--in", str(out_json), "--out", str(tagged_json),
                              "--voicebank", str(a.voicebank), "--min-sec", str(a.tag_min_sec),
                              "--threshold", str(a.tag_threshold), "--device", device],
                             log_path, progress, base, "tagging", 1, 1, device, a.dry_run,
                             extra_env={"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
                if rc == 0 and not a.dry_run and tagged_json.exists():
                    write_marker(tag_marker, {"ts": datetime.now().isoformat(),
                                              "voicebank": str(a.voicebank),
                                              "threshold": a.tag_threshold,
                                              "min_sec": a.tag_min_sec,
                                              "device": device})
                    print(f"[OK] Tagged JSON: {tagged_json}")
                    use_json = tagged_json; did_tag = True
                else:
                    print(f"[err] tagging failed for {base}; skipping ingest (no fallback to raw).")
                    stats.tag_failed.append(base)
            else:
                print(f"[use] Tagged JSON: {tagged_json}")
                use_json = tagged_json; did_tag = True

        # Markdown
        out_md = out_md_dir / f"{base}.md"
        try:
            whisperx_json_to_md(use_json, out_md, source_url=None)
            print(f"[OK] Markdown  : {out_md}")
        except Exception as e:
            print(f"[warn] markdown failed for {base}: {e}")

        # Ingest (only if enabled and (no voicebank) or tagging succeeded)
        if not a.no_ingest and (not a.voicebank or did_tag):
            ingest_marker = Path(str(use_json) + ".__done_ingest")
            if a.force or not ingest_marker.exists():
                stage = tmp_dir_root / f"ingest_{base}_{int(time.time())}"
                ensure_dir(stage)

                # Build chunks.json for ingest
                episode_id = base
                episode_title = base
                chunks = _make_chunks_for_ingest(
                    transcript_json=use_json,
                    library=library,
                    sub_for_payload=sub_for_payload,
                    episode_id=episode_id,
                    episode_title=episode_title,
                    target_chars=1200,
                    overlap_chars=200,
                )
                if not chunks:
                    print(f"[err] no chunks produced for {base}; skipping ingest.")
                    stats.ingest_failed.append(base)
                    shutil.rmtree(stage, ignore_errors=True)
                else:
                    _write_chunks_json(chunks, stage / "chunks.json")

                    ok = False
                    for attempt in range(1, a.ingest_retries + 1):
                        rc = run_cmd(
                            [
                                sys.executable,
                                str(Path(__file__).parent / "ingest.py"),
                                "--data_dir", str(stage),
                                "--collection", a.collection,
                                "--library", library,
                                "--sub", sub_for_payload or "",
                                "--replace",
                                "--qdrant_url", a.qdrant_url,
                                "--timeout", str(a.timeout),
                            ],
                            log_path, progress, base, "ingest",
                            attempt, a.ingest_retries, device, a.dry_run,
                            extra_env={"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
                        )
                        if rc == 0:
                            ok = True
                            break

                    shutil.rmtree(stage, ignore_errors=True)

                    if ok and not a.dry_run:
                        write_marker(ingest_marker, {
                            "ts": datetime.now().isoformat(),
                            "collection": a.collection,
                            "json": use_json.name,
                            "library": library,
                            "sub": sub_for_payload,
                            "used": "tagged" if use_json.parent.name == "json_tagged" else "json",
                        })
                        chunks_count = len(chunks)
                        stats.total_chunks += chunks_count
                        print(
                            f"[OK] Ingest    : {a.collection} (sub={sub_for_payload}) "
                            f"[used: {'tagged' if use_json.parent.name=='json_tagged' else 'json'}] "
                            f"[chunks={chunks_count}]"
                        )
                    elif not ok:
                        print(f"[err] ingest failed for {base}")
                        stats.ingest_failed.append(base)
            else:
                print(f"[skip] ingest marker exists for: {use_json.name}")

        # Cleanup: delete WAV to save disk (MP3 remains)
        try:
            if (audio_wav.exists()):
                audio_wav.unlink()
                print(f"[clean] deleted WAV: {audio_wav.name}")
        except Exception as e:
            print(f"[warn] could not delete WAV {audio_wav.name}: {e}")

    # ----- Summary -----
    def _list_or_dash(xs): return "—" if not xs else ", ".join(xs)
    summary = [
        "",
        "===== RUN SUMMARY =====",
        f"WAV reused : {len(stats.wav_used)}",
        f"WAV rebuilt: {len(stats.wav_rebuilt)}",
        f"WhisperX failures : {len(stats.wx_failed)}",
        f"Tagging failures  : {len(stats.tag_failed)}",
        f"Ingest failures   : {len(stats.ingest_failed)}",
        f"Total chunks ingested : {stats.total_chunks}",     
    ]
    if stats.wx_failed:     summary.append("  wx_failed     -> " + _list_or_dash(stats.wx_failed))
    if stats.tag_failed:    summary.append("  tag_failed    -> " + _list_or_dash(stats.tag_failed))
    if stats.ingest_failed: summary.append("  ingest_failed -> " + _list_or_dash(stats.ingest_failed))
    summary.append("========================")

    print("\n".join(summary))
    with (Path(logs_dir) / "summary_last.txt").open("w", encoding="utf-8") as lf:
        lf.write("\n".join(summary) + "\n")

    return 1 if (stats.wx_failed or stats.tag_failed or stats.ingest_failed) else 0


if __name__ == "__main__":
    raise SystemExit(main())
