#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
quick_transcribe.py
Download a YouTube video and produce a diarized transcript (WhisperX).
- Always GPU (CUDA)
- One WhisperX pass (JSON only), then we render Markdown locally.
- Quiet by default (suppresses library chatter & transcript spam).
- Outputs <basename>.json and <basename>.md to --outdir
- If --basename not provided, auto-derives: "YYYY-MM-DD - <Title>"
"""

import argparse, os, subprocess, tempfile, json, re
from pathlib import Path
from datetime import datetime

ILLEGAL_WIN = r'<>:"/\\|?*\x00-\x1F'
ILLEGAL_RE  = re.compile(f"[{ILLEGAL_WIN}]")
WS_RE       = re.compile(r"\s+")

def sanitize(name: str, max_len=180) -> str:
    name = ILLEGAL_RE.sub(" ", name)
    name = WS_RE.sub(" ", name).strip()
    name = name.rstrip(". ")
    return name[:max_len] if len(name) > max_len else name

def run_quiet(cmd, env=None):
    # Suppress stdout+stderr to keep console clean
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)

def ytdlp_metadata(url: str):
    out = subprocess.run(["yt-dlp", "-j", "--no-warnings", url],
                         check=True, capture_output=True, text=True).stdout
    data = json.loads(out.splitlines()[0])
    title = data.get("title") or "Video"
    up = data.get("upload_date")
    date = None
    if isinstance(up, str) and len(up) == 8 and up.isdigit():
        date = f"{up[0:4]}-{up[4:6]}-{up[6:8]}"
    return title, date

def derive_basename(url: str):
    title, date = ytdlp_metadata(url)
    title = sanitize(title)
    if date:
        return f"{date} - {title}"
    return f"{datetime.now().strftime('%Y-%m-%d')} - {title}"

def sec_to_hhmmss(t):
    t = max(0, float(t))
    h = int(t // 3600); m = int((t % 3600) // 60); s = int(t % 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"

def json_to_markdown(json_path: Path, md_path: Path):
    """
    Render a clean Markdown from WhisperX JSON:
    - One line per segment: [hh:mm:ss] SPEAKER: text
    - Blank lines between speaker changes for readability
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    segments = data.get("segments", [])
    out_lines = []
    last_speaker = None

    for seg in segments:
        text = seg.get("text", "").strip()
        if not text:
            continue
        speaker = seg.get("speaker") or "SPEAKER"
        start = seg.get("start", 0)
        ts = sec_to_hhmmss(start)
        if speaker != last_speaker and len(out_lines) > 0:
            out_lines.append("")  # visual break on speaker change
        out_lines.append(f"[{ts}] **{speaker}**: {text}")
        last_speaker = speaker

    md = "# Transcript\n\n" + "\n".join(out_lines) + "\n"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True, help="YouTube URL")
    p.add_argument("--outdir", required=True, help="Output directory")
    p.add_argument("--basename", help="Override base filename (no extension)")
    args = p.parse_args()

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    basename = sanitize(args.basename) if args.basename else derive_basename(args.url)

    # Temp download path
    tmpdir = Path(tempfile.mkdtemp())
    audio_file = tmpdir / "audio.mp3"

    print("Downloading audio…")
    run_quiet([
        "yt-dlp",
        "-f", "bestaudio/best",
        "-x", "--audio-format", "mp3",
        "-o", str(audio_file),
        args.url
    ])

    # Prepare quiet env to suppress Python warnings from deps
    env = os.environ.copy()
    env["PYTHONWARNINGS"] = "ignore"          # silence deprecation chatter
    env["TOKENIZERS_PARALLELISM"] = "false"   # silence HF tokenizer note

    # Optional: Hugging Face token for diarization
    hf_token = (env.get("HF_TOKEN")
                or env.get("HUGGINGFACEHUB_API_TOKEN")
                or env.get("HUGGINGFACE_TOKEN"))
    hf_args = ["--hf_token", hf_token] if hf_token else []

    print("Transcribing + aligning + diarizing (WhisperX, 1 pass)…")
    run_quiet([
        "whisperx",
        str(audio_file),
        "--diarize",
        "--output_format", "json",
        "--output_dir", str(outdir),
        "--device", "cuda",
        *hf_args
    ], env=env)

    src_json = outdir / "audio.json"
    dst_json = outdir / f"{basename}.json"
    if src_json.exists():
        src_json.replace(dst_json)

    print("Rendering Markdown…")
    dst_md = outdir / f"{basename}.md"
    json_to_markdown(dst_json, dst_md)

    print("\n✅ Done!")
    print(dst_json)
    print(dst_md)

if __name__ == "__main__":
    main()
