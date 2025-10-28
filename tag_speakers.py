#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Tag WhisperX diarized JSON with enrolled speaker names + canonical fields.

Adds per-segment:
    - speaker_id              (e.g., "SPEAKER_02")
    - speaker_primary         (human name if confident, else diarization id)
    - speaker_primary_lc      (lowercase of speaker_primary when str)
    - name, confidence        (as before, for traceability)

Adds top-level:
    - speaker_map: { diar_id: { "name": <str|None>, "confidence": <float|None> } }
    - speakers:    [ unique human names that passed threshold ]

Robust to odd MP3s: if pydub fails to decode a slice, we fall back to ffmpeg
to transcode that span to 16kHz mono WAV and read that instead.
"""

from __future__ import annotations
import argparse, json, sys, subprocess, tempfile, traceback
from collections import defaultdict
from pathlib import Path
from typing import Dict, Tuple, Optional, Iterable, List

import numpy as np
from pydub import AudioSegment
from pydub.exceptions import CouldntDecodeError

# SpeechBrain (ECAPA)
from speechbrain.inference import EncoderClassifier

# ---- device selection ----
try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    if DEVICE == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
except Exception:
    DEVICE = "cpu"

AUDIO_EXTS = (".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".wma", ".webm")


# -------- safe logging (no cp1252 crashes on Windows) --------
def _safe(s: object) -> str:
    enc = (getattr(sys.stdout, "encoding", None) or "utf-8")
    try:
        return str(s).encode(enc, errors="replace").decode(enc, errors="replace")
    except Exception:
        return str(s)

def log(msg: str) -> None:
    try:
        print(_safe(msg), flush=True)
    except Exception:
        pass

def log_err(prefix: str, e: Exception) -> None:
    tb = traceback.format_exc(limit=1).strip()
    try:
        print(_safe(f"[ERR] {prefix}: {repr(e)}"), file=sys.stderr)
        if tb:
            print(_safe(f"[tb ] {tb}"), file=sys.stderr)
    except Exception:
        pass


# ----------------- helpers -----------------
def l2_normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v) + 1e-9
    return (v / n).astype(np.float32)

def load_voicebank(voicebank_dir: Path) -> Dict[str, np.ndarray]:
    bank: Dict[str, np.ndarray] = {}
    for f in sorted(voicebank_dir.glob("*.json")):
        try:
            obj = json.loads(f.read_text(encoding="utf-8"))
            name = str(obj["name"])
            emb = np.asarray(obj["embedding"], dtype=np.float32)
            bank[name] = l2_normalize(emb)
        except Exception as e:
            log_err(f"bad voicebank file {f.name}", e)
    return bank

def find_audio_for_json(json_path: Path, audio_root: Optional[Path]) -> Optional[Path]:
    base = json_path.stem
    if audio_root is None:
        try:
            sub = json_path.parent.parent.name
            lib_root = json_path.parents[3]
            audio_root = lib_root / "audio" / sub
        except Exception:
            audio_root = json_path.parents[1]
    for ext in AUDIO_EXTS:
        p = audio_root / f"{base}{ext}"
        if p.exists():
            return p
    for ext in AUDIO_EXTS:
        for p in audio_root.rglob(f"{base}{ext}"):
            return p
    return None

def _ffmpeg_slice_to_wav(src: Path, start_s: float, end_s: float) -> Optional[Path]:
    try:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        tmp_path = Path(tmp.name)
        tmp.close()
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-ss", f"{max(0.0, start_s):.3f}",
            "-to", f"{max(start_s, end_s):.3f}",
            "-i", str(src),
            "-ac", "1", "-ar", "16000", "-sample_fmt", "s16",
            "-y", str(tmp_path),
        ]
        subprocess.run(cmd, check=True)
        return tmp_path
    except Exception as e:
        log_err("ffmpeg slice failed", e)
        return None

def segment_audio_to_16k_mono(src_audio_path: Path, start_s: float, end_s: float) -> AudioSegment:
    try:
        audio = AudioSegment.from_file(str(src_audio_path))
        clip = audio[int(max(0.0, start_s) * 1000): int(max(start_s, end_s) * 1000)]
        clip = clip.set_frame_rate(16000).set_channels(1).set_sample_width(2)
        return clip
    except CouldntDecodeError:
        log("[warn] pydub decode failed; retrying via ffmpeg slice…")
        wav = _ffmpeg_slice_to_wav(src_audio_path, start_s, end_s)
        if wav and wav.exists():
            try:
                clip = AudioSegment.from_wav(str(wav))
                clip = clip.set_frame_rate(16000).set_channels(1).set_sample_width(2)
                try: wav.unlink(missing_ok=True)
                except Exception: pass
                return clip
            except Exception as e2:
                log_err("fallback wav load failed", e2)
        raise
    except Exception:
        raise

def emb_from_clip(seg: AudioSegment, classifier: EncoderClassifier) -> np.ndarray:
    samples = np.array(seg.get_array_of_samples(), dtype=np.float32) / 32768.0
    import torch as _torch
    tensor = _torch.from_numpy(samples).float().unsqueeze(0)  # [1, T]
    with _torch.no_grad():
        emb = classifier.encode_batch(tensor.to(DEVICE)).squeeze(0).squeeze(0).cpu().numpy()
    return l2_normalize(emb)

def best_match(emb: np.ndarray, bank: Dict[str, np.ndarray]) -> Tuple[Optional[str], float]:
    best_name, best_sim = None, -1.0
    for name, ref in bank.items():
        sim = float(np.dot(emb, ref))
        if sim > best_sim:
            best_sim, best_name = sim, name
    return best_name, best_sim


# ----------------- main tagging -----------------
def tag_episode(
    audio_path: Path,
    json_path: Path,
    out_path: Path,
    bank: Dict[str, np.ndarray],
    classifier: EncoderClassifier,
    threshold: float,
    min_sec: float,
    promote_conf: float,
) -> None:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    segments: Iterable[dict] = data.get("segments") or data.get("Segments") or []
    if not isinstance(segments, list):
        log(f"[WARN] {json_path.name}: missing 'segments' list; skipping.")
        return

    # collect spans by diarization id
    by_spk = defaultdict(list)
    for seg in segments:
        spk = seg.get("speaker") or seg.get("diarization") or seg.get("Speaker")
        if spk is None:
            continue
        start = float(seg.get("start") or seg.get("Start") or 0.0)
        end   = float(seg.get("end")   or seg.get("End")   or start)
        if (end - start) >= min_sec:
            by_spk[spk].append((start, end))

    spk_to_name: Dict[str, Optional[str]] = {}
    spk_conf: Dict[str, Optional[float]] = {}

    # build a representative clip per diarization id, then embed + match
    for spk, spans in by_spk.items():
        spans = sorted(spans, key=lambda x: (x[1] - x[0]), reverse=True)
        clips, total = [], 0.0
        for (s, e) in spans:
            if total >= 10.0:
                break
            try:
                clip = segment_audio_to_16k_mono(audio_path, s, e)
            except Exception as e:
                log_err(f"audio slice failed {audio_path.name} [{s:.2f},{e:.2f}]", e)
                continue
            if clip.duration_seconds < min_sec:
                continue
            clips.append(clip)
            total += clip.duration_seconds

        if not clips:
            continue

        rep = clips[0]
        for c in clips[1:]:
            rep += c

        try:
            emb = emb_from_clip(rep, classifier)
        except Exception as e:
            log_err(f"embedding failed for {json_path.name} [{spk}]", e)
            continue

        name, sim = best_match(emb, bank)
        if name is not None and sim >= threshold:
            spk_to_name[spk] = name
            spk_conf[spk] = round(float(sim), 3)
        else:
            spk_to_name[spk] = None
            spk_conf[spk] = None

    # write back per-segment with canonical fields
    for seg in segments:
        diar = seg.get("speaker") or seg.get("diarization") or seg.get("Speaker")
        seg["speaker_id"] = diar  # always keep diarization id

        human = spk_to_name.get(diar)
        conf  = spk_conf.get(diar)

        # Trace fields (as before)
        seg["name"] = human
        seg["confidence"] = conf

        # Canonical primary
        if human is not None and (conf is None or conf >= promote_conf):
            seg["speaker_primary"] = human
            seg["speaker_primary_lc"] = human.lower()
        else:
            # fall back to diarization id as primary if no confident human label
            seg["speaker_primary"] = diar
            if isinstance(diar, str):
                seg["speaker_primary_lc"] = diar.lower()

    # top-level summary
    speaker_map = {}
    for spk, human in spk_to_name.items():
        speaker_map[spk] = {"name": human, "confidence": spk_conf.get(spk)}
    data["speaker_map"] = speaker_map
    data["speakers"] = sorted({n for n in spk_to_name.values() if isinstance(n, str)})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[OK] Tagged -> {out_path}")


# ----------------- CLI -----------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Tag WhisperX diarized JSON with enrolled speaker names.")
    ap.add_argument("--in", dest="in_json", required=True)
    ap.add_argument("--out", dest="out_json", required=True)
    ap.add_argument("--voicebank", required=True)
    ap.add_argument("--audio-root", help="If omitted, derived from transcripts/.. path layout.")
    ap.add_argument("--threshold", type=float, default=0.35,
                    help="Cosine similarity threshold for ECAPA speaker match (default=0.35).")
    ap.add_argument("--promote-conf", type=float, default=0.70,
                    help="Minimum confidence to promote human name to speaker_primary (default=0.70).")
    ap.add_argument("--min-sec", type=float, default=0.5)
    ap.add_argument("--device", default=DEVICE, choices=("cuda", "cpu"),
                    help="Force device for encoder (default: auto-detected).")
    return ap.parse_args(argv)

def main(argv=None) -> int:
    a = parse_args(argv)
    global DEVICE
    DEVICE = a.device
    log(f"[tag] device={DEVICE}")

    in_json = Path(a.in_json)
    out_json = Path(a.out_json)
    voicebank_dir = Path(a.voicebank)
    audio_root = Path(a.audio_root) if a.audio_root else None

    if not in_json.exists():
        print(f"[ERR] input JSON not found: {in_json}", file=sys.stderr); return 2
    if not voicebank_dir.exists():
        print(f"[ERR] voicebank dir not found: {voicebank_dir}", file=sys.stderr); return 2

    audio_path = find_audio_for_json(in_json, audio_root)
    if not audio_path or not audio_path.exists():
        print(f"[ERR] episode audio not found for {in_json.stem}", file=sys.stderr); return 2

    bank = load_voicebank(voicebank_dir)
    if not bank:
        print("[ERR] voicebank is empty.", file=sys.stderr); return 2

    try:
        classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": DEVICE},
        )
    except Exception as e:
        log_err("failed to load ECAPA encoder", e)
        return 2

    try:
        tag_episode(audio_path, in_json, out_json, bank, classifier,
                    threshold=a.threshold, min_sec=a.min_sec, promote_conf=a.promote_conf)
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as e:
        log_err("tagging failed", e)
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
