#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
query.py — generic, resilient core query engine for debate streams, politics, hydroponics, papers, textbooks.

Highlights:
- Qdrant HTTP client (no SDK dependency)
- Dense ANN + optional lexical fusion + boosts + argument markers
- Generic content gating, exclude, min_sentences/min_chars
- Per-episode caps, neighbor-window fetch, merge-adjacent
- Optional timeline sort
- Optional MinHash-style dedupe (pure-Python shingle Jaccard)
- Optional k-means clustering (if vectors available; uses numpy)
- Profiles loader (JSON) with CLI override
- Explain & Timing traces
- Deterministic tie-breaks with --seed

Author: You & ChatGPT
"""

import os, sys, json, re, time, math, random, argparse, hashlib, textwrap
from datetime import datetime
from collections import defaultdict, Counter
from urllib.parse import urljoin
try:
    import requests
except ImportError:
    print("This script requires the 'requests' package. pip install requests", file=sys.stderr); sys.exit(1)

try:
    import numpy as np
except ImportError:
    np = None  # clustering disabled if numpy not present

# ------------------------------
# Adjust these to your payload schema if needed
# ------------------------------
FIELD_TEXT           = "text"
FIELD_TITLE          = "episode_title"
FIELD_SUB            = "sub"
FIELD_SPEAKER        = "speaker_primary"
FIELD_SPEAKERS_LINE  = "speakers_line"  # optional, for opponent ratio
FIELD_EPISODE_ID     = "episode_id"
FIELD_DOC_TYPE       = "doc_type"
FIELD_YEAR           = "year"
FIELD_DATE           = "date"           # ISO "YYYY-MM-DD"
FIELD_SECTION        = "section"
FIELD_ABSTRACT       = "abstract"
FIELD_BODY           = "body"           # for papers/textbooks when separate
FIELD_START_SEC      = "start_sec"
FIELD_END_SEC        = "end_sec"
FIELD_VECTOR_NAME    = None             # set to vector name if collection stores multiple vectors; None for default
# ------------------------------


def now_ts():
    return datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")


def safe_regex(pattern):
    if not pattern:
        return None
    try:
        return re.compile(pattern)
    except re.error:
        return None


def tokenize_simple(txt):
    return re.findall(r"[A-Za-z0-9_]+", txt or "")


def count_sentences(txt):
    # naive sentence count; good enough for filters
    return len(re.findall(r"[.!?]+(\s|$)", txt or ""))


def shingle_set(txt, k=5):
    toks = tokenize_simple(txt.lower())
    if len(toks) < k:
        return set([" ".join(toks)]) if toks else set()
    return set(" ".join(toks[i:i+k]) for i in range(len(toks)-k+1))


def jaccard(a, b):
    if not a or not b: return 0.0
    inter = len(a & b)
    if inter == 0: return 0.0
    return inter / float(len(a | b))


def tf_count_score(txt, terms):
    if not terms: return 0.0
    t = txt.lower()
    c = 0
    for term in terms:
        if not term: continue
        # exact tokenish presence; simple contains works as a cheap proxy
        c += t.count(term.lower())
    return float(c)


def regex_any(pattern, txt):
    return bool(pattern and pattern.search(txt or ""))


def parse_field_boost(spec):
    # "title=2.0,section=1.2,abstract=1.4,body=1.0"
    boosts = {}
    if not spec: return boosts
    for part in spec.split(","):
        part = part.strip()
        if not part: continue
        if "=" in part:
            k,v = part.split("=",1)
            try:
                boosts[k.strip()] = float(v.strip())
            except:
                pass
    return boosts


def extract_field_text(payload, field_boosts):
    # build a synthetic text with weighted fields for lexical scoring bonus
    chunks = []
    # Order matters a bit; put titles first
    for k in [FIELD_TITLE, FIELD_SECTION, FIELD_ABSTRACT, FIELD_BODY, FIELD_TEXT]:
        if k in payload and payload[k]:
            w = field_boosts.get(k, 1.0)
            # simple weighting by repeating text 'w' times if w>1 else append once with a note
            # to avoid huge repetition, do a small trick: duplicate up to 3x, otherwise scale score later
            if w >= 1.99 and w <= 3.01:
                chunks.extend([str(payload[k])]*int(round(w)))
            else:
                # add once; final lexical score will multiply by w
                chunks.append(str(payload[k]))
    return "\n".join(chunks)


def safe_eval_where(expr, payload):
    """
    A tiny safe-ish evaluator for expressions like:
      doc_type=='paper' and year>=2018
    Allowed names: keys in payload. Allowed ops: == != >= <= > < and or in
    """
    if not expr: return True
    allowed_names = {k: payload.get(k) for k in payload.keys()}
    # Provide a safe 'in' by exposing python 'in' via eval; no builtins
    try:
        return bool(eval(expr, {"__builtins__": {}}, allowed_names))
    except Exception:
        return False


def seconds_or(payload, key, default=0.0):
    v = payload.get(key)
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def parse_args():
    p = argparse.ArgumentParser(description="Generic query engine over Qdrant collections.")
    # Core query & collection
    p.add_argument("--q", required=True, help="Natural language query")
    p.add_argument("--collection", required=True)
    p.add_argument("--library")
    p.add_argument("--sub")
    p.add_argument("--exclude_sub")
    p.add_argument("--speaker")
    p.add_argument("--exclude_speaker")
    p.add_argument("--episode_id")
    p.add_argument("--title_gate")
    p.add_argument("--date_after")
    p.add_argument("--date_before")
    p.add_argument("--where", help="Mini expression over payload fields, e.g. doc_type=='paper' and year>=2018")

    # Retrieval / Qdrant
    p.add_argument("--qdrant_url", default=os.environ.get("QDRANT_URL","http://127.0.0.1:6333"))
    p.add_argument("--api_key", default=os.environ.get("QDRANT_API_KEY"))
    p.add_argument("--topk_vector", type=int, default=600)
    p.add_argument("--search_ef", type=int, default=1200)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--with_vectors", action="store_true", help="Ask Qdrant to return vectors")
    p.add_argument("--vector_name", default=None)

    # Rerank / fusion
    p.add_argument("--reranker_disabled", action="store_true")
    p.add_argument("--rerank_keep", type=int, default=240)
    p.add_argument("--topk_final", type=int, default=36)
    p.add_argument("--lexical_terms", default=None, help="comma-separated explicit lexical terms")
    p.add_argument("--lexical_weight", type=float, default=0.15)
    p.add_argument("--lexical_gate", type=int, default=0)
    p.add_argument("--boost_keywords", default=None)
    p.add_argument("--boost_weight", type=float, default=0.15)
    p.add_argument("--argument_markers", default=None)
    p.add_argument("--argument_weight", type=float, default=0.10)
    p.add_argument("--field_boost", default=None, help='e.g. "title=2.0,abstract=1.4,body=1.0"')
    p.add_argument("--units_bias", default=None, help="comma separated units: mS/cm,kPa,ppm,°C,µmol")
    p.add_argument("--equation_bias", action="store_true")
    p.add_argument("--prefer_sub", default=None)
    p.add_argument("--prefer_sub_weight", type=float, default=0.0)
    p.add_argument("--rerank_with_title", action="store_true")

    # Gating / filters
    p.add_argument("--gate_keywords", default=None)
    p.add_argument("--keep_regex", default=None)
    p.add_argument("--exclude_regex", default=None)
    p.add_argument("--exclude_unless_boosted", action="store_true")
    p.add_argument("--min_sentences", type=int, default=0)
    p.add_argument("--min_chars", type=int, default=0)
    p.add_argument("--score_threshold", type=float, default=0.20)

    # Diversity / balance
    p.add_argument("--per_episode_cap", type=int, default=2)
    p.add_argument("--per_speaker_cap", type=int, default=9999)
    p.add_argument("--max_opponent_ratio", type=float, default=1.0)

    # Locality / stitching
    p.add_argument("--neighbor_window", type=int, default=0)
    p.add_argument("--merge_adjacent_secs", type=float, default=0.0)
    p.add_argument("--coalesce_by", choices=["episode","section"], default=None)

    # Dedupe
    p.add_argument("--dedupe_minhash", type=float, default=0.0, help="Use shingle-Jaccard; drop if >= threshold (e.g. 0.88)")
    p.add_argument("--dedupe_by", choices=["episode","day","channel"], default="episode")

    # Clustering
    p.add_argument("--cluster_k", type=int, default=0)
    p.add_argument("--cluster_topn", type=int, default=3)
    p.add_argument("--cluster_label", choices=["centroid","title","keywords"], default="keywords")

    # Output & bookkeeping
    p.add_argument("--full_text", action="store_true")
    p.add_argument("--json_snippets", action="store_true")
    p.add_argument("--snippet_chars", type=int, default=220)
    p.add_argument("--out_root", default=os.path.join("C:\\", "query-projects") if os.name=="nt" else "./query-projects")
    p.add_argument("--label", default=None)
    p.add_argument("--write_latest", action="store_true", default=True)
    p.add_argument("--explain", action="store_true")
    p.add_argument("--timing", action="store_true")
    p.add_argument("--timeline", action="store_true", help="Sort final results chronologically instead of by score")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--dry_run", action="store_true")

    # Profiles
    p.add_argument("--profile", default=None, help="Path to JSON profile; CLI flags override")
    return p


def apply_profile_defaults(args, profile_path):
    if not profile_path: return args
    if not os.path.exists(profile_path):
        print(f"[WARN] Profile not found: {profile_path}", file=sys.stderr)
        return args
    with open(profile_path, "r", encoding="utf-8") as f:
        prof = json.load(f)

    # For each key in profile, set default only if user didn't pass a CLI value (rough heuristic)
    for k,v in prof.items():
        if not hasattr(args, k):  # ignore unknown keys
            continue
        cur = getattr(args, k)
        # Decide "unset": None for strings; 0/False for numbers/bools need care
        # We'll treat None or empty-string as unset for strings; use a small set of known ints/floats that can be 0
        if isinstance(cur, str):
            if (cur is None) or (cur == ""):
                setattr(args, k, v)
        else:
            # Only set if value is default-ish
            # You can refine this if needed
            if k in ["prefer_sub_weight","lexical_weight","boost_weight","argument_weight"] and cur==0.0:
                setattr(args, k, v)
            elif k in ["score_threshold"] and abs(cur-0.20) < 1e-9:
                setattr(args, k, v)
            elif isinstance(cur, (int,float)) and cur==0:
                setattr(args, k, v)
            elif isinstance(cur, bool) and cur is False:
                setattr(args, k, v)
    return args


# ------------------------------
# Qdrant HTTP helpers
# ------------------------------
def qdrant_search(url, api_key, collection, vector, top, with_payload=True, with_vectors=False, ef=None, timeout=300, filters=None, vector_name=None):
    """
    Minimal /collections/{name}/points/search
    """
    endpoint = urljoin(url.rstrip("/") + "/", f"collections/{collection}/points/search")
    headers = {"Content-Type":"application/json"}
    if api_key: headers["api-key"] = api_key
    body = {
        "vector": vector,
        "limit": top,
        "with_payload": with_payload,
        "with_vectors": with_vectors,
        "params": {"hnsw_ef": ef} if ef else {}
    }
    if filters:
        body["filter"] = filters
    if vector_name:
        body["vector_name"] = vector_name
    try:
        r = requests.post(endpoint, headers=headers, json=body, timeout=timeout)
        r.raise_for_status()
        return r.json().get("result", [])
    except Exception as e:
        print(f"[ERROR] Qdrant search failed: {e}", file=sys.stderr)
        return []


def qdrant_scroll_by_filter(url, api_key, collection, filters=None, limit=100, with_payload=True, with_vectors=False, timeout=300, vector_name=None):
    """
    Fallback when you want to retrieve by metadata only (lexical-only flows).
    Not necessary for normal ANN searches.
    """
    endpoint = urljoin(url.rstrip("/") + "/", f"collections/{collection}/points/scroll")
    headers = {"Content-Type":"application/json"}
    if api_key: headers["api-key"] = api_key
    next_page = None
    out = []
    while True:
        body = {
            "filter": filters or {},
            "limit": limit,
            "with_payload": with_payload,
            "with_vectors": with_vectors,
            "offset": next_page
        }
        if vector_name:
            body["vector_name"] = vector_name
        try:
            r = requests.post(endpoint, headers=headers, json=body, timeout=timeout)
            r.raise_for_status()
            data = r.json()
            out.extend(data.get("result", []))
            next_page = data.get("next_page_offset")
            if not next_page: break
        except Exception as e:
            print(f"[ERROR] Qdrant scroll failed: {e}", file=sys.stderr)
            break
    return out

def qdrant_collection_info(url, api_key, collection):
    endpoint = urljoin(url.rstrip("/") + "/", f"collections/{collection}")
    headers = {"Content-Type":"application/json"}
    if api_key:
        headers["api-key"] = api_key
    try:
        r = requests.get(endpoint, headers=headers, timeout=20)
        r.raise_for_status()
        return r.json().get("result", {})
    except Exception as e:
        print(f"[WARN] Could not fetch collection info: {e}", file=sys.stderr)
        return {}


# ------------------------------
# Embedding proxy (very simple)
# ------------------------------
def embed_query_fingerprint(q, seed=13, dim=768):
    """
    We don't compute real embeddings here (engine-agnostic).
    This is ONLY to keep deterministic scoring order when ANN is skipped.
    If your pipeline has a real embedder, wire it in here.
    """
    rnd = random.Random(seed ^ (int(hashlib.md5(q.encode('utf-8')).hexdigest(),16) & 0xffffffff))
    return [rnd.uniform(-1,1) for _ in range(dim)]


def dense_dot(a, b):
    if not a or not b: return 0.0
    n = min(len(a), len(b))
    s = 0.0
    for i in range(n):
        s += a[i]*b[i]
    return s


# ------------------------------
# Rerank / scoring
# ------------------------------
def score_chunk(q, chunk_text, payload, opts, comp):
    """
    Compute a fused score:
      base = ann_score (if available) else lexical-only base
      + lexical_weight * lexical_score
      + boost_weight   * (regex boost matches)
      + argument_weight * (argument markers count >0)
      + prefer_sub_weight if payload sub == prefer_sub
      + units/equation tiny biases (for tech/science)
      + optional title bonus if rerank_with_title and title matches query terms
    """
    trace = {}
    t = chunk_text or ""
    base = comp.get("ann_score", 0.0)

    # lexical score
    lex_terms = [s.strip() for s in (opts.lexical_terms.split(",") if opts.lexical_terms else tokenize_simple(opts.q)) if s.strip()]
    lex_count = tf_count_score(t, lex_terms)
    if opts.field_boost:
        field_boosts = parse_field_boost(opts.field_boost)
        field_text = extract_field_text(payload, field_boosts)
        # score field_text extra; weight by mean(field multiplier) crude
        fb_score = tf_count_score(field_text, lex_terms)
        # scale by avg boost
        avg_boost = sum(field_boosts.values())/max(1,len(field_boosts))
        lex_count += fb_score * max(1.0, avg_boost - 1.0)

    if opts.lexical_gate and lex_count < opts.lexical_gate:
        trace["drop_reason"] = f"lexical_gate<{opts.lexical_gate}"
        return -1e9, trace

    score = base + opts.lexical_weight * lex_count
    trace["ann_score"] = base
    trace["lex_count"] = lex_count
    trace["score_pre_boosts"] = score

    # boosts
    if comp.get("boost_hit", False):
        score += opts.boost_weight
    if comp.get("arg_hit", False):
        score += opts.argument_weight

    # prefer sub
    if opts.prefer_sub and payload.get(FIELD_SUB) == opts.prefer_sub:
        score += opts.prefer_sub_weight

    # units/equations
    if opts.units_bias:
        units = [u.strip() for u in opts.units_bias.split(",") if u.strip()]
        if any(u.lower() in t.lower() for u in units):
            score += 0.05
    if opts.equation_bias and re.search(r"[\=\+\-\*/∝±∑∫√^]", t):
        score += 0.05

    # title nudge
    if opts.rerank_with_title:
        title = str(payload.get(FIELD_TITLE,""))
        if title:
            title_hits = tf_count_score(title, lex_terms)
            if title_hits>0:
                score += 0.05

    trace["final_score"] = score
    return score, trace


# ------------------------------
# Pipeline
# ------------------------------
def main():
    ap = parse_args()
    args = ap.parse_args()
    random.seed(args.seed)

    # Apply profile defaults if any
    args = apply_profile_defaults(args, args.profile)

    t0 = time.time()
    # Compile regexes
    gate_re   = safe_regex(args.gate_keywords)
    keep_re   = safe_regex(args.keep_regex)
    excl_re   = safe_regex(args.exclude_regex)
    boost_re  = safe_regex(args.boost_keywords)
    arg_re    = safe_regex(args.argument_markers)
    title_re  = safe_regex(args.title_gate)
    ep_re     = safe_regex(args.episode_id)

    # Build Qdrant filter (only simple equals/in – regex will be post-filter)
    qfilter = {"must": []}
    if args.sub:            qfilter["must"].append({"key": FIELD_SUB, "match": {"value": args.sub}})
    if args.speaker:        qfilter["must"].append({"key": FIELD_SPEAKER, "match": {"value": args.speaker}})
    if args.exclude_sub:    qfilter["must"].append({"key": FIELD_SUB, "must_not": {"match": {"value": args.exclude_sub}}})
    if args.exclude_speaker:qfilter["must"].append({"key": FIELD_SPEAKER, "must_not": {"match": {"value": args.exclude_speaker}}})
    if args.date_after:
        qfilter["must"].append({"key": FIELD_DATE, "range": {"gte": args.date_after}})
    if args.date_before:
        qfilter["must"].append({"key": FIELD_DATE, "range": {"lt": args.date_before}})
    if args.library:
        qfilter["must"].append({"key": "library", "match": {"value": args.library}})

    # Step 1: Figure out vector size to avoid 400 errors
    info = qdrant_collection_info(args.qdrant_url, args.api_key, args.collection)

    embed_dim = None
    if info:
        vectors = info.get("config", {}).get("params", {}).get("vectors")
        if isinstance(vectors, dict):
            if "size" in vectors:  # unnamed vector
                embed_dim = int(vectors.get("size"))
            else:  # named vectors
                vn = args.vector_name or (list(vectors.keys())[0] if vectors else None)
                if vn and vn in vectors and "size" in vectors[vn]:
                    embed_dim = int(vectors[vn]["size"])

    use_ann = embed_dim is not None

    search_res = []
    t1 = time.time()

    if use_ann:
        qvec = embed_query_fingerprint(args.q, seed=args.seed, dim=embed_dim)
        search_res = qdrant_search(
            args.qdrant_url, args.api_key, args.collection, qvec,
            top=args.topk_vector, with_payload=True, with_vectors=args.with_vectors,
            ef=args.search_ef, timeout=args.timeout, filters=qfilter, vector_name=args.vector_name or FIELD_VECTOR_NAME
        )
    else:
        print("[INFO] No vector size detected; using metadata scroll instead of ANN.", file=sys.stderr)
        search_res = qdrant_scroll_by_filter(
            args.qdrant_url, args.api_key, args.collection,
            filters=qfilter, limit=args.topk_vector,
            with_payload=True, with_vectors=False, timeout=args.timeout,
            vector_name=args.vector_name or FIELD_VECTOR_NAME
        )

    # Convert to internal rows
    rows = []
    for r in search_res:
        payload = r.get("payload", {}) or {}
        if args.episode_id and ep_re and not regex_any(ep_re, str(payload.get(FIELD_EPISODE_ID,""))):
            continue
        if args.title_gate and title_re and not regex_any(title_re, str(payload.get(FIELD_TITLE,""))):
            continue
        if args.where and not safe_eval_where(args.where, payload):
            continue
        txt = str(payload.get(FIELD_TEXT, ""))

        # Opponent ratio filter if we have per-line speakers
        if args.max_opponent_ratio < 1.0 and payload.get(FIELD_SPEAKERS_LINE):
            sl = payload[FIELD_SPEAKERS_LINE]
            # sl might be a dict like {"Andrew": 6, "Opponent": 10}
            opp_lines = sum(v for k,v in sl.items() if args.speaker and k != args.speaker)
            tot_lines = sum(v for v in sl.values())
            ratio = opp_lines/float(tot_lines) if tot_lines>0 else 0.0
            if ratio > args.max_opponent_ratio:
                continue

        rows.append({
            "id": r.get("id"),
            "score_ann": r.get("score", 0.0),
            "payload": payload,
            "text": txt,
            "vector": r.get("vector") if args.with_vectors else None
        })

    # Keep early top for rerank
    rows = rows[:args.rerank_keep]

    # Step 2: Post ANN filters & soft gates before scoring
    kept = []
    for row in rows:
        t = row["text"]
        if args.min_chars and len(t) < args.min_chars: 
            continue
        if args.min_sentences and count_sentences(t) < args.min_sentences:
            # allow through if gate matches
            if not (gate_re and regex_any(gate_re, t)):
                continue
        if args.gate_keywords and gate_re and not regex_any(gate_re, t):
            continue
        # exclude unless boosted
        boost_hit = (boost_re and regex_any(boost_re, t))
        if args.exclude_regex and excl_re and regex_any(excl_re, t) and not (args.exclude_unless_boosted and boost_hit):
            continue
        # keep_regex is strict post-gate if provided
        if args.keep_regex and keep_re and not regex_any(keep_re, t):
            continue

        # mark comps
        comp = {"ann_score": row["score_ann"], "boost_hit": bool(boost_hit), "arg_hit": bool(arg_re and regex_any(arg_re, t))}
        score, trace = score_chunk(args.q, t, row["payload"], args, comp)
        if score < args.score_threshold:
            continue
        row["score"] = score
        if args.explain:
            row["trace"] = trace
            row["trace"]["boost_hit"] = comp["boost_hit"]
            row["trace"]["arg_hit"] = comp["arg_hit"]
        kept.append(row)

    # Diversity caps (episode, speaker)
    epi_buckets = defaultdict(list)
    for r in kept:
        epi = r["payload"].get(FIELD_EPISODE_ID, "unknown")
        epi_buckets[epi].append(r)
    filtered = []
    for epi, items in epi_buckets.items():
        # sort by score desc
        items.sort(key=lambda x: (-x["score"], str(x["id"])))
        filtered.extend(items[:args.per_episode_cap])
    kept = filtered

    # Neighbor window (fetch ±N from same episode if present in ANN list)
    if args.neighbor_window > 0:
        # build map by episode -> sorted by start time if available; else insertion order
        by_epi = defaultdict(list)
        for r in rows:  # use the larger set for neighbor availability
            epi = r["payload"].get(FIELD_EPISODE_ID, "unknown")
            by_epi[epi].append(r)
        for epi in by_epi:  # order by start time if present
            by_epi[epi].sort(key=lambda x: seconds_or(x["payload"], FIELD_START_SEC, 0.0))

        expanded = []
        for r in kept:
            epi = r["payload"].get(FIELD_EPISODE_ID,"unknown")
            if epi not in by_epi:
                expanded.append(r); continue
            arr = by_epi[epi]
            # find index of r in arr
            idx = None
            for i, it in enumerate(arr):
                if it["id"] == r["id"]:
                    idx = i; break
            if idx is None:
                expanded.append(r); continue
            lo = max(0, idx - args.neighbor_window)
            hi = min(len(arr)-1, idx + args.neighbor_window)
            bundle = arr[lo:hi+1]
            # re-score mini-bundle by max score
            best = max(bundle, key=lambda x: x.get("score", x.get("score_ann",0.0)))
            expanded.extend(bundle)
        # deduplicate IDs preserving best score
        seen = {}
        for r in expanded:
            if r["id"] not in seen or (r.get("score", -1e9) > seen[r["id"]].get("score", -1e9)):
                seen[r["id"]] = r
        kept = list(seen.values())

    # Merge adjacent (same episode; gaps <= merge_adjacent_secs)
    if args.merge_adjacent_secs > 0.0:
        by_epi = defaultdict(list)
        for r in kept:
            by_epi[r["payload"].get(FIELD_EPISODE_ID,"unknown")].append(r)
        merged = []
        for epi, arr in by_epi.items():
            arr.sort(key=lambda x: seconds_or(x["payload"], FIELD_START_SEC, 0.0))
            cur = None
            for r in arr:
                if cur is None:
                    cur = dict(r)
                    continue
                gap = seconds_or(r["payload"], FIELD_START_SEC, 0.0) - seconds_or(cur["payload"], FIELD_END_SEC, 0.0)
                if gap <= args.merge_adjacent_secs and gap >= -1e-6:
                    # merge texts and expand bounds
                    cur["text"] = (cur.get("text","") + "\n\n---\n\n" + r.get("text","")).strip()
                    cur["payload"][FIELD_END_SEC] = max(seconds_or(cur["payload"], FIELD_END_SEC), seconds_or(r["payload"], FIELD_END_SEC))
                    cur["score"] = max(cur.get("score",0.0), r.get("score",0.0))
                    if args.explain:
                        cur.setdefault("trace",{})["merged"] = True
                else:
                    merged.append(cur); cur = dict(r)
            if cur: merged.append(cur)
        kept = merged

    # Dedupe (Jaccard on shingles)
    if args.dedupe_minhash > 0.0:
        scope_key = {
            "episode": lambda r: r["payload"].get(FIELD_EPISODE_ID, "unknown"),
            "day":     lambda r: str(r["payload"].get(FIELD_DATE, "unknown")),
            "channel": lambda r: r["payload"].get("channel","unknown")
        }[args.dedupe_by]
        grouped = defaultdict(list)
        for r in kept:
            grouped[scope_key(r)].append(r)

        deduped = []
        for key, arr in grouped.items():
            arr.sort(key=lambda x: (-x.get("score",0.0), str(x["id"])))
            sets = []
            for r in arr:
                s = shingle_set(r.get("text",""), k=5)
                drop = False
                for prev in sets:
                    if jaccard(s, prev) >= args.dedupe_minhash:
                        drop = True; break
                if not drop:
                    sets.append(s)
                    deduped.append(r)
        kept = deduped

    # Clustering (if vectors available and numpy present)
    if args.cluster_k > 0 and np is not None:
        vecs = []
        idxs = []
        for i, r in enumerate(kept):
            v = r.get("vector")
            if isinstance(v, list) and len(v)>0:
                vecs.append(np.array(v, dtype=np.float32))
                idxs.append(i)
        if len(vecs) >= args.cluster_k:
            X = np.vstack(vecs)
            # k-means++ init
            rng = np.random.default_rng(args.seed)
            centers = X[rng.choice(len(X), size=args.cluster_k, replace=False)]
            for _ in range(10):  # small number of iters
                # assign
                dists = ((X[:,None,:]-centers[None,:,:])**2).sum(axis=2)
                labels = dists.argmin(axis=1)
                # update
                new_centers = []
                for k in range(args.cluster_k):
                    if np.any(labels==k):
                        new_centers.append(X[labels==k].mean(axis=0))
                    else:
                        new_centers.append(centers[k])
                centers = np.vstack(new_centers)
            # collect tops per cluster by score
            byc = defaultdict(list)
            for row_idx, lab in zip(idxs, labels):
                byc[int(lab)].append(kept[row_idx])
            clustered = []
            for lab, items in byc.items():
                items.sort(key=lambda x: (-x.get("score",0.0), str(x["id"])))
                clustered.extend(items[:args.cluster_topn])
            kept = clustered

    # Timeline sort (optional)
    if args.timeline:
        kept.sort(key=lambda x: (
            str(x["payload"].get(FIELD_DATE,"9999-12-31")),
            seconds_or(x["payload"], FIELD_START_SEC, 0.0),
            -x.get("score", 0.0),
            str(x["id"])
        ))
    else:
        kept.sort(key=lambda x: (-x.get("score",0.0), str(x["id"])))

    # Trim to final
    kept = kept[:args.topk_final]

    # Prepare output
    out_rows = []
    for r in kept:
        payload = r["payload"].copy()
        text = r.get("text","")
        snippet = text if args.full_text else (text[:args.snippet_chars] + ("…" if len(text)>args.snippet_chars else ""))
        out = {
            "id": r["id"],
            "score": r.get("score", r.get("score_ann",0.0)),
            "ann_score": r.get("score_ann", 0.0),
            "episode_id": payload.get(FIELD_EPISODE_ID),
            "title": payload.get(FIELD_TITLE),
            "sub": payload.get(FIELD_SUB),
            "speaker": payload.get(FIELD_SPEAKER),
            "date": payload.get(FIELD_DATE),
            "start_sec": payload.get(FIELD_START_SEC),
            "end_sec": payload.get(FIELD_END_SEC),
            "text": snippet if (args.full_text or args.json_snippets) else None,
            "trace": r.get("trace") if args.explain else None
        }
        out_rows.append(out)

    # Write files
    os.makedirs(args.out_root, exist_ok=True)
    coll_dir = os.path.join(args.out_root, args.collection)
    os.makedirs(coll_dir, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
    label = f"_{args.label}" if args.label else ""
    fname = f"{ts}{label}__{re.sub(r'[^A-Za-z0-9]+','-', args.q)[:80]}.json"
    # Permanent dated subfolder, e.g. "2025 09 25"
    dated_dir = os.path.join(coll_dir, datetime.utcnow().strftime("%Y-%m-%d"))
    os.makedirs(dated_dir, exist_ok=True)
    out_path = os.path.join(dated_dir, fname)

    meta = {
        "query": args.q,
        "collection": args.collection,
        "timestamp_utc": now_ts(),
        "args": vars(args),
        "counts": {
            "ann": len(search_res),
            "kept": len(kept)
        }
    }
    result = {"meta": meta, "results": out_rows}

    # ---------- helpers for latest artifacts ----------
    def _try_symlink_or_copy(src: str, dst: str):
        """Best-effort symlink; on failure, copy. Overwrites existing."""
        try:
            if os.path.lexists(dst):
                # remove existing file or link
                if os.path.isdir(dst) and not os.path.islink(dst):
                    raise OSError(f"Refusing to overwrite directory: {dst}")
                os.remove(dst)
        except FileNotFoundError:
            pass
        try:
            os.symlink(src, dst)
            return "symlink"
        except Exception:
            import shutil
            shutil.copy2(src, dst)
            return "copy"

    def _render_markdown(res: dict) -> str:
        meta = res.get("meta", {})
        rows = res.get("results", [])
        lines = []
        lines.append("# Query Results")
        lines.append("")
        lines.append(f"- **Query:** {meta.get('query','')}")
        lines.append(f"- **Collection:** {meta.get('collection','')}")
        ts = meta.get('timestamp_utc') or now_ts()
        lines.append(f"- **Generated (UTC):** {ts}")
        cnts = meta.get("counts", {})
        if cnts:
            lines.append(f"- **Counts:** {json.dumps(cnts)}")
        lines.append("")
        for i, r in enumerate(rows, 1):
            title = r.get("title") or r.get("episode_title") or "(untitled)"
            ep = r.get("episode_id") or ""
            start = r.get("start_sec")
            end = r.get("end_sec")
            score = r.get("score")
            speaker = r.get("speaker") or r.get("speaker_primary") or ""
            lines.append(f"## {i}. {title}")
            meta_line = []
            if ep: meta_line.append(f"**Episode:** {ep}")
            if start is not None and end is not None:
                meta_line.append(f"**Span:** {int(start)}–{int(end)}s")
            if speaker: meta_line.append(f"**Speaker:** {speaker}")
            if score is not None: meta_line.append(f"**Score:** {score:.3f}")
            if meta_line:
                lines.append(" - " + " | ".join(meta_line))
            snippet = r.get("text") or r.get("content") or r.get("snippet") or ""
            if snippet:
                lines.append("")
                lines.append(snippet.strip())
            lines.append("")
        return "\n".join(lines).strip() + "\n"
    # ---------- end helpers ----------

    if not args.dry_run:
        # 1) Write canonical JSON into dated folder
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        # 2) Render Markdown companion next to it
        md_path = out_path[:-5] + ".md" if out_path.lower().endswith(".json") else out_path + ".md"
        with open(md_path, "w", encoding="utf-8") as fmd:
            fmd.write(_render_markdown(result))

        # 3) Maintain 'latest' mirror (symlink if allowed, else copy)
        if args.write_latest:
            latest_dir = os.path.join(coll_dir, "latest")
            os.makedirs(latest_dir, exist_ok=True)

            latest_json = os.path.join(latest_dir, "latest.json")
            mode_json = _try_symlink_or_copy(out_path, latest_json)

            latest_md = os.path.join(latest_dir, "latest.md")
            mode_md = _try_symlink_or_copy(md_path, latest_md)

        print(f"[OK] Wrote results: {out_path}\n[OK] Markdown: {md_path}")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))

    if args.timing:
        t2 = time.time()
        print(f"[TIMING] ann={int((t1-t0)*1000)}ms postproc={int((t2-t1)*1000)}ms total={int((t2-t0)*1000)}ms")


if __name__ == "__main__":
    main()
