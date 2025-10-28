# answer.py
import os, re, argparse, json
from typing import Optional, List, Dict, Any

from query import RAGRetriever
import tiktoken

# OpenAI SDK (>=1.0)
from openai import OpenAI
client = OpenAI()

# ---- Model & context configuration ----
DEFAULT_MODEL = "gpt-5"  # hard default if nothing else is provided
DEFAULT_MODEL_LIMIT = 128000  # conservative default if none provided

# We'll resolve these at runtime after parsing args

enc = tiktoken.get_encoding("cl100k_base")

def tok_estimate(text: str) -> int:
    return len(enc.encode(text))

def llm_call(model: str, system: str, user: str,
             max_tokens: int = 1200, temperature: float = 0.2) -> str:
    """Single chat completion call."""
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()

def fmt_passage(p: Dict[str, Any]) -> str:
    t0 = int(p.get("start_sec") or 0)
    mm, ss = divmod(t0, 60)
    stamp = f"{mm:02d}:{ss:02d}"
    title = p.get("episode_title") or p.get("episode_id", "episode")
    speaker = p.get("speaker")
    return f"[{title} • {speaker} • {stamp}]\n{p['text']}"

def build_direct_prompt(question: str, passages: List[Dict[str, Any]]) -> str:
    body = "\n\n".join(fmt_passage(p) for p in passages)
    return f"""You are compiling an evidence-grounded answer.

QUESTION:
{question}

INSTRUCTIONS:
- Use only the provided excerpts as evidence.
- Synthesize a clear answer with bullets/sub-headings.
- After any claim, cite like [episode_title • speaker • mm:ss].
- Include a short "Key citations" list at the end.

EXCERPTS:
{body}
"""

def build_map_prompt(question: str, passages: List[Dict[str, Any]]) -> str:
    body = "\n\n".join(fmt_passage(p) for p in passages)
    return f"""Create concise notes answering:
"{question}"

Rules:
- Summarize only what is supported by the excerpts.
- Deduplicate, group by theme.
- After each bullet, append a citation [episode_title • speaker • mm:ss].

EXCERPTS:
{body}
"""

def build_reduce_prompt(question: str, notes_list: List[str]) -> str:
    joined = "\n\n---\n\n".join(notes_list)
    return f"""Combine the notes below into a single coherent answer to:
"{question}"

Rules:
- Organize by themes; keep only supported claims.
- Preserve citations exactly in-line.
- End with a compact "Key citations" section (5–12 items).

NOTES:
{joined}
"""

class HybridAnswerer:
    def __init__(self, collection: Optional[str] = None,
                 model: Optional[str] = None,
                 model_limit_tokens: Optional[int] = None):
        """
        collection: Qdrant collection name to search
        model: OpenAI model name (e.g. 'gpt-5', 'gpt-5-mini'); defaults resolved by caller
        model_limit_tokens: context window used for sizing decisions
        """
        self.rag = RAGRetriever(collection=collection)
        self.model = model or DEFAULT_MODEL
        self.model_limit = int(model_limit_tokens or DEFAULT_MODEL_LIMIT)

    def answer(self, question: str,
               speaker: Optional[str] = None,
               episode_id: Optional[str] = None,
               date_from: Optional[str] = None,
               date_to: Optional[str] = None,
               evidence_budget: str = "standard"  # "brief" | "standard" | "exhaustive"
               ) -> Dict[str, Any]:

        # Budgets: (vector recall, final passages after rerank/MMR)
        budgets = {
            "brief": (200, 30),
            "standard": (400, 60),
            "exhaustive": (800, 100)
        }
        _, final_budget = budgets.get(evidence_budget, budgets["standard"])

        # ---- Retrieve evidence
        res = self.rag.search(question, speaker=speaker, episode_id=episode_id,
                              date_from=date_from, date_to=date_to)
        candidates = res.get("candidates_count", 0)
        collection = res.get("collection")
        passages_all = res.get("passages", [])
        passages = passages_all[:final_budget] if len(passages_all) > final_budget else passages_all

        # ---- Choose direct vs map-reduce based on token estimate
        direct_prompt = build_direct_prompt(question, passages)
        tok_in = tok_estimate(direct_prompt) + 1200  # reserve headroom for output

        if tok_in < self.model_limit * 0.7:
            mode = "direct"
            answer_markdown = llm_call(self.model,
                                       "Return a precise, well-cited synthesis.",
                                       direct_prompt,
                                       max_tokens=1200)
        else:
            mode = "map-reduce"
            # Map stage: small-batch notes
            notes = []
            batch_size = 20
            for i in range(0, len(passages), batch_size):
                chunk = passages[i:i + batch_size]
                map_prompt = build_map_prompt(question, chunk)
                note = llm_call(self.model,
                                "Create faithful notes.",
                                map_prompt,
                                max_tokens=600)
                notes.append(note)
            # Reduce stage: synthesize
            reduce_prompt = build_reduce_prompt(question, notes)
            answer_markdown = llm_call(self.model,
                                       "Synthesize faithfully.",
                                       reduce_prompt,
                                       max_tokens=1200)

        # ---- Extract a few key citations (best-effort)
        bracketed = re.findall(r"\[([^\[\]]+?)\]", answer_markdown)
        key_citations = []
        seen = set()
        for c in bracketed:
            parts = [s.strip() for s in c.split("•")]
            if len(parts) != 3:
                continue
            title, spk, stamp = parts
            if (title, spk, stamp) in seen:
                continue
            seen.add((title, spk, stamp))
            match = next((p for p in passages if (p.get("episode_title") == title and p.get("speaker") == spk)), None)
            key_citations.append({
                "episode_title": title,
                "speaker": spk,
                "episode_date": match.get("episode_date") if match else None,
                "start_sec": match.get("start_sec") if match else None,
                "link": (match.get("episode_url") + f"?t={int(match.get('start_sec') or 0)}") if (match and match.get("episode_url")) else None
            })
            if len(key_citations) >= 12:
                break

        return {
            "mode_used": mode,
            "model_used": self.model,
            "question": question,
            "collection": collection,
            "filters": {
                "speaker": speaker,
                "episode_id": episode_id,
                "date_from": date_from,
                "date_to": date_to
            },
            "recall": {
                "candidates": candidates,
                "kept_after_rerank_mmr": len(passages)
            },
            "tokens": {
                "estimate_input": tok_in,
                "model_limit": self.model_limit
            },
            "answer_markdown": answer_markdown,
            "key_citations": key_citations,
            "passages_used": passages
        }

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Hybrid RAG answerer (direct vs map-reduce) with model override.")
    ap.add_argument("--q", required=True, help="Question")
    ap.add_argument("--speaker", default=None, help="Speaker filter")
    ap.add_argument("--episode_id", default=None, help="Episode ID filter")
    ap.add_argument("--date_from", default=None, help="Start date (YYYY-MM-DD)")
    ap.add_argument("--date_to", default=None, help="End date (YYYY-MM-DD)")
    ap.add_argument("--budget", default="standard", choices=["brief","standard","exhaustive"],
                    help="Evidence budget (affects passages kept)")
    ap.add_argument("--collection", default=os.getenv("QDRANT_COLLECTION", "media_v1"),
                    help="Qdrant collection to query (overrides env if provided)")

    # New: model and (optional) model limit overrides
    ap.add_argument(
        "--model",
        default=os.getenv("LONG_CONTEXT_MODEL", DEFAULT_MODEL),
        help=f"OpenAI model to use (default: env LONG_CONTEXT_MODEL or '{DEFAULT_MODEL}')"
    )
    ap.add_argument(
        "--model_limit",
        type=int,
        default=int(os.getenv("MODEL_LIMIT_TOKENS", DEFAULT_MODEL_LIMIT)),
        help=f"Approx context window for sizing (default: env MODEL_LIMIT_TOKENS or {DEFAULT_MODEL_LIMIT})"
    )

    args = ap.parse_args()

    # Instantiate with chosen settings
    ha = HybridAnswerer(
        collection=args.collection,
        model=args.model,
        model_limit_tokens=args.model_limit
    )

    out = ha.answer(
        args.q,
        speaker=args.speaker,
        episode_id=args.episode_id,
        date_from=args.date_from,
        date_to=args.date_to,
        evidence_budget=args.budget
    )

    # Pretty print + save JSON
    mode = out["mode_used"]
    kept = out["recall"]["kept_after_rerank_mmr"]
    est = out["tokens"]["estimate_input"]
    limit = out["tokens"]["model_limit"]
    print(f"Collection: {out.get('collection')}")
    print(f"Model: {out.get('model_used')}")
    print(f"Mode: {mode}   (kept: {kept})   Tokens≈{est} / Limit {limit}")
    print(f"Filters: {out['filters']}")
    print("─" * 64)
    print(out["answer_markdown"])
    with open("last_answer.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\nSaved → last_answer.json")
