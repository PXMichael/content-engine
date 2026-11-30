"""LLM judgment pass for clip candidates.

The deterministic scorer is fast but saturates on real episodes. This module
asks a local Ollama model to score the same candidates on hook, completeness,
standalone value, payoff, and whether the window starts clean. It is used by
engine.score_moments when a judge model is passed, and by judge_moments.py as
a standalone CLI.

No API cost: the default endpoint is a local Ollama server.
"""
from __future__ import annotations

import json
import os
import urllib.request
from typing import Any, Dict, List

OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
DEFAULT_MODEL = os.environ.get("CLIP_JUDGE_MODEL", "qwen3.5:4b-hermes")
BATCH = 4
MAX_CHARS = 500

SCHEMA = {
    "type": "object",
    "properties": {
        "scores": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "hook": {"type": "integer"},
                    "completeness": {"type": "integer"},
                    "standalone": {"type": "integer"},
                    "payoff": {"type": "integer"},
                    "starts_clean": {"type": "integer"},
                    "reason": {"type": "string"},
                },
                "required": ["id", "hook", "completeness", "standalone",
                             "payoff", "starts_clean", "reason"],
            },
        }
    },
    "required": ["scores"],
}

RUBRIC = """You are choosing short-form clips from a long podcast interview.
Score every candidate 1 to 5 on each line. 1 is bad, 5 is excellent.

hook: the first sentence opens with a specific claim, number, name, or vivid image.
  A transition like "so" or "as I said" scores 1.
completeness: a self-contained story or answer with no dangling references to
  something said outside the clip.
standalone: a viewer who never saw the full episode still gets the point.
payoff: there is a reveal, insight, or emotional beat, not just setup.
starts_clean: 5 if the window starts on a complete thought. 1 if it starts
  mid-sentence, mid-answer, or mid-question.

Return one row per candidate with the same id. Do not invent ids.
"""


def _post(path: str, payload: dict, timeout: int = 600, ollama_url: str = "") -> dict:
    base = (ollama_url or OLLAMA).rstrip("/")
    req = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def _candidate_block(cands: List[Dict[str, Any]]) -> str:
    lines = []
    for c in cands:
        text = " ".join(str(c.get("text", "")).split())[:MAX_CHARS]
        lines.append(f"[{c['id']}] ({c['duration']:.0f}s, {c['start']:.0f}-{c['end']:.0f})\n{text}")
    return "\n\n".join(lines)


def judge_batch(model: str, cands: List[Dict[str, Any]], title: str = "",
                ollama_url: str = "") -> Dict[str, Dict[str, Any]]:
    """Judge up to BATCH candidates, retrying any ids the model skipped.

    Small local models sometimes return a partial JSON object. Missing ids are
    re-asked once with an explicit list, so a batch never silently returns half
    the rows.
    """
    out: Dict[str, Dict[str, Any]] = {}
    pending = list(cands)
    for attempt in range(2):
        if not pending:
            break
        ids = [c["id"] for c in pending]
        user = (f"EPISODE: {title}\n\n" if title else "") + "CANDIDATES:\n\n" + _candidate_block(pending)
        user += (f"\n\nReturn exactly {len(ids)} rows, one for each id: "
                 + ", ".join(ids) + ". Every id needs a row.")
        if attempt:
            user += "\nReturn valid JSON only. Do not stop until every id has a row."
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": RUBRIC},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "think": False,
            "format": SCHEMA,
            "options": {"temperature": 0.1, "seed": 42, "num_ctx": 16384, "num_predict": 1200},
            "keep_alive": "10m",
        }
        try:
            r = _post("/api/chat", body, ollama_url=ollama_url)
            content = (r.get("message") or {}).get("content") or ""
            data = json.loads(content)
        except Exception:
            continue
        for row in data.get("scores", []):
            cid = str(row.get("id", "")).strip()
            if not cid or cid not in ids:
                continue
            vals = [int(row.get(k, 1)) for k in
                    ("hook", "completeness", "standalone", "payoff", "starts_clean")]
            vals = [max(1, min(5, v)) for v in vals]
            out[cid] = {
                "hook": vals[0],
                "completeness": vals[1],
                "standalone": vals[2],
                "payoff": vals[3],
                "starts_clean": vals[4],
                "total": sum(vals),
                "reason": str(row.get("reason", ""))[:200],
            }
        pending = [c for c in pending if c["id"] not in out]
    return out


def judge_candidates(model: str, cands: List[Dict[str, Any]], title: str = "",
                     ollama_url: str = "", batch: int = BATCH) -> Dict[str, Dict[str, Any]]:
    """Judge all candidates in batches, then retry any ids still missing."""
    out: Dict[str, Dict[str, Any]] = {}
    for i in range(0, len(cands), batch):
        out.update(judge_batch(model, cands[i:i + batch], title, ollama_url))
    missing = [c for c in cands if c["id"] not in out]
    if missing:
        out.update(judge_batch(model, missing, title, ollama_url))
    return out


PAIRWISE_PASSES = 2

PAIR_RUBRIC = """You are choosing between two short clips from the same podcast interview.
Judge hook, completeness, standalone value, and payoff.
A clip that starts mid-thought is weaker unless the story is exceptional.
Return the id of the stronger clip."""


def _pair_schema(a_id: str, b_id: str) -> dict:
    return {
        "type": "object",
        "properties": {
            "winner": {"type": "string", "enum": [a_id, b_id]},
            "reason": {"type": "string"},
        },
        "required": ["winner", "reason"],
    }


def compare_pair(model: str, a: Dict[str, Any], b: Dict[str, Any], title: str = "",
                 ollama_url: str = "") -> str:
    """Ask the model which of two clips is stronger. Returns the winning id."""
    text_a = " ".join(str(a.get("text", "")).split())[:MAX_CHARS]
    text_b = " ".join(str(b.get("text", "")).split())[:MAX_CHARS]
    user = ((f"EPISODE: {title}\n\n" if title else "")
            + f"CLIP A [{a['id']}]:\n{text_a}\n\nCLIP B [{b['id']}]:\n{text_b}")
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": PAIR_RUBRIC},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "think": False,
        "format": _pair_schema(a["id"], b["id"]),
        "options": {"temperature": 0.1, "seed": 42, "num_ctx": 8192, "num_predict": 200},
        "keep_alive": "10m",
    }
    r = _post("/api/chat", body, ollama_url=ollama_url)
    content = (r.get("message") or {}).get("content") or ""
    data = json.loads(content)
    winner = str(data.get("winner", "")).strip()
    if winner not in (a["id"], b["id"]):
        raise ValueError(f"pairwise winner {winner!r} is not {a['id']} or {b['id']}")
    return winner


def rank_pairwise(model: str, cands: List[Dict[str, Any]], title: str = "",
                  passes: int = PAIRWISE_PASSES, ollama_url: str = "") -> Dict[str, int]:
    """Round-robin every pair, swapping order each pass, and count wins.

    Swapping order controls position bias: a model that always picks the first
    clip gives one win to each side instead of distorting the ranking.
    Failed comparisons are skipped, so a partial outage degrades to the
    absolute ranking instead of raising.
    """
    wins: Dict[str, int] = {c["id"]: 0 for c in cands}
    for i, a in enumerate(cands):
        for b in cands[i + 1:]:
            for p in range(max(1, passes)):
                first, second = (a, b) if p % 2 == 0 else (b, a)
                try:
                    winner = compare_pair(model, first, second, title, ollama_url)
                except Exception:
                    continue
                if winner in wins:
                    wins[winner] += 1
    return wins
