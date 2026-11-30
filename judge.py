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
