"""Judge clip moments with a local model, then compare against keyword scoring.

Content Engine's built-in scorer is deterministic and fast, but on real episodes
it saturates: every candidate lands on the same total, so the "top 6" is
effectively arbitrary. This script keeps the deterministic scorer as the
candidate generator and adds an LLM judgment pass on top, then prints both
rankings side by side.

Usage:
    python judge_moments.py --url https://youtu.be/qgYFG7lFWpQ
    python judge_moments.py --transcript path/to/transcript.json --pool 24
    python judge_moments.py --url ... --model qwen3.5:4b-hermes --count 6

The model runs on a local Ollama server by default, so there is no API cost.
Output is written next to the transcript as judge_<video_id>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine  # noqa: E402

OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
BATCH = 6
MAX_CHARS = 700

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


def _post(path: str, payload: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(
        OLLAMA + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def _candidate_block(cands: list[dict]) -> str:
    lines = []
    for c in cands:
        text = " ".join(str(c.get("text", "")).split())[:MAX_CHARS]
        lines.append(f"[{c['id']}] ({c['duration']:.0f}s, {c['start']:.0f}-{c['end']:.0f})\n{text}")
    return "\n\n".join(lines)


def judge_batch(model: str, cands: list[dict], title: str = "") -> dict[str, dict]:
    user = (f"EPISODE: {title}\n\n" if title else "") + "CANDIDATES:\n\n" + _candidate_block(cands)
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": RUBRIC},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "think": False,
        "format": SCHEMA,
        "options": {"temperature": 0.1, "num_ctx": 16384, "num_predict": 1200},
        "keep_alive": "10m",
    }
    r = _post("/api/chat", body)
    content = (r.get("message") or {}).get("content") or ""
    data = json.loads(content)
    out = {}
    for row in data.get("scores", []):
        cid = str(row.get("id", "")).strip()
        if not cid:
            continue
        vals = [int(row.get(k, 1)) for k in ("hook", "completeness", "standalone", "payoff", "starts_clean")]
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
    return out


def _fmt(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("--transcript")
    ap.add_argument("--model", default="qwen3.5:4b-hermes")
    ap.add_argument("--pool", type=int, default=24, help="candidates to generate and judge")
    ap.add_argument("--count", type=int, default=6, help="top clips to show")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if not args.url and not args.transcript:
        ap.error("pass --url or --transcript")

    title = ""
    video_id = "local"
    if args.url:
        t = engine.fetch_transcript(args.url)
        segments = t["segments"]
        title = t.get("title", "")
        video_id = t.get("video_id", "video")
    else:
        with open(args.transcript, encoding="utf-8") as f:
            data = json.load(f)
        segments = data.get("segments") if isinstance(data, dict) else data
        if isinstance(data, dict):
            title = data.get("title", "")
            video_id = data.get("video_id", "local")

    pool = engine.score_moments(segments, 50, 90, args.pool, 60)
    print(f"generated {len(pool)} keyword candidates from {len(segments)} segments", flush=True)

    judge: dict[str, dict] = {}
    failures = []
    for i in range(0, len(pool), BATCH):
        batch = pool[i:i + BATCH]
        try:
            judge.update(judge_batch(args.model, batch, title))
            print(f"  judged {min(i + BATCH, len(pool))}/{len(pool)}", flush=True)
        except Exception as e:  # noqa: BLE001
            failures.append(f"batch {i // BATCH + 1}: {e}")
            print(f"  batch {i // BATCH + 1} failed: {e}", flush=True)

    for c in pool:
        c["judge"] = judge.get(c["id"])

    kw_rank = sorted(pool, key=lambda c: c.get("total", 0), reverse=True)
    judged = [c for c in pool if c.get("judge")]
    judge_rank = sorted(judged, key=lambda c: (c["judge"]["total"], c.get("total", 0)), reverse=True)

    print()
    print(f"{'KEYWORD RANK (current engine)':<46}JUDGE RANK ({args.model})")
    print("-" * 100)
    for i in range(args.count):
        k = kw_rank[i] if i < len(kw_rank) else None
        j = judge_rank[i] if i < len(judge_rank) else None
        left = (f"{i+1}. {k['id']} {k.get('total', 0)}/21 {k['duration']:.0f}s {_fmt(k['start'])}" if k else "")
        right = (f"{i+1}. {j['id']} {j['judge']['total']}/25 {j['duration']:.0f}s {_fmt(j['start'])}"
                 if j else "")
        print(f"{left:<46}{right}")

    kw_ids = {c["id"] for c in kw_rank[:args.count]}
    j_ids = {c["id"] for c in judge_rank[:args.count]}
    print()
    print(f"overlap in top {args.count}: {len(kw_ids & j_ids)}/{args.count}")
    if failures:
        print("judge failures:", "; ".join(failures))

    print()
    print("JUDGE TOP PICKS")
    for c in judge_rank[:args.count]:
        j = c["judge"]
        print(f"{c['id']} {j['total']}/25 h{j['hook']} c{j['completeness']} s{j['standalone']} "
              f"p{j['payoff']} clean{j['starts_clean']} | {_fmt(c['start'])} | "
              f"{' '.join(c['text'].split())[:110]}")

    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.transcript or __file__)),
                                   f"judge_{video_id}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"video_id": video_id, "title": title, "model": args.model,
                   "keyword": [{"id": c["id"], "total": c.get("total"), "start": c["start"],
                                "end": c["end"], "text": c["text"][:600]} for c in kw_rank],
                   "judge": [{"id": c["id"], **c["judge"]} for c in judge_rank],
                   "failures": failures}, f, indent=2, ensure_ascii=False)
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
