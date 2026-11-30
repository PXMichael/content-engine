"""Compare Content Engine's keyword ranking with an LLM judgment pass.

The deterministic scorer is fast but saturates on real episodes: every candidate
lands on nearly the same total, so the "top 6" is effectively arbitrary. This
CLI keeps the deterministic scorer as the candidate generator, adds a local
model judgment pass from judge.py, and prints both rankings side by side.

Usage:
    python judge_moments.py --url https://youtu.be/qgYFG7lFWpQ
    python judge_moments.py --transcript path/to/transcript.json --pool 24
    python judge_moments.py --url ... --model qwen3.5:4b-hermes --count 6

The model runs on a local Ollama server by default, so there is no API cost.
Results are written next to the transcript as judge_<video_id>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine  # noqa: E402
import judge as judge_mod  # noqa: E402


def _fmt(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("--transcript")
    ap.add_argument("--model", default=judge_mod.DEFAULT_MODEL)
    ap.add_argument("--pool", type=int, default=24, help="candidates to generate and judge")
    ap.add_argument("--count", type=int, default=6, help="top clips to show")
    ap.add_argument("--min-score", type=float, default=None,
                    help="minimum judge score to keep a clip (default 18 on the 25 scale)")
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

    verdicts: dict[str, dict] = {}
    failures = []
    for i in range(0, len(pool), judge_mod.BATCH):
        batch = pool[i:i + judge_mod.BATCH]
        try:
            verdicts.update(judge_mod.judge_batch(args.model, batch, title))
            print(f"  judged {min(i + judge_mod.BATCH, len(pool))}/{len(pool)}", flush=True)
        except Exception as e:  # noqa: BLE001
            failures.append(f"batch {i // judge_mod.BATCH + 1}: {e}")
            print(f"  batch {i // judge_mod.BATCH + 1} failed: {e}", flush=True)

    floor = engine.JUDGE_MIN_SCORE if args.min_score is None else float(args.min_score)
    for c in pool:
        c["judge"] = verdicts.get(c["id"])
        if c["judge"] and not c.get("clean_start", True):
            c["judge"]["clean_penalty"] = 2
            c["judge"]["total"] = max(1, c["judge"]["total"] - 2)

    kw_rank = sorted(pool, key=lambda c: c.get("total", 0), reverse=True)
    judged = [c for c in pool if c.get("judge") and c["judge"]["total"] >= floor]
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
    print(f"floor: {floor}/25 | judged kept: {len(judge_rank)}/{len(pool)}")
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
