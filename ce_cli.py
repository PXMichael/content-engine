#!/usr/bin/env python3
"""Content Engine command line.

The same engine the Hermes plugin uses (engine.py), exposed for Claude Code
and stand-alone use. Every subcommand prints JSON to stdout, except `doctor`
which prints a health table unless --json is passed.

Work dir: CE_HOME (default ~/.content-engine).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

os.environ.setdefault("CE_HOME", str(Path.home() / ".content-engine"))

import engine  # noqa: E402


def _version() -> str:
    try:
        for line in (HERE / "plugin.yaml").read_text(encoding="utf-8").splitlines():
            if line.startswith("version:"):
                return line.split(":", 1)[1].strip().strip('"').strip("'")
    except OSError:
        pass
    return "0.0.0"


def _emit(obj, pretty: bool = False) -> None:
    json.dump(obj, sys.stdout, ensure_ascii=False, indent=2 if pretty else None)
    sys.stdout.write("\n")
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tool_version(path: str, flag: str) -> str:
    try:
        r = subprocess.run([path, flag], capture_output=True, text=True, timeout=20)
        lines = (r.stdout or r.stderr or "").strip().splitlines()
        return lines[0][:80] if lines else ""
    except Exception:
        return ""


def _load_segments_file(path: str):
    data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("segments") or []
    if not isinstance(data, list) or not data:
        raise ValueError("transcript has no segments: " + str(path))
    return data


def _load_clips(spec: str):
    s = (spec or "").strip()
    if not s:
        raise ValueError("--clips is required")
    if s.startswith("["):
        data = json.loads(s)
    else:
        p = Path(s).expanduser()
        if not p.exists():
            raise ValueError("clips file not found: " + spec)
        data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("clips") or []
    if not isinstance(data, list) or not data:
        raise ValueError("clips must be a non-empty JSON list of {label, orientation, start, end}")
    return data


def _clip_public(c: dict) -> dict:
    return {
        "id": c.get("id"),
        "start": c.get("start"),
        "end": c.get("end"),
        "duration": c.get("duration"),
        "scores": c.get("scores"),
        "total": c.get("total"),
        "clean_start": c.get("clean_start"),
        "expanded_seconds": c.get("expanded_seconds", 0.0),
        "judge": c.get("judge"),
        "text": (c.get("text") or "")[:1200],
    }


def _export_dest(results: list, dest: str) -> None:
    """Copy finished clips and their subtitle files to a user-visible folder."""
    d = Path(dest).expanduser().resolve()
    d.mkdir(parents=True, exist_ok=True)
    for r in results:
        src = r.get("output")
        if not src:
            continue
        p = Path(src)
        if not p.exists():
            continue
        target = d / p.name
        shutil.copy2(p, target)
        r["dest_path"] = str(target)
        srt = p.with_suffix(".srt")
        if srt.exists():
            shutil.copy2(srt, d / srt.name)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_doctor(args):
    checks = {}
    for name, flag in (("yt-dlp", "--version"), ("ffmpeg", "-version"), ("ffprobe", "-version")):
        path = shutil.which(name)
        checks[name] = {
            "found": bool(path),
            "path": path or "",
            "version": _tool_version(path, flag) if path else "",
        }
    optional = {}
    for module in ("cv2", "youtube_transcript_api", "faster_whisper"):
        try:
            mod = __import__(module)
            optional[module] = {"installed": True, "version": str(getattr(mod, "__version__", ""))}
        except Exception:
            optional[module] = {"installed": False, "version": ""}

    work = engine._plugin_work_dir()
    writable = False
    try:
        probe = work / ".write-probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        writable = True
    except OSError:
        writable = False

    missing = [n for n in ("yt-dlp", "ffmpeg") if not checks[n]["found"]]
    ok = not missing and writable
    hints = []
    if sys.platform.startswith("win"):
        ids = {"yt-dlp": "yt-dlp.yt-dlp", "ffmpeg": "Gyan.FFmpeg"}
        hints = [f"winget install -e --id {ids[m]}" for m in missing]
    elif sys.platform == "darwin":
        hints = [f"brew install {m}" for m in missing]
    else:
        hints = [f"sudo apt install {m}" for m in missing]

    payload = {
        "ok": ok,
        "version": _version(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "work_dir": str(work),
        "writable": writable,
        "checks": checks,
        "optional": optional,
        "install_hint": hints,
    }
    if args.json:
        return (0 if ok else 1), payload

    print("Content Engine " + payload["version"])
    print("python   " + payload["python"] + "  (" + payload["python_executable"] + ")")
    print("workdir  " + payload["work_dir"] + ("" if writable else "  [NOT writable]"))
    for name in ("yt-dlp", "ffmpeg", "ffprobe"):
        c = checks[name]
        print(f"{name:<8} " + ("ok   " + c["version"] if c["found"] else "MISSING"))
    print("optional " + ", ".join(k + (" yes" if v["installed"] else " no") for k, v in optional.items()))
    if hints:
        print("install  " + " ; ".join(hints))
    return (0 if ok else 1), None


def cmd_fetch(args):
    t = engine.fetch_transcript(args.url, out_dir=args.out_dir)
    out = {k: v for k, v in t.items() if k != "segments"}
    out["preview"] = t["segments"][:5]
    return 0, out


def cmd_score(args):
    segments = _load_segments_file(args.transcript)
    clips = engine.score_moments(
        segments,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        target_duration=args.target_duration,
        count=args.count,
        stride=args.stride,
        judge_model=args.judge_model,
        judge_pool=args.judge_pool,
        title=args.title,
        min_score=args.min_score,
        pairwise=args.pairwise,
        pairwise_pool=args.pairwise_pool,
    )
    return 0, [_clip_public(c) for c in clips]


def cmd_copy(args):
    if args.text is not None:
        text = args.text
    else:
        text = Path(args.text_file).expanduser().read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError("clip text is empty")
    platforms = [p.strip() for p in (args.platforms or "x,facebook,shorts,tiktok,instagram").split(",") if p.strip()]
    res = engine.write_copy(text, platforms=platforms, url=args.url or "", title=args.title or "")
    return 0, res


def cmd_text(args):
    segs = _load_segments_file(args.transcript)
    parts = []
    for s in segs:
        st = float(s.get("start", 0))
        en = st + float(s.get("duration", 0))
        if en <= args.start:
            continue
        if st >= args.end:
            break
        t = (s.get("text") or "").strip()
        if t:
            parts.append(t)
    return 0, {
        "start": args.start,
        "end": args.end,
        "segments": len(parts),
        "text": " ".join(parts).strip(),
    }


def cmd_download(args):
    url = engine.validate_video_url(args.url)
    vid = engine.video_id(url)
    if args.out:
        p = Path(args.out).expanduser()
        if p.suffix.lower() != ".mp4":
            dest = (p / (vid + ".mp4")).resolve()
        else:
            dest = p.resolve()
    else:
        dest = Path(engine._resolve_out_dir(None)) / (vid + ".mp4")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return 0, {"video_id": vid, "path": str(dest), "cached": True,
                   "size_mb": round(dest.stat().st_size / 1048576, 2)}

    h = int(args.max_height)
    fmt = (
        f"bestvideo[height<={h}][ext=mp4]+bestaudio[ext=m4a]"
        f"/best[height<={h}][ext=mp4]/best"
    )
    cmd = [engine._ytdlp(), "-f", fmt, "--no-playlist", "--merge-output-format", "mp4",
           "-o", str(dest), "--", url]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if r.returncode != 0 or not dest.exists():
        raise RuntimeError("yt-dlp download failed: " + (r.stderr[-400:] or "no output file"))
    return 0, {"video_id": vid, "path": str(dest), "cached": False,
               "size_mb": round(dest.stat().st_size / 1048576, 2)}


def cmd_cut(args):
    clips = _load_clips(args.clips)
    video = Path(args.video).expanduser().resolve()
    if not video.exists():
        raise ValueError("video not found: " + str(video))
    segments = _load_segments_file(args.transcript) if args.transcript else None
    results = engine.cut_clips(
        str(video),
        clips,
        out_dir=args.out_dir,
        segments=segments,
        subs=not args.no_subs,
        face_crop=not args.no_face_crop,
        verify=not args.no_verify,
    )
    if args.dest:
        _export_dest(results, args.dest)
    return 0, results


def cmd_run(args):
    platforms = [p.strip() for p in (args.platforms or "x,facebook,shorts,tiktok,instagram").split(",") if p.strip()]
    res = engine.run(
        args.url,
        count=args.count,
        platforms=platforms,
        out_dir=args.out_dir,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        target_duration=args.target_duration,
        published_url=args.published_url or "",
        judge_model=args.judge_model,
        judge_pool=args.judge_pool,
        min_score=args.min_score,
        pairwise=args.pairwise,
        pairwise_pool=args.pairwise_pool,
    )
    return 0, res


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def _scoring_args(p):
    p.add_argument("--count", type=int, default=6, help="How many clips to return")
    p.add_argument("--min-duration", type=float, default=50.0, help="Minimum clip length in seconds")
    p.add_argument("--max-duration", type=float, default=90.0, help="Maximum clip length in seconds")
    p.add_argument("--target-duration", type=float, default=None, help="Fixed clip length; omit to vary with score")
    p.add_argument("--stride", type=float, default=60.0, help="Candidate spacing in seconds")
    p.add_argument("--judge-model", default="", help="Local Ollama model name for LLM re-ranking")
    p.add_argument("--judge-pool", type=int, default=24, help="How many candidates the judge sees")
    p.add_argument("--min-score", type=float, default=None, help="Minimum score to keep a clip")
    p.add_argument("--no-pairwise", dest="pairwise", action="store_false", default=True,
                   help="Skip the pairwise ordering round")
    p.add_argument("--pairwise-pool", type=int, default=8, help="How many finalists enter the pairwise round")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ce", description="Content Engine: long video in, scored clips and copy out")
    ap.add_argument("--version", action="version", version="content-engine " + _version())
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("doctor", help="Check python, yt-dlp, ffmpeg and the work dir")
    p.add_argument("--json", action="store_true")
    p.add_argument("--pretty", action="store_true")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("fetch", help="Fetch the transcript and metadata for a YouTube video")
    p.add_argument("url")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--pretty", action="store_true")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("score", help="Score transcript segments and return top non-overlapping clips")
    p.add_argument("--transcript", required=True, help="Path to transcript.json from fetch")
    p.add_argument("--title", default="")
    p.add_argument("--pretty", action="store_true")
    _scoring_args(p)
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("copy", help="Draft per-platform copy from a clip transcript")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--text", default=None, help="Clip transcript text")
    g.add_argument("--text-file", default=None, help="File holding the clip transcript text")
    p.add_argument("--platforms", default="x,facebook,shorts,tiktok,instagram")
    p.add_argument("--url", default="", help="PUBLISHED clip URL; omit before publishing")
    p.add_argument("--title", default="")
    p.add_argument("--pretty", action="store_true")
    p.set_defaults(func=cmd_copy)

    p = sub.add_parser("text", help="Full spoken text between two timestamps")
    p.add_argument("--transcript", required=True)
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--end", type=float, required=True)
    p.add_argument("--pretty", action="store_true")
    p.set_defaults(func=cmd_text)

    p = sub.add_parser("download", help="Download the source video with yt-dlp")
    p.add_argument("url")
    p.add_argument("--out", default=None, help="Output .mp4 path or folder")
    p.add_argument("--max-height", type=int, default=1080)
    p.add_argument("--pretty", action="store_true")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("cut", help="Cut clips with ffmpeg, subtitles, vertical crop and verification")
    p.add_argument("--video", required=True, help="Path to the source mp4")
    p.add_argument("--clips", required=True, help="Path to clips.json, or an inline JSON list")
    p.add_argument("--transcript", default=None, help="transcript.json for subtitle timing")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--dest", default=None, help="Copy finished clips and .srt files to this folder")
    p.add_argument("--no-subs", action="store_true")
    p.add_argument("--no-face-crop", action="store_true")
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--pretty", action="store_true")
    p.set_defaults(func=cmd_cut)

    p = sub.add_parser("run", help="Fetch, score and draft copy in one call")
    p.add_argument("url")
    p.add_argument("--platforms", default="x,facebook,shorts,tiktok,instagram")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--published-url", default="")
    p.add_argument("--pretty", action="store_true")
    _scoring_args(p)
    p.set_defaults(func=cmd_run)

    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    pretty = bool(getattr(args, "pretty", False))
    try:
        code, payload = args.func(args)
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        _emit({"error": str(e)}, pretty)
        return 1
    if payload is not None:
        _emit(payload, pretty)
    return code


if __name__ == "__main__":
    sys.exit(main())
