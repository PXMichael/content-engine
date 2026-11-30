"""Content Engine core.

Fetch a YouTube transcript, score clip moments, write per-platform social
copy, and cut clips with ffmpeg. No API keys, no model tokens. yt-dlp and
ffmpeg are found on PATH with shutil.which. Every URL is restricted to
YouTube hosts and every output path is confined to the plugin work dir.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tool discovery and safety boundaries
# ---------------------------------------------------------------------------


def _find_tool(name: str) -> str:
    """Locate a helper binary on PATH. No machine-specific absolute paths."""
    path = shutil.which(name)
    if not path:
        raise RuntimeError(
            f"{name} was not found. Install {name} and make sure it is on PATH."
        )
    return path


def _ytdlp() -> str:
    return _find_tool("yt-dlp")


def _ffmpeg() -> str:
    return _find_tool("ffmpeg")


_ALLOWED_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def validate_video_url(url: str) -> str:
    """Return a normalized YouTube URL, or raise ValueError.

    Only https URLs on YouTube's own hosts are accepted. A leading '-' is
    rejected so the value can never be parsed as a yt-dlp option, and any
    userinfo or port is rejected so the authority cannot be redirected.
    """
    if not isinstance(url, str):
        raise ValueError("url must be a string")
    u = url.strip()
    if not u or u.startswith("-"):
        raise ValueError("invalid url: must not be empty or start with '-'")
    p = urlparse(u)
    if p.scheme != "https":
        raise ValueError("invalid url: https is required")
    host = (p.hostname or "").lower()
    if host not in _ALLOWED_HOSTS:
        raise ValueError(f"invalid url: {host!r} is not a YouTube host")
    if p.username or p.password or p.port:
        raise ValueError("invalid url: unexpected credentials or port")
    return u


def _hermes_home() -> Path:
    try:
        import hermes_constants
        return Path(hermes_constants.get_hermes_home())
    except Exception:
        pass
    env = os.environ.get("HERMES_HOME")
    if env:
        return Path(env)
    local = os.environ.get("LOCALAPPDATA")
    if local:
        return Path(local) / "hermes"
    return Path.home() / ".hermes"


def _plugin_work_dir() -> Path:
    base = (_hermes_home() / "plugin-data" / "content-engine").resolve()
    base.mkdir(parents=True, exist_ok=True)
    return base


def _resolve_out_dir(out_dir: Optional[str]) -> str:
    """Confine every output path to the plugin work dir.

    Absolute paths are allowed only when they already resolve inside the work
    dir. Traversal ('..') and outside-absolute paths are rejected, so a label
    or out_dir can never write .srt/.mp4 files elsewhere on the machine.
    """
    base = _plugin_work_dir()
    if not out_dir:
        return str(Path(tempfile.mkdtemp(prefix="content-engine-", dir=str(base))))
    requested = Path(str(out_dir))
    if not requested.is_absolute():
        requested = base / requested
    resolved = requested.resolve()
    try:
        resolved.relative_to(base)
    except ValueError:
        raise ValueError(
            "out_dir must resolve inside the plugin work dir: " + str(base)
        )
    resolved.mkdir(parents=True, exist_ok=True)
    return str(resolved)


def _safe_label(label: Any) -> str:
    """Limit a clip label to [A-Za-z0-9_-] so it cannot escape or inject."""
    s = str(label or "clip")
    if not _SAFE_NAME_RE.fullmatch(s):
        raise ValueError(
            "label must contain only letters, digits, '_' or '-' (got " + repr(s) + ")"
        )
    return s


def _escape_filter_path(path: str) -> str:
    """Escape a filename for an ffmpeg filter argument."""
    out = []
    for ch in path:
        if ch in ("\\", ":", "'", "[", "]", ",", ";"):
            out.append("\\")
        out.append(ch)
    return "".join(out)


# ---------------------------------------------------------------------------
# Transcript
# ---------------------------------------------------------------------------

_VIDEO_ID_RE = re.compile(r"(?:v=|youtu\.be/|/shorts/|/embed/)([A-Za-z0-9_-]{11})")


def video_id(url: str) -> str:
    m = _VIDEO_ID_RE.search(url)
    return m.group(1) if m else url.strip()


def _strip_vtt(s: str) -> str:
    s = re.sub(r"<[^>]+>", "", s)
    return (s.replace("&amp;", "&").replace("&lt;", "<")
             .replace("&gt;", ">").replace("&nbsp;", " ")).strip()


def _parse_vtt(path: str) -> List[Dict[str, Any]]:
    """Parse YouTube VTT, handling both plain captions and auto-caption
    rolling cues (which repeat the previous line plus new karaoke-tagged words).
    """
    with open(path, encoding="utf-8") as f:
        content = f.read()
    segments: List[Dict[str, Any]] = []
    prev_text = ""
    for block in re.split(r"\n\s*\n", content):
        lines = block.strip().split("\n")
        if len(lines) < 2:
            continue
        timing_idx = None
        for i, line in enumerate(lines):
            if "-->" in line:
                timing_idx = i
                break
        if timing_idx is None:
            continue
        m = re.match(
            r"(\d+):(\d+):([\d.]+)\s*-->\s*(\d+):(\d+):([\d.]+)",
            lines[timing_idx].strip(),
        )
        if not m:
            continue
        h1, m1, s1, h2, m2, s2 = m.groups()
        start = int(h1) * 3600 + int(m1) * 60 + float(s1)
        end = int(h2) * 3600 + int(m2) * 60 + float(s2)
        dur = end - start
        text_lines = lines[timing_idx + 1:]
        raw = "\n".join(text_lines)
        # Auto-caption rolling cues carry word-level karaoke tags. The last
        # line holds the NEW spoken words; earlier lines are the previous
        # rolling line repeated. Plain captions join all lines.
        if re.search(r"<c>|<\d\d:\d\d:", raw):
            text = _strip_vtt(text_lines[-1]) if text_lines else ""
        else:
            text = " ".join(_strip_vtt(l) for l in text_lines if _strip_vtt(l))
        text = text.strip()
        # Skip 10ms "clear" cues and exact consecutive repeats.
        if not text or dur < 0.12 or text == prev_text:
            continue
        segments.append({"start": round(start, 2), "duration": round(dur, 2), "text": text})
        prev_text = text
    return segments


def _save_transcript(segments: List[Dict[str, Any]], out_dir: str) -> tuple[str, str]:
    transcript_path = os.path.join(out_dir, "transcript.json")
    with open(transcript_path, "w", encoding="utf-8") as f:
        json.dump(segments, f, ensure_ascii=False, indent=2)
    txt_lines = [
        f"{int(s['start'] // 60):02d}:{int(s['start'] % 60):02d} | {s['text']}"
        for s in segments
    ]
    txt_path = os.path.join(out_dir, "transcript.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(txt_lines))
    return transcript_path, txt_path


def _yta_segments(url: str) -> List[Dict[str, Any]]:
    """Timed captions through youtube-transcript-api, no download."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"youtube-transcript-api not installed ({e})")
    api = YouTubeTranscriptApi()
    fetched = api.fetch(video_id(url), languages=["en", "en-US", "en-GB"])
    segments: List[Dict[str, Any]] = []
    for s in fetched:
        if isinstance(s, dict):
            start, dur, text = s.get("start"), s.get("duration"), s.get("text")
        else:
            start, dur, text = s.start, s.duration, s.text
        if text and str(text).strip():
            segments.append({
                "start": float(start),
                "duration": max(0.0, float(dur or 0)),
                "text": str(text).strip(),
            })
    if not segments:
        raise RuntimeError("youtube-transcript-api returned no segments")
    return segments


def _whisper_segments(url: str, out_dir: str) -> List[Dict[str, Any]]:
    """Last resort: download the audio and transcribe it locally."""
    try:
        from faster_whisper import WhisperModel
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"faster-whisper not installed ({e})")
    yt = _ytdlp()
    audio = os.path.join(out_dir, "audio.m4a")
    r = subprocess.run(
        [yt, "-x", "--audio-format", "m4a", "-o", audio, "--", url],
        capture_output=True, text=True, timeout=1800,
    )
    if r.returncode != 0 or not os.path.exists(audio):
        raise RuntimeError(f"audio download failed: {r.stderr[-300:]}")
    model_name = os.environ.get("CE_WHISPER_MODEL", "base")
    device = os.environ.get("CE_WHISPER_DEVICE", "cpu")
    model = WhisperModel(model_name, device=device, compute_type="int8")
    iterator, _info = model.transcribe(audio, vad_filter=True)
    segments: List[Dict[str, Any]] = []
    for s in iterator:
        text = (s.text or "").strip()
        if text:
            segments.append({
                "start": float(s.start),
                "duration": max(0.0, float(s.end - s.start)),
                "text": text,
            })
    if not segments:
        raise RuntimeError("faster-whisper returned no segments")
    return segments


def fetch_transcript(url: str, out_dir: Optional[str] = None) -> Dict[str, Any]:
    """Download the transcript and metadata for a YouTube video.

    Order: yt-dlp captions, then youtube-transcript-api, then local
    faster-whisper on the downloaded audio. The first source that returns
    timed segments wins, and transcript_source records which one it was.
    """
    yt = _ytdlp()
    url = validate_video_url(url)
    out_dir = _resolve_out_dir(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    vid = video_id(url)

    meta = subprocess.run(
        [yt, "--skip-download", "--print", "%(title)s", "--print", "%(channel)s",
         "--print", "%(duration_string)s", "--", url],
        capture_output=True, text=True, timeout=120,
    )
    if meta.returncode != 0:
        raise RuntimeError(f"yt-dlp metadata failed: {meta.stderr[-500:]}")
    lines = [l for l in meta.stdout.strip().split("\n") if l.strip()]
    title = lines[0] if len(lines) > 0 else ""
    channel = lines[1] if len(lines) > 1 else ""
    duration = lines[2] if len(lines) > 2 else ""

    sub = subprocess.run(
        [yt, "--skip-download", "--write-subs", "--write-auto-subs", "--sub-lang", "en",
         "--sub-format", "vtt", "-o", os.path.join(out_dir, "transcript"), "--", url],
        capture_output=True, text=True, timeout=300,
    )
    vtt_files = sorted(f for f in os.listdir(out_dir) if f.endswith(".vtt"))
    segments: List[Dict[str, Any]] = []
    source = ""
    notes: List[str] = []
    if vtt_files:
        try:
            segments = _parse_vtt(os.path.join(out_dir, vtt_files[0]))
            if segments:
                source = "yt-dlp captions"
        except Exception as e:  # noqa: BLE001
            notes.append(f"vtt parse failed: {e}")
    if not segments:
        try:
            segments = _yta_segments(url)
            source = "youtube-transcript-api"
        except Exception as e:  # noqa: BLE001
            notes.append(f"youtube-transcript-api: {e}")
    if not segments:
        try:
            segments = _whisper_segments(url, out_dir)
            source = f"whisper:{os.environ.get('CE_WHISPER_MODEL', 'base')}"
        except Exception as e:  # noqa: BLE001
            notes.append(f"whisper: {e}")
    if not segments:
        detail = "; ".join(notes) or (sub.stderr[-300:] if sub.stderr else "no captions found")
        raise RuntimeError("No transcript found. " + detail)

    transcript_path, txt_path = _save_transcript(segments, out_dir)
    return {
        "video_id": vid,
        "title": title,
        "channel": channel,
        "duration": duration,
        "segment_count": len(segments),
        "transcript_source": source,
        "transcript_path": transcript_path,
        "transcript_txt": txt_path,
        "work_dir": out_dir,
        "segments": segments,
    }


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

_HOOK_KEYWORDS = [
    "secret", "never", "first", "evidence", "proof", "hidden", "revealed",
    "unknown", "mystery", "discovered", "actually", "real", "truth", "shocking",
    "nobody", "everyone", "always", "nothing", "everything",
]
_VISUAL_KEYWORDS = [
    "look", "see", "show", "image", "photo", "video", "footage", "picture",
    "screen", "graphic", "watch", "view", "display", "frame", "camera",
]
_NUMBER_RE = re.compile(r"\b\d[\d,.]*\b")
_NAME_RE = re.compile(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})+\b")


def _candidate_starts(segments: List[Dict[str, Any]], stride: float) -> List[int]:
    """Segment start indices to consider, one per stride step."""
    starts: List[int] = []
    i = 0
    n = len(segments)
    while i < n:
        starts.append(i)
        edge = segments[i]["start"] + stride
        while i < n and segments[i]["start"] < edge:
            i += 1
        if i >= n:
            break
    return starts


def _window_end(segments: List[Dict[str, Any]], i: int, lo: float, hi: float,
                target: float) -> Optional[int]:
    """End index whose segment-aligned window is closest to `target` within [lo, hi]."""
    n = len(segments)
    start = segments[i]["start"]
    j = i
    while j < n and (segments[j]["start"] + segments[j]["duration"] - start) < lo:
        j += 1
    best_j = None
    best_gap = None
    while j < n:
        dur = segments[j]["start"] + segments[j]["duration"] - start
        if dur > hi:
            break
        gap = abs(dur - target)
        if best_gap is None or gap < best_gap:
            best_gap = gap
            best_j = j
        j += 1
    return best_j


_CONTINUATION_WORDS = {
    "and", "but", "so", "because", "which", "that", "was", "were", "is", "are",
    "it", "this", "these", "those", "they", "them", "he", "she", "we", "you",
    "i", "then", "also", "or", "if", "when", "while", "as", "at", "to", "of",
    "for", "with", "know", "yeah", "um", "uh", "right", "guess", "mean", "see",
    "think", "actually", "really", "like",
}


def _starts_clean(segments: List[Dict[str, Any]], i: int) -> tuple[bool, List[str]]:
    """Decide from text alone whether a window opens on a complete thought.

    The signal is deliberately conservative, because auto-captions carry little
    punctuation. A lowercase first word that is a continuation word ("was",
    "that's", "know") is the reliable case. A lowercase start immediately after
    a finished sentence is the second case. Everything else counts as clean.
    """
    text = str(segments[i].get("text", "")).strip()
    m = re.search(r"[A-Za-z0-9']+", text)
    if not m:
        return False, ["no speech at the window start"]
    word = m.group(0)
    if not word[0].isalpha():
        return True, []  # starts on a number, such as a year
    if word[0].isupper():
        return True, []
    low = word.lower()
    for suffix in ("'s", "'re", "'m", "'ll", "'ve", "'d"):
        if low.endswith(suffix):
            low = low[: -len(suffix)]
            break
    if low in _CONTINUATION_WORDS:
        return False, [f"starts mid-thought with '{word}'"]
    if i > 0:
        prev = segments[i - 1]
        prev_text = str(prev.get("text", "")).strip()
        gap = segments[i]["start"] - (prev["start"] + prev["duration"])
        if prev_text.endswith((".", "?", "!")) and gap < 2.0:
            return False, ["new sentence starts lowercase"]
    return True, []


EXPAND_MAX_SECONDS = 12.0
EXPAND_MAX_SEGMENTS = 3
EXPAND_MAX_GAP = 2.5


def _expand_candidate_start(segments: List[Dict[str, Any]], i: int) -> tuple[int, float]:
    """Walk a mid-thought window start backwards onto the lead-in.

    Stops as soon as the new start reads clean, after three segments, after 12
    seconds, or when the gap between segments shows a real pause. The caller
    re-fits the window end so the clip keeps its target length.
    """
    if _starts_clean(segments, i)[0]:
        return i, 0.0
    original = segments[i]["start"]
    steps = 0
    while i > 0 and steps < EXPAND_MAX_SEGMENTS:
        prev = segments[i - 1]
        gap = segments[i]["start"] - (prev["start"] + prev["duration"])
        if gap > EXPAND_MAX_GAP:
            break
        if original - prev["start"] > EXPAND_MAX_SECONDS:
            break
        i -= 1
        steps += 1
        if _starts_clean(segments, i)[0]:
            break
    return i, round(original - segments[i]["start"], 2)


def _build_candidate(segments: List[Dict[str, Any]], i: int, j: int) -> Dict[str, Any]:
    start = segments[i]["start"]
    end = segments[j]["start"] + segments[j]["duration"]
    clean, issues = _starts_clean(segments, i)
    return {
        "start": round(start, 2),
        "end": round(end, 2),
        "duration": round(end - start, 2),
        "text": " ".join(s["text"] for s in segments[i:j + 1]),
        "first": segments[i]["text"].strip(),
        "last": segments[j]["text"].strip(),
        "clean_start": clean,
        "start_issues": issues,
    }


def _make_candidates(segments: List[Dict[str, Any]], lo: float, hi: float, stride: float,
                     prefer: Optional[float] = None) -> List[Dict[str, Any]]:
    """Fixed-target candidate windows (kept for compatibility)."""
    out: List[Dict[str, Any]] = []
    for i in _candidate_starts(segments, stride):
        j = _window_end(segments, i, lo, hi, prefer if prefer else hi)
        if j is not None:
            out.append(_build_candidate(segments, i, j))
    return out


def _score_candidate(text: str, first: str, duration: float,
                     clean: bool = True) -> Dict[str, int]:
    """Deterministic 1-5 scoring on four criteria, max 20."""
    first_lower = first.lower()
    text_lower = text.lower()

    hook = 1
    if _NUMBER_RE.search(first):
        hook += 1
    if any(w in first_lower for w in _HOOK_KEYWORDS):
        hook += 1
    if _NAME_RE.search(first):
        hook += 1
    if len(first.split()) >= 8:
        hook += 1
    hook = min(hook, 5)

    completeness = 2
    words = len(text.split())
    if words >= 40:
        completeness += 1
    if words >= 80:
        completeness += 1
    if any(w in text_lower for w in ["because", "so", "therefore", "which means"]):
        completeness += 1
    completeness = min(completeness, 5)

    standalone = 2
    if not re.search(r"\b(this|that|it|they|them|he|she)\b", first_lower):
        standalone += 1
    if _NUMBER_RE.search(text):
        standalone += 1
    if _NAME_RE.search(text):
        standalone += 1
    standalone = min(standalone, 5)

    visual = 1
    if any(w in text_lower for w in _VISUAL_KEYWORDS):
        visual += 2
    if _NUMBER_RE.search(text):
        visual += 1
    if any(w in text_lower for w in ["here", "below", "above", "left", "right"]):
        visual += 1
    visual = min(visual, 5)

    length_bonus = 0
    if 50 <= duration <= 89:
        length_bonus = 1

    total = hook + completeness + standalone + visual + length_bonus
    if not clean:
        total = max(1, total - 1)
    return {
        "hook": hook,
        "completeness": completeness,
        "standalone": standalone,
        "visual": visual,
        "length_bonus": length_bonus,
        "total": total,
    }


JUDGE_MIN_SCORE = 18.0


def score_moments(
    segments: List[Dict[str, Any]],
    min_duration: float = 50,
    max_duration: float = 90,
    count: int = 6,
    stride: float = 60,
    target_duration: Optional[float] = None,
    judge_model: str = "",
    judge_pool: int = 24,
    title: str = "",
    min_score: Optional[float] = None,
    pairwise: bool = True,
    pairwise_pool: int = 8,
) -> List[Dict[str, Any]]:
    """Score candidates and return the top N non-overlapping.

    Clip length varies with each moment's score inside [min_duration, max_duration]:
    a stronger moment gets more room, a weaker one stays tighter. Pass a number for
    target_duration to force one fixed length for every clip instead.

    Pass judge_model (a local Ollama model name) to add an LLM judgment pass.
    The deterministic scorer builds a pool of judge_pool candidates, the model
    scores each one on hook, completeness, standalone value, payoff and clean
    start, and the pool is re-ranked by judge total with the keyword total as
    the tiebreaker. A judge failure falls back to the keyword ranking.
    """
    starts = _candidate_starts(segments, stride)
    mid = (min_duration + max_duration) / 2.0
    ref_target = target_duration if target_duration else mid

    scored: List[Dict[str, Any]] = []
    for i in starts:
        j = _window_end(segments, i, min_duration, max_duration, ref_target)
        if j is None:
            continue
        i2, expanded = _expand_candidate_start(segments, i)
        if i2 != i:
            j2 = _window_end(segments, i2, min_duration, max_duration, ref_target)
            if j2 is not None:
                j = j2
        c = _build_candidate(segments, i2, j)
        c["_i"] = i2
        c["expanded_seconds"] = expanded
        c["total"] = _score_candidate(c["text"], c["first"], c["duration"],
                                      c.get("clean_start", True))["total"]
        scored.append(c)

    if target_duration is None and scored:
        totals = [c["total"] for c in scored]
        lo_s, hi_s = min(totals), max(totals)
        span = max_duration - min_duration
        rebuilt: List[Dict[str, Any]] = []
        for c in scored:
            frac = 0.5 if hi_s == lo_s else (c["total"] - lo_s) / (hi_s - lo_s)
            target = min_duration + span * frac
            j = _window_end(segments, c["_i"], min_duration, max_duration, target)
            if j is None:
                continue
            nc = _build_candidate(segments, c["_i"], j)
            nc["target"] = round(target, 1)
            nc["expanded_seconds"] = c.get("expanded_seconds", 0.0)
            rebuilt.append(nc)
        scored = rebuilt

    for c in scored:
        c["scores"] = _score_candidate(c["text"], c["first"], c["duration"],
                                       c.get("clean_start", True))
        c["total"] = c["scores"]["total"]
    scored.sort(key=lambda x: x["total"], reverse=True)

    pool_size = max(count, judge_pool) if judge_model else count
    picked: List[Dict[str, Any]] = []
    for c in scored:
        if any(not (c["end"] <= p["start"] or c["start"] >= p["end"]) for p in picked):
            continue
        picked.append(c)
        if len(picked) >= pool_size:
            break
    for idx, c in enumerate(picked, 1):
        c["id"] = f"C{idx:02d}"

    if judge_model and picked:
        try:
            try:
                from . import judge as judge_mod
            except ImportError:  # tests and file-path imports
                import judge as judge_mod
            verdicts = judge_mod.judge_candidates(judge_model, picked, title=title)
            for c in picked:
                v = verdicts.get(c["id"])
                if v and not c.get("clean_start", True):
                    v["clean_penalty"] = 2
                    v["total"] = max(1, v["total"] - 2)
                    v["reason"] = (str(v.get("reason", "")) + " [deterministic clean-start penalty -2]").strip()
                c["judge"] = v
            judged = [c for c in picked if c.get("judge")]
            if judged:
                floor = JUDGE_MIN_SCORE if min_score is None else float(min_score)
                judged = [c for c in judged if c["judge"]["total"] >= floor]
                judged.sort(key=lambda c: (c["judge"]["total"], c["total"]), reverse=True)
                if pairwise and len(judged) > 1:
                    finalists = judged[:max(pairwise_pool, count)]
                    try:
                        wins = judge_mod.rank_pairwise(judge_model, finalists, title=title)
                        for c in finalists:
                            c["pairwise_wins"] = wins.get(c["id"], 0)
                        finalists.sort(
                            key=lambda c: (c["pairwise_wins"], c["judge"]["total"], c["total"]),
                            reverse=True,
                        )
                        judged = finalists + judged[len(finalists):]
                    except Exception as e:  # noqa: BLE001 - keep the absolute order
                        logger.warning("Pairwise ranking failed, keeping absolute order: %s", e)
                picked = judged
        except Exception as e:  # noqa: BLE001 - never lose the keyword ranking
            logger.warning("Clip judge failed, keeping keyword rank: %s", e)
    elif min_score is not None:
        picked = [c for c in picked if c["total"] >= float(min_score)]

    return picked[:count]


# ---------------------------------------------------------------------------
# Copy
# ---------------------------------------------------------------------------

COPY_HOOK_MAX = 220
COPY_FACT_MAX = 160


def _excerpt(text: str, limit: int) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text.rstrip(".,;:")
    return text[:limit].rsplit(" ", 1)[0].rstrip(".,;:")


def _trim_clause(sentence: str, limit: int) -> str:
    """Trim to the last natural clause boundary at or before *limit*.

    Copy must never end on a dangling word ("...a top secret program at the").
    When a sentence is too long, cut at the last comma, semicolon or colon so
    the result reads as a finished clause, and close it with a period.
    """
    s = " ".join(sentence.split()).strip()
    if not s:
        return s
    if len(s) <= limit:
        return s if s[-1:] in ".!?" else s + "."
    window = s[:limit]
    cut = max(window.rfind(", "), window.rfind("; "), window.rfind(": "))
    if cut >= 60:
        return window[:cut].rstrip(" ,;:") + "."
    return window.rsplit(" ", 1)[0].rstrip(" ,;:") + "."


def _first_sentence(text: str) -> str:
    """First complete sentence with at least 4 words, never cut mid-thought."""
    for m in re.finditer(r"[^.!?]+[.!?]", text):
        s = m.group(0).strip()
        if len(s.split()) >= 4:
            return _trim_clause(s, COPY_HOOK_MAX)
    return _trim_clause(text.strip(), COPY_HOOK_MAX)


def _key_fact(text: str, hook: str) -> str:
    """A sentence with a number or name that is meaningfully different from the hook."""
    best = ""
    for s in re.split(r"(?<=[.!?])\s+", text):
        s = " ".join(s.split())
        if not s or s == hook:
            continue
        if (_NUMBER_RE.search(s) or _NAME_RE.search(s)) and len(s) <= 160:
            if len(s) > len(best):
                best = s
    return _trim_clause(best, COPY_FACT_MAX) if best else ""


def write_copy(
    clip_text: str,
    platforms: Optional[List[str]] = None,
    url: str = "",
    title: str = "",
) -> Dict[str, str]:
    """Deterministic first-draft social copy per platform."""
    platforms = platforms or ["x", "facebook", "shorts", "tiktok"]
    hook = _first_sentence(clip_text)
    fact = _key_fact(clip_text, hook)
    # Auto-caption text has no sentence breaks, so hook and fact can overlap.
    # Never ship the same words twice.
    if fact and (fact in hook or hook in fact or fact[:30] in hook):
        fact = ""
    body = f"{hook} {fact}".strip() if fact else hook
    out: Dict[str, str] = {}
    for p in platforms:
        p = p.lower()
        if p == "x":
            out[p] = f"{body} {url}".strip()
        elif p == "facebook":
            out[p] = f"{body}\n\n{url}".strip()
        elif p in ("shorts", "youtube_shorts", "youtube"):
            out[p] = body
        elif p == "tiktok":
            out[p] = f"{body} Link in bio."
        elif p == "instagram":
            out[p] = f"{body} Link in bio."
        else:
            out[p] = f"{body} {url}".strip()
    return out


# ---------------------------------------------------------------------------
# Cutting  (loudness-normalized, silence-trimmed, word-chunked captions,
#           platform size cap)
# ---------------------------------------------------------------------------

LOUDNESS_TARGET = "loudnorm=I=-14:TP=-1.5:LRA=11"
DEFAULT_MAX_MB = 90.0
DEFAULT_WORDS_PER_CUE = 3
DEFAULT_SUBS = True
_SILENCE_RE = re.compile(r"silence_(start|end):\s*([0-9.]+)")


def _truthy(v) -> bool:
    """Interpret bools and '0/false/no/off/' strings as off."""
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() not in ("0", "false", "no", "off", "")


def _chunk_words(text: str, n: int) -> List[str]:
    """Group words into chunks of n, for short-form captions."""
    words = text.split()
    if n <= 0 or len(words) <= n:
        return [" ".join(words)] if words else []
    return [" ".join(words[i:i + n]) for i in range(0, len(words), n)]


_FILLER_PHRASES = re.compile(
    r"\b(i mean|you know|y'know|ya know|kind of|kinda|sort of|sorta)\b",
    re.IGNORECASE,
)
_FILLER_WORDS = {
    # Single tokens that are virtually always vocal tics, never information.
    "uh", "um", "uhh", "umm", "eh", "ah", "hmm", "y'know",
    # Markers. 'right/well/sure/actually/like' stay OUT: they often carry
    # meaning ("go right", "an art like this"), so stripping them would
    # corrupt the caption. The phrase-level pass above handles the safe ones.
}


def _strip_fillers(text: str) -> str:
    """Drop filler phrases and vocal tics from transcript text.

    Removes only the safe subset: multi-word fillers ("i mean", "you know",
    "kind of") handled by the phrase pass, and single-token tics ("uh", "um")
    that never carry meaning. Meaning-bearing words ("like", "right", "well")
    are left untouched so captions stay accurate.
    """
    if not text:
        return text
    text = _FILLER_PHRASES.sub(" ", text)
    keep = []
    for tok in text.split():
        low = tok.lower().strip(".,!?;:")
        if not low:  # punctuation left behind where a phrase was removed
            continue
        if low in _FILLER_WORDS:
            continue
        keep.append(tok)
    return " ".join(keep)


def _detect_lead_tail_silence(ffmpeg: str, src: str, start: float, dur: float,
                              noise_db: float = -40.0, min_sil: float = 0.30):
    """Return (lead, tail) silence seconds at the segment's head and tail."""
    cmd = [ffmpeg, "-hide_banner", "-nostats", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
           "-i", src, "-af", f"silencedetect=noise={noise_db}dB:d={min_sil}",
           "-f", "null", "-"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    events = [(k, float(v)) for k, v in _SILENCE_RE.findall(r.stderr)]
    intervals = []
    cur = None
    for k, v in events:
        if k == "start":
            cur = v
        elif k == "end" and cur is not None:
            intervals.append((cur, v))
            cur = None
    if cur is not None:  # silence ran to the end of the segment
        intervals.append((cur, dur))
    lead = tail = 0.0
    for s, e in intervals:
        if s <= 0.05:
            lead = max(lead, e)
        if e >= dur - 0.05:
            tail = max(tail, dur - s)
    return max(lead, 0.0), max(tail, 0.0)


def _trim_silence(ffmpeg: str, src: str, start: float, end: float,
                  max_trim: float = 5.0, min_keep: float = 15.0):
    """Tighten a clip's head/tail onto speech; never over-trim."""
    if end <= start:
        return start, end
    dur = end - start
    try:
        lead, tail = _detect_lead_tail_silence(ffmpeg, src, start, dur)
    except Exception:
        return start, end
    lead = min(lead, max_trim)
    tail = min(tail, max_trim)
    ns, ne = start + lead, end - tail
    if ne - ns < max(min_keep, 0.5 * dur):
        return start, end
    return round(ns, 3), round(ne, 3)


def _enforce_size(ffmpeg: str, path: str, dur: float, max_mb: float) -> Optional[int]:
    """Re-encode to fit max_mb when the clip overshoots; return final bytes."""
    if not max_mb or max_mb <= 0 or not os.path.exists(path):
        return os.path.getsize(path) if os.path.exists(path) else None
    size = os.path.getsize(path)
    if size <= max_mb * 1024 * 1024:
        return size
    audio_kbps = 128
    target_bits = max_mb * 1024 * 1024 * 8 * 0.92
    v_kbps = int(max(200, target_bits / max(dur, 1.0) / 1000 - audio_kbps))
    tmp = path + ".cap.mp4"
    cmd = [ffmpeg, "-y", "-i", path, "-c:v", "libx264", "-preset", "medium",
           "-b:v", f"{v_kbps}k", "-maxrate", f"{int(v_kbps * 1.5)}k",
           "-bufsize", f"{v_kbps * 3}k", "-c:a", "aac", "-b:a", f"{audio_kbps}k",
           "-movflags", "+faststart", tmp]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode == 0 and os.path.exists(tmp) and os.path.getsize(tmp) < size:
        os.replace(tmp, path)
    elif os.path.exists(tmp):
        os.remove(tmp)
    return os.path.getsize(path)


def _fmt_srt_time(s: float) -> str:
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = int(s % 60)
    ms = int(round((s - int(s)) * 1000))
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def _make_srt(segments: List[Dict[str, Any]], start: float, end: float, path: str,
              words_per_cue: int = DEFAULT_WORDS_PER_CUE) -> int:
    """Write an SRT for [start,end]. Each transcript cue is split into short
    word groups (default 3) with proportional timing, the short-form look."""
    in_range = []
    for seg in segments:
        ss, ee = seg["start"], seg["start"] + seg["duration"]
        if ee <= start + 0.01 or ss >= end - 0.01:
            continue
        in_range.append((max(ss, start), min(ee, end), seg["text"]))
    idx = 1
    lines: List[str] = []
    for i, (rs, re, text) in enumerate(in_range):
        text = _strip_fillers(text)
        if i + 1 < len(in_range):
            re = min(re, in_range[i + 1][0])
        re = min(re, end)
        rs = max(rs, start)
        if re - rs < 0.2:
            continue
        if re - rs > 4.5:
            re = rs + 4.5
        chunks = _chunk_words(text.strip(), words_per_cue)
        if not chunks:
            continue
        weights = [max(len(c), 1) for c in chunks]
        total = sum(weights)
        t = rs
        for chunk, w in zip(chunks, weights):
            cs = t
            ce = t + (re - rs) * (w / total)
            t = ce
            if ce - cs < 0.12:
                continue
            lines += [str(idx), f"{_fmt_srt_time(cs - start)} --> {_fmt_srt_time(ce - start)}", chunk, ""]
            idx += 1
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return idx - 1


FACE_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)


def _face_model_path() -> Optional[str]:
    """Cache YuNet locally, downloading it once on first use."""
    path = _plugin_work_dir() / "models" / "face_detection_yunet_2023mar.onnx"
    if path.exists() and path.stat().st_size > 100_000:
        return str(path)
    try:
        import urllib.request
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(FACE_MODEL_URL, tmp)
        tmp.replace(path)
        return str(path)
    except Exception:  # noqa: BLE001
        return None


def _face_crop_track(video_path: str, start: float, end: float,
                     min_samples: int = 9) -> tuple[Optional[str], str]:
    """Track the largest face across the clip and return a crop x expression.

    Samples roughly every 0.75s (at least min_samples), smooths the centers,
    and emits a piecewise ffmpeg expression so the 9:16 crop follows the
    speaker across camera cuts. Returns (None, reason) when no detector or no
    face is available, so the caller falls back to a center crop.
    """
    try:
        import cv2
    except Exception as e:  # noqa: BLE001
        return None, f"opencv unavailable: {e}"
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, "cannot open video"
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if width <= 0 or height <= 0 or fps <= 0:
            return None, "unknown frame size"
        crop_w = height * 9 / 16
        if crop_w >= width:
            return "0", "source is already vertical"
        detector = None
        cascade = None
        mode = ""
        if hasattr(cv2, "FaceDetectorYN_create"):
            model = _face_model_path()
            if model:
                try:
                    detector = cv2.FaceDetectorYN_create(
                        model, "", (width, height), 0.6, 0.3, 5000
                    )
                    mode = "yunet"
                except Exception:  # noqa: BLE001
                    detector = None
        if detector is None and hasattr(cv2, "CascadeClassifier"):
            try:
                cascade = cv2.CascadeClassifier(
                    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                )
                if cascade.empty():
                    cascade = None
                else:
                    mode = "haar"
            except Exception:  # noqa: BLE001
                cascade = None
        if detector is None and cascade is None:
            return None, f"no face detector in cv2 {cv2.__version__}"

        duration = max(0.1, end - start)
        interval = min(0.75, duration / max(1, min_samples))
        step = max(1, int(round(fps * interval)))
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
        times: List[float] = []
        centers: List[Optional[float]] = []
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            t_abs = start + idx / fps
            if t_abs > end:
                break
            if idx % step == 0:
                center = None
                if detector is not None:
                    _rv, faces = detector.detect(frame)
                    if faces is not None and len(faces) > 0:
                        best = max(faces, key=lambda f: float(f[2]) * float(f[3]))
                        if float(best[-1]) >= 0.6:
                            center = float(best[0]) + float(best[2]) / 2
                else:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    gray = cv2.equalizeHist(gray)
                    faces = cascade.detectMultiScale(
                        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
                    )
                    if len(faces) > 0:
                        x, y, w, h = max(faces, key=lambda r: int(r[2]) * int(r[3]))
                        center = float(x) + float(w) / 2
                times.append(round(t_abs - start, 2))
                centers.append(center)
            idx += 1
        if not times or all(c is None for c in centers):
            return None, "no faces found"
        first = next(c for c in centers if c is not None)
        filled: List[float] = []
        last = first
        for c in centers:
            last = c if c is not None else last
            filled.append(last)
        smoothed = []
        for i in range(len(filled)):
            window = filled[max(0, i - 1):i + 2]
            smoothed.append(sorted(window)[len(window) // 2])
        max_x = int(round(width - crop_w))
        xs = [max(0, min(max_x, int(round(c - crop_w / 2)))) for c in smoothed]
        if len(xs) == 1:
            return str(xs[0]), f"{mode} face in {len(times)} samples"
        parts = []
        for i in range(len(times) - 1):
            parts.append(f"if(lt(t,{times[i + 1]:.2f}),{xs[i]},")
        expr = "".join(parts) + str(xs[-1]) + ")" * len(parts)
        spread = int(max(smoothed) - min(smoothed))
        return expr, f"{mode} face in {len(times)} samples, {spread}px travel"
    finally:
        cap.release()


def _verify_clip(ffmpeg: str, path: str, expected_dur: float, orient: str,
                 srt_path: Optional[str], check_loudness: bool) -> Dict[str, Any]:
    """Probe a finished clip: duration, resolution, audio, subtitles, loudness,
    and three sampled frames that are not black."""
    checks: Dict[str, Any] = {}
    notes: List[str] = []
    if not os.path.exists(path) or os.path.getsize(path) < 10_000:
        return {"ok": False, "checks": {"file": False}, "notes": ["missing or tiny file"]}
    checks["file"] = True
    probe = shutil.which("ffprobe")
    if not probe:
        return {"ok": False, "checks": checks, "notes": ["ffprobe not found"]}
    r = subprocess.run(
        [probe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
        capture_output=True, text=True, timeout=120,
    )
    try:
        data = json.loads(r.stdout)
    except Exception:
        return {"ok": False, "checks": checks, "notes": ["ffprobe output unreadable"]}
    dur = float((data.get("format") or {}).get("duration") or 0)
    checks["duration"] = abs(dur - expected_dur) <= 0.75
    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    checks["audio"] = audio is not None
    if video:
        w, h = int(video.get("width") or 0), int(video.get("height") or 0)
        want = (1920, 1080) if orient == "h" else (1080, 1920)
        checks["resolution"] = (w, h) == want
        notes.append(f"{w}x{h}")
    else:
        checks["resolution"] = False
    if srt_path:
        checks["subtitles"] = os.path.exists(srt_path) and os.path.getsize(srt_path) > 20
    if check_loudness:
        try:
            lr = subprocess.run(
                [ffmpeg, "-hide_banner", "-nostats", "-i", path,
                 "-af", "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json",
                 "-f", "null", "-"],
                capture_output=True, text=True, timeout=180,
            )
            m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", lr.stderr, re.S)
            if m:
                li = float(json.loads(m.group(0)).get("input_i", "nan"))
                checks["loudness"] = abs(li + 14.0) <= 2.0
                notes.append(f"{li:.1f} LUFS")
            else:
                checks["loudness"] = False
                notes.append("loudness unreadable")
        except Exception as e:  # noqa: BLE001
            checks["loudness"] = False
            notes.append(f"loudness check failed: {e}")
    tmp = tempfile.mkdtemp(prefix="ce-verify-", dir=os.path.dirname(path))
    try:
        try:
            from PIL import Image, ImageStat
            means = []
            for frac in (0.1, 0.5, 0.9):
                t = max(0.0, expected_dur * frac)
                fp = os.path.join(tmp, f"f{int(frac * 100)}.png")
                sr = subprocess.run(
                    [ffmpeg, "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", path,
                     "-frames:v", "1", fp],
                    capture_output=True, text=True, timeout=120,
                )
                if sr.returncode == 0 and os.path.exists(fp):
                    means.append(ImageStat.Stat(Image.open(fp).convert("L")).mean[0])
            checks["frames"] = bool(means) and max(means) > 10
            if means:
                notes.append(f"frame brightness {min(means):.0f}-{max(means):.0f}")
        except Exception:
            notes.append("frame check skipped")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"ok": all(bool(v) for v in checks.values()), "checks": checks, "notes": notes}


def cut_clips(
    video_path: str,
    clips: List[Dict[str, Any]],
    out_dir: Optional[str] = None,
    segments: Optional[List[Dict[str, Any]]] = None,
    subs: bool = DEFAULT_SUBS,
    trim_silence: bool = True,
    normalize_loudness: bool = True,
    words_per_cue: int = DEFAULT_WORDS_PER_CUE,
    max_size_mb: float = DEFAULT_MAX_MB,
    face_crop: bool = True,
    face_samples: int = 9,
    verify: bool = True,
) -> List[Dict[str, Any]]:
    """Cut clips from a source video with ffmpeg: word-chunked subtitles,
    loudness normalization, optional head/tail silence trim, size cap,
    face-aware vertical crop, and an output verification probe."""
    ffmpeg = _ffmpeg()
    video_path = os.path.abspath(video_path)
    out_dir = _resolve_out_dir(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    results: List[Dict[str, Any]] = []
    for c in clips:
        label = _safe_label(c.get("label") or f"clip_{int(c.get('start', 0))}")
        orient = c.get("orientation", "h")
        if orient not in ("h", "v"):
            raise ValueError("orientation must be 'h' or 'v'")
        start = float(c["start"])
        end = float(c["end"])
        raw_start, raw_end = start, end
        if trim_silence:
            start, end = _trim_silence(ffmpeg, video_path, start, end)
        dur = end - start
        srt = os.path.join(out_dir, f"{label}.srt")
        out = os.path.join(out_dir, f"{label}_{orient}.mp4")
        do_subs = _truthy(c.get("subs", subs))
        n = 0
        if do_subs and segments:
            n = _make_srt(segments, start, end, srt, words_per_cue)
        crop_expr = None
        crop_note = "center"
        if orient == "v" and face_crop:
            crop_expr, crop_note = _face_crop_track(video_path, start, end, face_samples)
        if orient == "v":
            if crop_expr is None:
                crop_filter = "crop=ih*9/16:ih,scale=1080:1920"
            else:
                crop_filter = (
                    "crop=w=ih*9/16:h=ih:x='" + crop_expr + "':y=0,scale=1080:1920"
                )
            font = 20
        else:
            crop_filter = "scale=1920:1080"
            font = 22
        sub_arg = _escape_filter_path(os.path.basename(srt))
        if do_subs and segments and os.path.exists(srt) and os.path.getsize(srt) > 0:
            style = (
                f"FontSize={font},"
                "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,Outline=2,Shadow=1,"
                "MarginL=60,MarginR=60,MarginV=50"
            )
            vf = crop_filter + f",subtitles={sub_arg}:force_style='{style}'"
        else:
            vf = crop_filter
        cmd = [
            ffmpeg, "-y", "-ss", f"{start:.3f}", "-i", video_path, "-t", f"{dur:.3f}",
            "-vf", vf,
        ]
        if normalize_loudness:
            cmd += ["-af", LOUDNESS_TARGET]
        cmd += [
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", out,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=out_dir)
        size = _enforce_size(ffmpeg, out, dur, max_size_mb) if r.returncode == 0 else None
        verification = None
        if verify and r.returncode == 0:
            verification = _verify_clip(
                ffmpeg, out, dur, orient,
                srt if (do_subs and segments) else None,
                normalize_loudness,
            )
        results.append({
            "label": label,
            "orientation": orient,
            "start": start,
            "end": end,
            "duration": round(dur, 2),
            "silence_trimmed": round((start - raw_start) + (raw_end - end), 2) if trim_silence else 0.0,
            "subs": n if do_subs else 0,
            "size_mb": round(size / (1024 * 1024), 2) if size else None,
            "crop_x": None if crop_expr is None else ("tracked" if len(crop_expr) > 40 else crop_expr),
            "crop_mode": "face" if crop_expr is not None else "center",
            "crop_note": crop_note,
            "verified": bool(verification and verification["ok"]),
            "verify": verification,
            "output": out if r.returncode == 0 else None,
            "error": r.stderr[-400:] if r.returncode != 0 else None,
        })
    return results


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run(
    url: str,
    count: int = 6,
    platforms: Optional[List[str]] = None,
    out_dir: Optional[str] = None,
    min_duration: float = 50,
    max_duration: float = 90,
    target_duration: Optional[float] = None,
    published_url: str = "",
    judge_model: str = "",
    judge_pool: int = 24,
    min_score: Optional[float] = None,
    pairwise: bool = True,
    pairwise_pool: int = 8,
) -> Dict[str, Any]:
    """Full pipeline: fetch transcript, score moments, write copy.

    Returns {video, transcript, clips, copy}. Clips carry the text needed for
    the agent to write final copy; the copy block is a deterministic first draft.

    The copy draft links only a PUBLISHED clip URL. The source video URL is not
    a clip link, so it is never injected; pass published_url after the clip is
    live (or call ce_write_copy with the live URL).
    """
    t0 = time.time()
    transcript = fetch_transcript(url, out_dir=out_dir)
    segments = transcript["segments"]
    clips = score_moments(segments, min_duration, max_duration, count, 60, target_duration,
                          judge_model=judge_model, judge_pool=judge_pool,
                          title=transcript.get("title", ""), min_score=min_score,
                          pairwise=pairwise, pairwise_pool=pairwise_pool)
    copy: Dict[str, Any] = {}
    for c in clips:
        c["copy"] = write_copy(c["text"], platforms, url=published_url, title=transcript.get("title", ""))
        copy[c["id"]] = c["copy"]
    return {
        "video": {
            "video_id": transcript["video_id"],
            "title": transcript["title"],
            "channel": transcript["channel"],
            "duration": transcript["duration"],
            "url": url,
        },
        "transcript": {
            "segment_count": transcript["segment_count"],
            "source": transcript.get("transcript_source", ""),
            "path": transcript["transcript_path"],
            "txt_path": transcript["transcript_txt"],
            "work_dir": transcript["work_dir"],
        },
        "clips": [
            {
                "id": c["id"],
                "start": c["start"],
                "end": c["end"],
                "duration": c["duration"],
                "scores": c["scores"],
                "total": c["total"],
                "clean_start": c.get("clean_start"),
                "expanded_seconds": c.get("expanded_seconds", 0.0),
                "judge": c.get("judge"),
                "pairwise_wins": c.get("pairwise_wins"),
                "text": c["text"][:600],
                "copy": c["copy"],
            }
            for c in clips
        ],
        "copy": copy,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
