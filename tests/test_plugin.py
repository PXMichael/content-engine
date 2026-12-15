"""Tests for the Content Engine plugin registration and scoring logic."""

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

PLUGIN_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PLUGIN_DIR))


def _load_tools():
    spec = importlib.util.spec_from_file_location("ce_tools", PLUGIN_DIR / "tools.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_engine():
    spec = importlib.util.spec_from_file_location("ce_engine", PLUGIN_DIR / "engine.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_registers_6_tools():
    mod = _load_tools()
    registered = []

    class FakeCtx:
        def register_tool(self, name, toolset, schema, handler, check_fn=None, emoji=None):
            registered.append(name)
            assert name == schema["name"]

    mod.register_tools(FakeCtx())
    assert set(registered) == {
        "ce_fetch_transcript",
        "ce_score_moments",
        "ce_write_copy",
        "ce_download_video",
        "ce_cut_clips",
        "ce_run",
    }


def test_plugin_yaml_lists_every_registered_tool():
    mod = _load_tools()
    names = {schema["name"] for schema, _ in mod.TOOLS}
    listed = set()
    lines = (PLUGIN_DIR / "plugin.yaml").read_text(encoding="utf-8").splitlines()
    inside = False
    for line in lines:
        if line.startswith("provides_tools:"):
            inside = True
            continue
        if inside and line.startswith("  - "):
            listed.add(line[4:].strip())
        elif inside:
            break
    assert listed == names


def test_download_video_rejects_bad_input_before_yt_dlp(monkeypatch, tmp_path):
    eng = _load_engine()
    monkeypatch.setenv("CE_HOME", str(tmp_path))

    def no_ytdlp():
        raise AssertionError("yt-dlp must not run for bad input")

    monkeypatch.setattr(eng, "_ytdlp", no_ytdlp)
    for bad in (
        "https://evil.example/watch?v=dQw4w9WgXcQ",
        "http://youtu.be/dQw4w9WgXcQ",
        "-o/tmp/x",
        "https://www.youtube.com/watch?x=1",
    ):
        with pytest.raises(ValueError):
            eng.download_video(bad)
    with pytest.raises(ValueError):
        eng.download_video("https://youtu.be/dQw4w9WgXcQ", out_dir="../../escape")
    with pytest.raises(ValueError):
        eng.download_video("https://youtu.be/dQw4w9WgXcQ", max_height=99999)


def test_download_video_command_and_cache(monkeypatch, tmp_path):
    eng = _load_engine()
    home = tmp_path / "pct%home"  # a % in the path must reach yt-dlp as %%
    monkeypatch.setenv("CE_HOME", str(home))
    monkeypatch.setattr(eng, "_ytdlp", lambda: "yt-dlp")
    calls = []

    class Done:
        returncode = 0
        stderr = ""

    def fake_run(cmd, **kw):
        calls.append(cmd)
        out = cmd[cmd.index("-o") + 1]
        assert "%%" in out
        Path(out.replace("%%", "%")).write_bytes(b"0" * 2048)
        return Done()

    monkeypatch.setattr(eng.subprocess, "run", fake_run)
    first = eng.download_video(
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PL123", max_height=720)
    assert first["cached"] is False
    assert first["video_id"] == "dQw4w9WgXcQ"
    path = Path(first["path"])
    assert path.name == "dQw4w9WgXcQ.mp4"
    assert path.parent == eng._plugin_work_dir() / "downloads"
    cmd = calls[0]
    assert cmd[-2] == "--" and cmd[-1].startswith("https://www.youtube.com/")
    assert "--no-playlist" in cmd
    assert "height<=720" in cmd[cmd.index("-f") + 1]

    again = eng.download_video("https://youtu.be/dQw4w9WgXcQ")
    assert again["cached"] is True and again["path"] == first["path"]
    assert len(calls) == 1


def test_download_handler_reports_errors_as_json():
    mod = _load_tools()
    missing = json.loads(mod._handle_download_video({}))
    assert "error" in missing
    bad = json.loads(mod._handle_download_video(
        {"url": "https://youtu.be/dQw4w9WgXcQ", "max_height": "tall"}))
    assert "error" in bad


def test_score_description_matches_default_lengths():
    mod = _load_tools()
    schema = next(s for s, _ in mod.TOOLS if s["name"] == "ce_score_moments")
    assert "50 to 90" in schema["description"]
    assert "45" not in schema["description"]


def test_engine_constants():
    eng = _load_engine()
    src = (PLUGIN_DIR / "engine.py").read_text(encoding="utf-8")
    assert "services.leadconnectorhq.com" not in src
    assert "NvqL18HRoYJ29fAGdWSH" not in src


def test_score_moments_returns_non_overlapping():
    eng = _load_engine()
    segments = []
    for i in range(0, 600, 5):
        segments.append({"start": float(i), "duration": 5.0, "filler": True,
                         "text": f"Segment number {i // 5} with a fact about 1947 and a name like John Smith."})
    clips = eng.score_moments(segments, min_duration=45, max_duration=60, count=3)
    assert len(clips) <= 3
    for c in clips:
        assert 45 <= c["duration"] <= 60
        assert 0 < c["total"] <= 21
    for i, a in enumerate(clips):
        for b in clips[i + 1:]:
            assert a["end"] <= b["start"] or a["start"] >= b["end"]


def test_write_copy_covers_platforms():
    eng = _load_engine()
    text = "The 1947 Roswell incident was not a weather balloon. John Smith saw the craft. It changed everything."
    out = eng.write_copy(text, platforms=["x", "facebook", "shorts", "tiktok"], url="https://youtu.be/abc")
    assert set(out.keys()) == {"x", "facebook", "shorts", "tiktok"}
    assert "Link in bio" in out["tiktok"]
    assert "https://youtu.be/abc" in out["x"]
    assert "https://youtu.be/abc" not in out["shorts"]


def test_run_handler_requires_url():
    mod = _load_tools()
    out = json.loads(mod._handle_run({}))
    assert "error" in out


def test_url_validation_accepts_youtube_hosts():
    eng = _load_engine()
    for u in (
        "https://youtu.be/q-OfppGbeXY",
        "https://www.youtube.com/watch?v=aircAruvnKk",
        "https://youtube.com/watch?v=aircAruvnKk",
        "https://m.youtube.com/watch?v=aircAruvnKk",
    ):
        assert eng.validate_video_url(u) == u


def test_url_validation_rejects_option_injection_and_other_hosts():
    eng = _load_engine()
    bad = [
        "--exec=whoami",
        "-https://youtu.be/abc",
        "https://youtu.be.evil.example/abc",
        "http://youtu.be/abc",
        "169.254.169.254/latest/meta-data",
        "https://169.254.169.254/",
        "https://youtube.com:8080@evil.example/",
        "https://user:pass@youtu.be/abc",
    ]
    for u in bad:
        try:
            eng.validate_video_url(u)
            raise AssertionError(f"should have rejected: {u}")
        except ValueError:
            pass


def test_out_dir_confined_to_plugin_work_dir():
    eng = _load_engine()
    base = eng._plugin_work_dir()
    ok = eng._resolve_out_dir("demo-run")
    assert str(base).replace("\\", "/") in ok.replace("\\", "/")
    for bad in ("../../escape", "/etc", "C:/Windows/Temp"):
        try:
            eng._resolve_out_dir(bad)
            raise AssertionError(f"should have rejected out_dir: {bad}")
        except ValueError:
            pass


def test_label_and_filter_escaping():
    eng = _load_engine()
    assert eng._safe_label("clip_C03") == "clip_C03"
    for bad in ("../evil", "a/b", "clip;something", "with space"):
        try:
            eng._safe_label(bad)
            raise AssertionError(f"should have rejected label: {bad}")
        except ValueError:
            pass
    assert eng._escape_filter_path("a'b:c") == "a\\'b\\:c"


def test_no_hardcoded_personal_paths():
    src = (PLUGIN_DIR / "engine.py").read_text(encoding="utf-8")
    assert "C:/Users/" not in src
    assert "shutil.which" in src


def test_strip_fillers_removes_tics_but_keeps_real_words():
    eng = _load_engine()
    # Vocal tics and safe phrases go.
    assert eng._strip_fillers("uh, so i mean, you know, the craft was there") == "so the craft was there"
    # Meaning-bearing words survive: 'like' is a comparison, 'right' is a direction.
    out = eng._strip_fillers("an art like this, turn right, we are well past that")
    assert "like" in out and "right" in out and "well" in out
    # Empty input is safe.
    assert eng._strip_fillers("") == ""


def test_chunk_words_groups_and_handles_edges():
    eng = _load_engine()
    words = "one two three four five".split()
    assert eng._chunk_words(" ".join(words), 2) == ["one two", "three four", "five"]
    assert eng._chunk_words("", 3) == []
    assert eng._chunk_words("short", 10) == ["short"]
    # n <= 0 falls back to one chunk, never a crash.
    assert eng._chunk_words("a b c", 0) == ["a b c"]


def test_first_sentence_never_cuts_mid_thought():
    eng = _load_engine()
    text = ("You received your original training as part of the Army's remote viewing program, "
            "which was a top secret program at the time. John Smith was your main trainer.")
    hook = eng._first_sentence(text)
    assert hook.endswith(".")
    assert "at the time." in hook
    assert not hook.endswith(" at the")

    # A very long single sentence is cut at a clause boundary and closed.
    long = ("This is a long opening clause with plenty of detail, and then it keeps going "
            "for a very long time without any full stop until the final word of the sentence")
    out = eng._first_sentence(long)
    assert len(out) <= eng.COPY_HOOK_MAX + 1
    assert out.endswith(".")


def _fake_run(monkeypatch, eng, published_url=""):
    transcript = {
        "video_id": "abc",
        "title": "Test Episode",
        "channel": "Test",
        "duration": "1:00",
        "segment_count": 1,
        "transcript_path": "t.json",
        "transcript_txt": "t.txt",
        "work_dir": ".",
        "segments": [{"start": 0.0, "duration": 5.0, "text": "The 1947 Roswell incident was not a weather balloon."}],
    }
    monkeypatch.setattr(eng, "fetch_transcript", lambda url, out_dir=None: transcript)
    monkeypatch.setattr(eng, "score_moments", lambda *a, **k: [{
        "id": "C01", "start": 0.0, "end": 60.0, "duration": 60.0,
        "scores": {"total": 16}, "total": 16,
        "text": "The 1947 Roswell incident was not a weather balloon. John Smith saw the craft.",
    }])
    return eng.run("https://youtu.be/sourcevid", platforms=["x", "facebook"], published_url=published_url)


def test_run_copy_never_links_the_source_video(monkeypatch):
    eng = _load_engine()
    out = _fake_run(monkeypatch, eng)
    assert "sourcevid" not in out["copy"]["C01"]["x"]
    assert "sourcevid" not in out["copy"]["C01"]["facebook"]


def test_run_copy_links_a_published_clip_url(monkeypatch):
    eng = _load_engine()
    out = _fake_run(monkeypatch, eng, published_url="https://youtu.be/published123")
    assert "published123" in out["copy"]["C01"]["x"]
    assert "published123" in out["copy"]["C01"]["facebook"]


def _segments_for_judge():
    return [{"start": float(i), "duration": 5.0,
             "text": f"Segment {i} covers 1947 and John Smith in detail."}
            for i in range(0, 600, 5)]


def test_score_moments_judge_reranks_the_pool(monkeypatch):
    eng = _load_engine()
    import judge as judge_mod
    seen = []

    def fake_judge(model, cands, title="", **kw):
        seen.extend(c["id"] for c in cands)
        return {c["id"]: {"hook": 1, "completeness": 1, "standalone": 1, "payoff": 1,
                          "starts_clean": 1, "total": i + 1, "reason": ""}
                for i, c in enumerate(cands)}

    monkeypatch.setattr(judge_mod, "judge_candidates", fake_judge)
    clips = eng.score_moments(_segments_for_judge(), 45, 60, count=3,
                              judge_model="fake", judge_pool=8, min_score=0)
    assert len(clips) == 3
    assert len(seen) >= 8
    assert clips[0]["id"] == seen[-1]
    assert clips[0]["judge"]["total"] == len(seen)


def test_score_moments_judge_failure_keeps_keyword_rank(monkeypatch):
    eng = _load_engine()
    import judge as judge_mod
    baseline = eng.score_moments(_segments_for_judge(), 45, 60, count=3)

    def boom(*a, **k):
        raise RuntimeError("judge down")

    monkeypatch.setattr(judge_mod, "judge_candidates", boom)
    clips = eng.score_moments(_segments_for_judge(), 45, 60, count=3,
                              judge_model="fake", judge_pool=8, min_score=0)
    assert [c["id"] for c in clips] == [c["id"] for c in baseline]
    assert all("judge" not in c for c in clips)


def test_judge_batch_clamps_out_of_range_scores(monkeypatch):
    import judge as judge_mod

    def fake_post(path, payload, timeout=600, ollama_url=""):
        return {"message": {"content": json.dumps({"scores": [{
            "id": "C01", "hook": 9, "completeness": 0, "standalone": 3,
            "payoff": 4, "starts_clean": 5, "reason": "test"}]})}}

    monkeypatch.setattr(judge_mod, "_post", fake_post)
    out = judge_mod.judge_batch("m", [{"id": "C01", "text": "t", "duration": 60,
                                       "start": 0, "end": 60}])
    assert out["C01"]["hook"] == 5
    assert out["C01"]["completeness"] == 1
    assert out["C01"]["total"] == 18


def test_starts_clean_is_deterministic():
    eng = _load_engine()
    mid_thought = [{"start": 0.0, "duration": 2.0, "text": "So I asked about the program."},
                   {"start": 2.0, "duration": 2.0,
                    "text": "was that when I was a kid I loved science fiction stories?"}]
    ok, issues = eng._starts_clean(mid_thought, 1)
    assert ok is False
    assert "was" in issues[0]

    date_start = [{"start": 0.0, "duration": 2.0, "text": "1977 was the beginning of the Army program."}]
    assert eng._starts_clean(date_start, 0) == (True, [])

    after_sentence = [{"start": 0.0, "duration": 2.0, "text": "He joined the program."},
                      {"start": 2.1, "duration": 2.0, "text": "then he moved to Maryland."}]
    ok, issues = eng._starts_clean(after_sentence, 1)
    assert ok is False


def test_clean_start_penalty_is_deterministic(monkeypatch):
    eng = _load_engine()
    import judge as judge_mod
    segments = [{"start": float(i), "duration": 5.0,
                 "text": f"was the thing number {i} about 1947 and John Smith"}
                for i in range(0, 600, 5)]

    def generous(model, cands, title="", **kw):
        return {c["id"]: {"hook": 5, "completeness": 5, "standalone": 5, "payoff": 5,
                          "starts_clean": 5, "total": 25, "reason": ""} for c in cands}

    monkeypatch.setattr(judge_mod, "judge_candidates", generous)
    clips = eng.score_moments(segments, 45, 60, count=3, judge_model="fake", judge_pool=6)
    assert clips
    for c in clips:
        assert c["clean_start"] is False
        assert c["judge"]["clean_penalty"] == 2
        assert c["judge"]["total"] == 23


def test_score_floor_drops_weak_judged_clips(monkeypatch):
    eng = _load_engine()
    import judge as judge_mod
    segments = [{"start": float(i), "duration": 5.0,
                 "text": f"Segment number {i} covers 1947 and John Smith."}
                for i in range(0, 600, 5)]

    def descending(model, cands, title="", **kw):
        return {c["id"]: {"hook": 4, "completeness": 4, "standalone": 4, "payoff": 4,
                          "starts_clean": 4, "total": 20 - i, "reason": ""}
                for i, c in enumerate(cands)}

    monkeypatch.setattr(judge_mod, "judge_candidates", descending)
    clips = eng.score_moments(segments, 45, 60, count=6, judge_model="fake", judge_pool=10)
    assert 0 < len(clips) < 6
    assert all(c["judge"]["total"] >= eng.JUDGE_MIN_SCORE for c in clips)
    assert [c["judge"]["total"] for c in clips] == [20, 19, 18]

    stricter = eng.score_moments(segments, 45, 60, count=6, judge_model="fake",
                                 judge_pool=10, min_score=19)
    assert [c["judge"]["total"] for c in stricter] == [20, 19]


def test_partial_judge_does_not_pad_with_unjudged(monkeypatch):
    eng = _load_engine()
    import judge as judge_mod
    segments = [{"start": float(i), "duration": 5.0,
                 "text": f"Segment number {i} covers 1947 and John Smith."}
                for i in range(0, 600, 5)]

    def only_first(model, cands, title="", **kw):
        c = cands[0]
        return {c["id"]: {"hook": 4, "completeness": 4, "standalone": 4, "payoff": 4,
                          "starts_clean": 4, "total": 20, "reason": ""}}

    monkeypatch.setattr(judge_mod, "judge_candidates", only_first)
    clips = eng.score_moments(segments, 45, 60, count=6, judge_model="fake", judge_pool=8)
    assert len(clips) == 1
    assert clips[0]["judge"]["total"] == 20


def _absolute_judge(monkeypatch, eng):
    import judge as judge_mod

    def fake(model, cands, title="", **kw):
        return {c["id"]: {"hook": 4, "completeness": 4, "standalone": 4, "payoff": 4,
                          "starts_clean": 4, "total": 24 - i, "reason": ""}
                for i, c in enumerate(cands)}

    monkeypatch.setattr(judge_mod, "judge_candidates", fake)
    return judge_mod


def test_pairwise_wins_decide_the_order(monkeypatch):
    eng = _load_engine()
    judge_mod = _absolute_judge(monkeypatch, eng)
    seen = []

    def fake_wins(model, cands, title="", **kw):
        seen.extend(c["id"] for c in cands)
        return {c["id"]: i for i, c in enumerate(cands)}

    monkeypatch.setattr(judge_mod, "rank_pairwise", fake_wins)
    clips = eng.score_moments(_segments_for_judge(), 45, 60, count=3, judge_model="fake",
                              judge_pool=10, pairwise_pool=4)
    assert clips[0]["id"] == seen[-1]
    assert clips[0]["pairwise_wins"] == len(seen) - 1


def test_pairwise_disabled_uses_absolute_order(monkeypatch):
    eng = _load_engine()
    judge_mod = _absolute_judge(monkeypatch, eng)

    def never(model, cands, title="", **kw):
        raise AssertionError("pairwise must not run when disabled")

    monkeypatch.setattr(judge_mod, "rank_pairwise", never)
    clips = eng.score_moments(_segments_for_judge(), 45, 60, count=3, judge_model="fake",
                              judge_pool=10, pairwise=False)
    assert clips[0]["id"] == "C01"
    assert "pairwise_wins" not in clips[0]


def test_pairwise_failure_keeps_absolute_order(monkeypatch):
    eng = _load_engine()
    judge_mod = _absolute_judge(monkeypatch, eng)

    def boom(model, cands, title="", **kw):
        raise RuntimeError("pairwise down")

    monkeypatch.setattr(judge_mod, "rank_pairwise", boom)
    clips = eng.score_moments(_segments_for_judge(), 45, 60, count=3, judge_model="fake",
                              judge_pool=10)
    assert clips[0]["id"] == "C01"


def test_pairwise_swaps_order_to_cancel_position_bias(monkeypatch):
    import judge as judge_mod

    def always_first(model, a, b, title="", ollama_url=""):
        return a["id"]

    monkeypatch.setattr(judge_mod, "compare_pair", always_first)
    wins = judge_mod.rank_pairwise("m", [{"id": "A", "text": "a"}, {"id": "B", "text": "b"}])
    assert wins == {"A": 1, "B": 1}


def test_expand_start_walks_back_to_a_clean_lead_in():
    eng = _load_engine()
    segs = [
        {"start": 0.0, "duration": 3.0, "text": "So I asked him what happened next."},
        {"start": 3.0, "duration": 3.0, "text": "was that the moment you knew it was real?"},
        {"start": 6.0, "duration": 4.0, "text": "And he said yes, without hesitation."},
        {"start": 10.0, "duration": 4.0, "text": "That was the first time I believed him."},
    ]
    assert not eng._starts_clean(segs, 1)[0]
    i, expanded = eng._expand_candidate_start(segs, 1)
    assert i == 0
    assert expanded == 3.0
    assert eng._starts_clean(segs, i)[0]


def test_expand_start_respects_a_real_pause():
    eng = _load_engine()
    segs = [
        {"start": 0.0, "duration": 2.0, "text": "A clean setup sentence here."},
        {"start": 10.0, "duration": 3.0, "text": "was that when it changed for you?"},
    ]
    i, expanded = eng._expand_candidate_start(segs, 1)
    assert i == 1
    assert expanded == 0.0


def test_expand_start_prefers_sentence_boundary():
    eng = _load_engine()
    segs = [
        {"start": 0.0, "duration": 2.0, "text": "was one"},
        {"start": 2.0, "duration": 2.0, "text": "was two"},
        {"start": 4.0, "duration": 2.0, "text": "was three"},
        {"start": 6.0, "duration": 2.0, "text": "was four"},
        {"start": 8.0, "duration": 2.0, "text": "was five"},
    ]
    # index 0 opens the transcript, so it is a sentence boundary; it sits
    # within EXPAND_MAX_SECONDS, so the window walks all the way back.
    i, expanded = eng._expand_candidate_start(segs, 4)
    assert i == 0
    assert expanded == 8.0


def test_expand_start_caps_when_boundary_too_far():
    eng = _load_engine()
    segs = [
        {"start": 0.0, "duration": 4.0, "text": "was one"},
        {"start": 4.0, "duration": 4.0, "text": "was two"},
        {"start": 8.0, "duration": 4.0, "text": "was three"},
        {"start": 12.0, "duration": 4.0, "text": "was four"},
        {"start": 16.0, "duration": 4.0, "text": "was five"},
        {"start": 20.0, "duration": 4.0, "text": "was six"},
        {"start": 24.0, "duration": 4.0, "text": "was seven"},
    ]
    # start at idx 6 (t=24): the only boundary is idx 0, 24s away, beyond
    # EXPAND_MAX_SECONDS=20, so the legacy three-segment cap applies.
    i, expanded = eng._expand_candidate_start(segs, 6)
    assert i == 3
    assert expanded == 12.0


def test_score_moments_uses_expansion(monkeypatch):
    eng = _load_engine()
    calls = []
    real = eng._expand_candidate_start

    def spy(segments, i):
        calls.append(i)
        return real(segments, i)

    monkeypatch.setattr(eng, "_expand_candidate_start", spy)
    eng.score_moments(_segments_for_judge(), 45, 60, count=2)
    assert calls


def test_face_crop_returns_none_for_a_missing_video(tmp_path):
    eng = _load_engine()
    expr, note = eng._face_crop_track(str(tmp_path / "missing.mp4"), 0.0, 1.0, min_samples=2)
    assert expr is None
    assert note


def test_verify_clip_flags_a_missing_file(tmp_path):
    eng = _load_engine()
    out = eng._verify_clip("ffmpeg", str(tmp_path / "nope.mp4"), 10.0, "h", None, False)
    assert out["ok"] is False
    assert out["checks"]["file"] is False


def test_save_transcript_writes_json_and_txt(tmp_path):
    eng = _load_engine()
    segs = [{"start": 1.0, "duration": 2.0, "text": "Hello there."}]
    jp, tp = eng._save_transcript(segs, str(tmp_path))
    assert json.loads(open(jp, encoding="utf-8").read())[0]["text"] == "Hello there."
    assert "00:01 | Hello there." in open(tp, encoding="utf-8").read()
