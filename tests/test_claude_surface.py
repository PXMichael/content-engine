"""Tests for the Claude surfaces: CLI, MCP server, and the Claude Desktop bundle.

These run offline. The MCP server and CLI are spawned as real subprocesses so
the tests exercise the exact entry points Claude uses.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(tmp_path):
    env = dict(os.environ)
    env["CE_HOME"] = str(tmp_path / "ce_home")
    return env


def _segments(duration_s=600, step=5):
    out = []
    for i in range(0, duration_s, step):
        out.append({
            "start": float(i),
            "duration": float(step),
            "text": ("In 1947 a pilot named Kenneth Arnold reported nine objects "
                     f"near Mount Rainier and the story ran nationwide. Segment {i}."),
        })
    return out


def test_ce_home_overrides_hermes_home(monkeypatch, tmp_path):
    sys.path.insert(0, str(ROOT))
    import engine
    monkeypatch.setenv("CE_HOME", str(tmp_path))
    assert engine._plugin_work_dir().resolve() == (tmp_path / "plugin-data" / "content-engine").resolve()


def test_doctor_json_shape(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "ce_cli.py"), "doctor", "--json"],
                       capture_output=True, text=True, timeout=60, env=_env(tmp_path))
    payload = json.loads(r.stdout)
    assert "checks" in payload and "work_dir" in payload
    assert set(payload["checks"]) == {"yt-dlp", "ffmpeg", "ffprobe"}
    assert isinstance(payload["ok"], bool)
    assert r.returncode in (0, 1)


def test_copy_links_only_where_allowed(tmp_path):
    r = subprocess.run(
        [sys.executable, str(ROOT / "ce_cli.py"), "copy",
         "--text", "In 1947 nine objects flew past Mount Rainier. The story ran nationwide.",
         "--platforms", "x,facebook,tiktok", "--url", "https://youtube.com/shorts/live123"],
        capture_output=True, text=True, timeout=60, env=_env(tmp_path))
    assert r.returncode == 0, r.stdout + r.stderr
    out = json.loads(r.stdout)
    assert "https://youtube.com/shorts/live123" in out["x"]
    assert "https://youtube.com/shorts/live123" in out["facebook"]
    assert "Link in bio." in out["tiktok"]
    assert "youtube.com/shorts" not in out["tiktok"]


def test_copy_without_url_invents_nothing(tmp_path):
    r = subprocess.run(
        [sys.executable, str(ROOT / "ce_cli.py"), "copy",
         "--text", "The pattern shows up in every report he collected."],
        capture_output=True, text=True, timeout=60, env=_env(tmp_path))
    out = json.loads(r.stdout)
    assert "http" not in json.dumps(out)


def test_score_from_transcript_file(tmp_path):
    t = tmp_path / "transcript.json"
    t.write_text(json.dumps({"segments": _segments()}), encoding="utf-8")
    r = subprocess.run(
        [sys.executable, str(ROOT / "ce_cli.py"), "score", "--transcript", str(t), "--count", "2",
         "--no-pairwise"],
        capture_output=True, text=True, timeout=120, env=_env(tmp_path))
    assert r.returncode == 0, r.stdout + r.stderr
    clips = json.loads(r.stdout)
    assert 1 <= len(clips) <= 2
    for c in clips:
        assert {"id", "start", "end", "duration", "total", "text"} <= set(c)
        assert 50 <= c["duration"] <= 90
    if len(clips) == 2:
        a, b = sorted(clips, key=lambda x: x["start"])
        assert b["start"] >= a["end"] - 0.01


def test_text_command_returns_full_passage(tmp_path):
    t = tmp_path / "transcript.json"
    t.write_text(json.dumps({"segments": _segments(120)}), encoding="utf-8")
    r = subprocess.run(
        [sys.executable, str(ROOT / "ce_cli.py"), "text", "--transcript", str(t),
         "--start", "10", "--end", "40"],
        capture_output=True, text=True, timeout=60, env=_env(tmp_path))
    out = json.loads(r.stdout)
    assert out["segments"] >= 4
    assert "Mount Rainier" in out["text"]


def _mcp_roundtrip(messages, tmp_path):
    stdin = "".join(json.dumps(m) + "\n" for m in messages)
    r = subprocess.run([sys.executable, str(ROOT / "ce_mcp.py")], input=stdin,
                       capture_output=True, text=True, timeout=60, env=_env(tmp_path))
    assert r.returncode == 0, r.stderr
    return [json.loads(line) for line in r.stdout.splitlines() if line.strip()]


def test_mcp_handshake_and_tools_list(tmp_path):
    replies = _mcp_roundtrip([
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ], tmp_path)
    assert len(replies) == 2  # the notification gets no reply
    init = replies[0]["result"]
    assert init["serverInfo"]["name"] == "content-engine"
    assert "tools" in init["capabilities"] and "prompts" in init["capabilities"]
    assert init.get("instructions")
    names = {t["name"] for t in replies[1]["result"]["tools"]}
    assert names == {"ce_fetch_transcript", "ce_score_moments", "ce_write_copy",
                     "ce_download_video", "ce_cut_clips", "ce_run"}
    for t in replies[1]["result"]["tools"]:
        assert t["inputSchema"]["type"] == "object"


def test_mcp_tool_call_write_copy(tmp_path):
    replies = _mcp_roundtrip([
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
         "params": {"name": "ce_write_copy", "arguments": {
             "clip_text": "In 1947 nine objects flew past Mount Rainier.",
             "platforms": ["x", "shorts"], "url": "https://youtu.be/abc"}}},
    ], tmp_path)
    res = replies[1]["result"]
    assert res["isError"] is False
    body = json.loads(res["content"][0]["text"])
    assert "https://youtu.be/abc" in body["result"]["x"]
    assert "http" not in body["result"]["shorts"]


def test_mcp_unknown_tool_is_error(tmp_path):
    replies = _mcp_roundtrip([
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
         "params": {"name": "nope", "arguments": {}}},
    ], tmp_path)
    assert replies[0]["result"]["isError"] is True


def test_mcp_prompt_returns_workflow(tmp_path):
    replies = _mcp_roundtrip([
        {"jsonrpc": "2.0", "id": 1, "method": "prompts/list"},
        {"jsonrpc": "2.0", "id": 2, "method": "prompts/get",
         "params": {"name": "content-engine-workflow"}},
    ], tmp_path)
    assert any(p["name"] == "content-engine-workflow" for p in replies[0]["result"]["prompts"])
    text = replies[1]["result"]["messages"][0]["content"]["text"]
    assert "Content Engine" in text


def _version_from_plugin_yaml():
    for line in (ROOT / "plugin.yaml").read_text(encoding="utf-8").splitlines():
        if line.startswith("version:"):
            return line.split(":", 1)[1].strip().strip('"')
    raise AssertionError("no version in plugin.yaml")


def test_claude_plugin_manifests():
    version = _version_from_plugin_yaml()
    plugin = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    market = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
    assert plugin["name"] == "content-engine"
    assert plugin["version"] == version
    for rel in plugin["skills"]:
        assert (ROOT / rel / "SKILL.md").exists()
    entry = next(p for p in market["plugins"] if p["name"] == "content-engine")
    assert entry["version"] == version
    assert entry["source"] == "./"
    mcp = json.loads((ROOT / ".mcp.json").read_text(encoding="utf-8"))
    args = mcp["mcpServers"]["content-engine"]["args"]
    assert any(a.endswith("ce_mcp.py") for a in args)


def test_cli_download_out_folder_and_default(monkeypatch, tmp_path):
    monkeypatch.setenv("CE_HOME", str(tmp_path / "home"))
    sys.path.insert(0, str(ROOT))
    import ce_cli
    eng = ce_cli.engine
    monkeypatch.setattr(eng, "_ytdlp", lambda: "yt-dlp")

    class Done:
        returncode = 0
        stderr = ""

    def fake_run(cmd, **kw):
        Path(cmd[cmd.index("-o") + 1].replace("%%", "%")).write_bytes(b"0" * 64)
        return Done()

    monkeypatch.setattr(eng.subprocess, "run", fake_run)
    parser = ce_cli.build_parser()
    code, res = ce_cli.cmd_download(parser.parse_args(
        ["download", "https://youtu.be/dQw4w9WgXcQ", "--out", str(tmp_path / "mine")]))
    assert code == 0
    assert res["path"] == str((tmp_path / "mine" / "dQw4w9WgXcQ.mp4").resolve())
    code, res = ce_cli.cmd_download(parser.parse_args(
        ["download", "https://youtu.be/dQw4w9WgXcQ"]))
    assert code == 0 and Path(res["path"]).parent.name == "downloads"


def test_mcpb_bundle_ships_every_documented_file():
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_mcpb
    files = set(build_mcpb.FILES)
    # judge.py backs the judge_model option; ce_cli.py backs the SKILL.md CLI table.
    assert {"engine.py", "tools.py", "ce_mcp.py", "judge.py", "ce_cli.py"} <= files
    for name in files:
        assert (ROOT / name).exists(), name


def test_mcpb_manifest_matches_version():
    version = _version_from_plugin_yaml()
    m = json.loads((ROOT / "mcpb" / "manifest.json").read_text(encoding="utf-8"))
    assert m["manifest_version"] == "0.3"
    assert m["version"] == version
    assert m["server"]["entry_point"] == "ce_mcp.py"
    assert "python" in m["server"]["mcp_config"]["command"]
    assert (ROOT / ".claude-plugin" / "icon.png").exists()
    assert "win32" in m["compatibility"]["platforms"]
