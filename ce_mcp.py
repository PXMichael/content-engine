#!/usr/bin/env python3
"""Content Engine MCP server over stdio (stdlib only).

Speaks newline-delimited JSON-RPC 2.0 on stdin and stdout, the MCP stdio
transport. Reuses the same six handlers the Hermes plugin registers, so the
tool names and arguments are identical: ce_run, ce_fetch_transcript,
ce_score_moments, ce_write_copy, ce_download_video, ce_cut_clips.

Run: python ce_mcp.py
"""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

os.environ.setdefault("CE_HOME", str(Path.home() / ".content-engine"))

import tools as ce_tools  # noqa: E402

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "content-engine"


def _version() -> str:
    try:
        for line in (HERE / "plugin.yaml").read_text(encoding="utf-8").splitlines():
            if line.startswith("version:"):
                return line.split(":", 1)[1].strip().strip('"').strip("'")
    except OSError:
        pass
    return "0.0.0"


TOOL_DEFS = [
    {
        "name": schema["name"],
        "description": schema["description"],
        "inputSchema": schema["parameters"],
    }
    for schema, _ in ce_tools.TOOLS
]
HANDLERS = {schema["name"]: handler for schema, handler in ce_tools.TOOLS}

PROMPT_NAME = "content-engine-workflow"

INSTRUCTIONS = (
    "Content Engine turns one long YouTube video into scored 50 to 90 second clips "
    "and per-platform social copy. Workflow: run ce_run on the URL, pick the clips "
    "with the user, download the source once with ce_download_video, then cut them "
    "with ce_cut_clips, passing the returned path as video_path (clips need label, "
    "orientation 'v' or 'h', start, end; pass segments so subtitles burn in). "
    "Copy is written LAST: "
    "call ce_write_copy with the PUBLISHED clip URL after the clip is live. Never "
    "invent a URL and never use the source video URL as the clip link. Clip preview "
    "text is capped at 600 characters, so read transcript.json for the full passage "
    "before writing final copy. Output files stay in the Content Engine work dir; "
    "report each clip's verified status and path. No em dashes in copy."
)


def _workflow_text() -> str:
    """The operating manual, from the bundled SKILL.md when present."""
    for candidate in (HERE / "SKILL.md", HERE / "skills" / "content-engine" / "SKILL.md"):
        try:
            return candidate.read_text(encoding="utf-8")
        except OSError:
            continue
    return INSTRUCTIONS


def _call_tool(name: str, arguments: dict) -> dict:
    handler = HANDLERS.get(name)
    if handler is None:
        return {
            "content": [{"type": "text", "text": json.dumps({"error": "unknown tool: " + str(name)})}],
            "isError": True,
        }
    text = handler(arguments or {})
    is_error = False
    try:
        payload = json.loads(text)
        if isinstance(payload, dict) and "error" in payload and "result" not in payload:
            is_error = True
    except Exception:
        pass
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def _ok(msg_id, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _err(msg_id, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def handle(msg: dict):
    """Return a response dict, or None when the message takes no reply."""
    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "initialize":
        return _ok(msg_id, {
            "protocolVersion": params.get("protocolVersion") or PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}, "prompts": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": _version()},
            "instructions": INSTRUCTIONS,
        })
    if method == "notifications/initialized":
        return None
    if method == "ping":
        return _ok(msg_id, {})
    if method == "tools/list":
        return _ok(msg_id, {"tools": TOOL_DEFS})
    if method == "tools/call":
        return _ok(msg_id, _call_tool(params.get("name", ""), params.get("arguments") or {}))
    if method == "prompts/list":
        return _ok(msg_id, {"prompts": [{
            "name": PROMPT_NAME,
            "description": "Content Engine workflow: pick clips, cut them, write copy after publishing",
            "arguments": [],
        }]})
    if method == "prompts/get":
        name = params.get("name")
        if name != PROMPT_NAME:
            return _err(msg_id, -32602, "unknown prompt: " + str(name))
        return _ok(msg_id, {
            "description": "Content Engine workflow",
            "messages": [{"role": "user", "content": {"type": "text", "text": _workflow_text()}}],
        })
    if msg_id is None:
        return None
    return _err(msg_id, -32601, "method not found: " + str(method))


def main() -> None:
    stdin = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace")
    stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception as e:  # noqa: BLE001
            print(f"content-engine mcp: bad json: {e}", file=sys.stderr)
            continue
        if not isinstance(msg, dict):
            continue
        try:
            resp = handle(msg)
        except Exception as e:  # noqa: BLE001
            resp = _err(msg.get("id"), -32603, "internal error: " + str(e))
        if resp is None:
            continue
        stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        stdout.flush()


if __name__ == "__main__":
    main()
