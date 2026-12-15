#!/usr/bin/env python3
"""Build dist/content-engine.mcpb, the Claude Desktop extension bundle.

Stages only the files the MCP server needs, then calls the MCPB CLI to pack
them. Requires Node (npx) for the pack step only.

Run from anywhere:  python scripts/build_mcpb.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
# Every module the server can import, plus the CLI that SKILL.md documents.
# judge.py is imported only when a judge model is set; ce_cli.py is the shell
# fallback. Leaving either out breaks a documented path without an error.
FILES = ("engine.py", "tools.py", "ce_mcp.py", "judge.py", "ce_cli.py", "plugin.yaml")
SKILL = ROOT / "skills" / "content-engine" / "SKILL.md"
ICON = ROOT / ".claude-plugin" / "icon.png"
MANIFEST = ROOT / "mcpb" / "manifest.json"


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    out = DIST / (manifest["name"] + ".mcpb")
    stage = Path(tempfile.mkdtemp(prefix="ce-mcpb-"))
    try:
        for name in FILES:
            shutil.copy2(ROOT / name, stage / name)
        shutil.copy2(SKILL, stage / "SKILL.md")
        shutil.copy2(ICON, stage / "icon.png")
        shutil.copy2(MANIFEST, stage / "manifest.json")

        DIST.mkdir(parents=True, exist_ok=True)
        if out.exists():
            out.unlink()
        cmd = ["npx", "--yes", "@anthropic-ai/mcpb", "pack", str(stage), str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True, shell=(sys.platform == "win32"))
        if r.returncode != 0:
            print(r.stdout)
            print(r.stderr, file=sys.stderr)
            return r.returncode
        print(r.stdout.strip())
        print("built", out, round(out.stat().st_size / 1024, 1), "KB")
        return 0
    finally:
        shutil.rmtree(stage, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
