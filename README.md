# Content Engine

One long video in, a week of content out. Paste a YouTube URL, get scored 50 to 90 second clips and per-platform social copy. No editing software.

One engine, three surfaces. Pick the one your team uses:

- **Claude Desktop** through the `.mcpb` desktop extension (Claude Code works too).
- **Hermes Agent** through the native plugin.

## What it does

Six tools, the same names on every surface:

- `ce_fetch_transcript`: fetch the timestamped transcript and metadata for a YouTube video.
- `ce_score_moments`: score transcript segments and return the top non-overlapping 50 to 90 second clip candidates. Clip length varies with each moment's score.
- `ce_write_copy`: write a first draft of per-platform social copy from a clip transcript, after the clip is published. Pass the live URL; with none it leaves the link out instead of inventing one.
- `ce_download_video`: download the source video as an mp4, once per video, and return its path for `ce_cut_clips`. A repeat call reuses the saved file.
- `ce_cut_clips`: cut clips from a downloaded video with ffmpeg, burning in subtitles, with a face-tracked vertical crop and a verification probe.
- `ce_run`: the whole pipeline in one call. Fetch, score, and draft copy.

The scoring uses four criteria, each 1 to 5, for a max of 20 plus a length bonus:

- Hook: does the first sentence open with a specific case, number, or vivid image?
- Completeness: is it a self-contained mini-story with no dangling references?
- Standalone value: does a viewer who never saw the full video still walk away with something?
- Visual payoff: does the narration line up with an illustration, photo, or footage?

Candidates are segment-aligned windows, scored, sorted, and deduped so the top picks do not overlap. The copy tool writes a deterministic first draft for X, Facebook, YouTube Shorts, TikTok, and Instagram. The agent refines the draft in chat.

## Setup (all surfaces)

Three free tools must be on PATH:

- **Python 3.9 or newer**: runs the engine and the MCP server.
- **yt-dlp**: downloads transcripts and the source video.
- **ffmpeg** with ffprobe: cuts the clips.

Windows:

```powershell
winget install -e --id Python.Python.3.12
winget install -e --id yt-dlp.yt-dlp
winget install -e --id Gyan.FFmpeg
```

macOS:

```bash
brew install python yt-dlp ffmpeg
```

Open a new terminal after installing so PATH picks the tools up. Optional extras: `pip install opencv-python-headless` enables the face-aware vertical crop (without it, vertical clips use a center crop); `pip install faster-whisper` enables the no-caption fallback.

Check any machine with:

```bash
python ce_cli.py doctor
```

It prints the version of each tool, the work dir, and the exact install line for anything missing.

Work files live in `~/.content-engine` by default. Set `CE_HOME` to move it.

## Install in Claude Desktop (the app)

Send a colleague the file `dist/content-engine.mcpb`, or rebuild it with `python scripts/build_mcpb.py`.

Step-by-step setup guide with screenshots, made to forward to a colleague: `docs/content-engine-setup.pdf` (same content as `docs/content-engine-setup.html`).

1. Double-click the `.mcpb` file, or drag it into the Claude Desktop window.
2. Click **Install** in the extension dialog, then confirm.
3. Claude Desktop asks for one setting: **Python command**. Leave it as `python` on Windows, `python3` on a Mac. Click **Save**.
4. Turn the extension toggle **on**.
5. In any chat, paste a YouTube link and ask: "Run Content Engine on this video and give me the top 3 clips with copy."

The setting can be changed later: **Settings > Extensions > Content Engine > Configure**. If the machine cannot find Python, put the full path to `python.exe` (or `python3`) in that field.

The extension connects Claude to the six tools listed above. It also exposes a `content-engine-workflow` prompt that returns the full operating manual: pick the clips, cut them, publish, then write copy with the live URL.

## Install in Hermes Agent

```bash
hermes plugins install PXMichael/content-engine
hermes plugins enable content-engine
```

Or from the catalog once listed:

```bash
hermes plugins install content-engine
```

## Install in Claude Code

```bash
claude plugin marketplace add PXMichael/content-engine
```

then, inside Claude Code:

```
/plugin install content-engine --marketplace PXMichael/content-engine
```

The plugin bundles the same MCP server plus `skills/content-engine/SKILL.md`, the operating manual. `claude plugin validate . --strict` passes on the repo root.

## Demo

Paste a long YouTube URL and ask for clips:

```
Run Content Engine on https://www.youtube.com/watch?v=aircAruvnKk and give me the top 3 clips with copy.
```

The engine fetches the transcript, scores the moments, and returns the top clips with a first draft of the copy. About 8 seconds for an 18 minute video.

In Claude Desktop, ask Claude to cut the clips you picked. It downloads the source with `ce_download_video` and cuts with `ce_cut_clips`. Finished clips land in the work dir under `~/.content-engine`.

From a terminal, download the source once and run the cut step with the transcript:

```bash
python ce_cli.py download "<url>" --out <folder>
python ce_cli.py cut --video <folder>/<video_id>.mp4 --clips clips.json --transcript <transcript.json> --dest <folder>/clips
```

`clips.json` is a JSON list: `[{"label": "phoenix-1", "orientation": "v", "start": 412.0, "end": 489.5}]`. `orientation` is `v` for TikTok, Shorts, Reels and `h` for X, Facebook, YouTube. `--dest` copies the finished clips and their `.srt` files to a folder you can open.

## How it works

1. **Fetch**: yt-dlp downloads the English captions (manual or auto-generated) and writes a VTT file. The engine parses the VTT into timestamped segments.
2. **Score**: the engine builds segment-aligned candidate windows, scores each on hook, completeness, standalone value, and visual payoff, then picks the top non-overlapping windows.
3. **Cut**: ffmpeg cuts each window, burns the subtitles, and writes horizontal and vertical mp4s.
4. **Publish**: you post the clip and get its real public URL. This step is yours; the engine does not post anywhere.
5. **Copy**: write the per-platform draft LAST, after the clip is published, passing the live URL. Copy never invents a link: if you do not pass the published URL, the draft leaves the link out. X and Facebook get the real link. Shorts and TikTok get "Link in bio."

## Command line

`ce_cli.py` is the same engine without an agent. Every subcommand prints JSON:

| Command | What it does |
|---|---|
| `doctor [--json]` | check Python, yt-dlp, ffmpeg, ffprobe, work dir, optional extras |
| `fetch <url>` | transcript and metadata |
| `score --transcript <json>` | scored clips |
| `text --transcript <json> --start S --end E` | full spoken text in a window |
| `copy --text-file <f> --platforms ... --url ...` | per-platform draft |
| `download <url> --out <folder>` | source video via yt-dlp |
| `cut --video --clips --transcript --dest` | cut, subtitle, verify, export |
| `run <url>` | fetch, score, copy in one call |

## MCP server

`ce_mcp.py` is a stdlib-only MCP server over stdio. It reuses the Hermes tool handlers, so tool names and arguments match across surfaces. Claude Desktop starts it through the bundle, Claude Code starts it from `.mcp.json`, and any other MCP client can run `python ce_mcp.py`.

## Security notes

- The engine reads no secrets and no `.env` files. It needs no credentials.
- It calls yt-dlp and ffmpeg through list-form subprocess calls with no shell.
- Every URL is restricted to `https://` on `youtube.com`, `www.youtube.com`, `m.youtube.com`, or `youtu.be` before yt-dlp sees it. Values starting with `-` are rejected so they cannot become yt-dlp options, and `--` is passed before the URL in both calls.
- Every output path is confined to the work dir (`~/.content-engine`, or `CE_HOME`). An absolute or `../` `out_dir` is rejected, and clip labels are limited to `[A-Za-z0-9_-]`. The CLI's `--dest` copies finished files out to a folder you choose.
- It makes network calls only to YouTube, plus one download of the OpenCV face model from GitHub when face tracking is on.
- The copy tool writes a first draft. It does not post anywhere. You review and post.

## Development

Validate the manifests:

```bash
hermes plugins validate . --install-deps
claude plugin validate . --strict --profile directory
npx @anthropic-ai/mcpb validate mcpb/manifest.json
```

Run tests:

```bash
python -m pytest tests/ -q
```

Rebuild the Claude Desktop bundle after changing the engine:

```bash
python scripts/build_mcpb.py
```

## License

MIT
