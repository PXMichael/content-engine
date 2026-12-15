---
name: content-engine
description: Turn one long YouTube video into scored 50 to 90 second clips and per-platform social copy. Use when the user pastes a YouTube link and asks for clips, Shorts, Reels, TikTok cuts, "best moments", "clip this video", "Content Engine", or a week of content from one video.
---

# Content Engine

One long video in, a week of content out.

The engine is deterministic Python. It fetches the transcript, scores candidate moments, cuts clips with ffmpeg, and drafts copy for X, Facebook, YouTube Shorts, TikTok and Instagram. You bring the editorial judgment: pick the winning clips, tighten the copy in the client's voice, and handle anything the engine cannot.

## Tools

If the `ce_*` MCP tools are available (`ce_run`, `ce_fetch_transcript`, `ce_score_moments`, `ce_write_copy`, `ce_download_video`, `ce_cut_clips`), use them directly. In a chat app with no shell, such as Claude Desktop, they are the only path.

If they are not available, run the same engine from the plugin root through Bash:

| Step | Command |
|---|---|
| Health check | `python ce_cli.py doctor` |
| Fetch, score, draft copy | `python ce_cli.py run "<url>" --count 6 --pretty` |
| Transcript only | `python ce_cli.py fetch "<url>" --pretty` |
| Score only | `python ce_cli.py score --transcript <transcript.json> --pretty` |
| Full text of a moment | `python ce_cli.py text --transcript <transcript.json> --start 412 --end 489.5` |
| Download source video | `python ce_cli.py download "<url>" --out <folder> --pretty` |
| Cut clips | `python ce_cli.py cut --video <mp4> --clips clips.json --transcript <transcript.json> --dest <folder> --pretty` |
| Copy for a live clip | `python ce_cli.py copy --text-file <file> --platforms x,facebook,shorts,tiktok --url "<live url>" --pretty` |

On macOS use `python3` if `python` is not found.

## First run: check the install

Run `python ce_cli.py doctor` (or `doctor --json`). It checks Python, `yt-dlp`, `ffmpeg`, `ffprobe`, the work dir, and optional extras.

If a tool is missing, give the user the install line and ask them to run it:

- Windows: `winget install -e --id yt-dlp.yt-dlp` and `winget install -e --id Gyan.FFmpeg`
- macOS: `brew install yt-dlp ffmpeg`
- Python itself: `winget install -e --id Python.Python.3.12` on Windows, `brew install python` on macOS

After an install, a new terminal (or a restart of Claude Code) is needed for PATH to update.

## Workflow

1. **Run the engine on the URL.** `ce_run` (or CLI `run`) returns the video, the transcript path, the top clips with scores and text, and a first-draft copy per clip.
2. **Pick the clips.** Read every candidate. The engine's scores are a filter, not a verdict: swap in a stronger moment if the text shows one, drop weak picks, and say in one line per clip why you chose it. Ask how many clips the user wants if they have not said.
3. **Pull the full text of each pick.** The preview text is capped at 600 characters. Before judging or writing final copy, get the whole spoken passage with the `text` command or from the transcript JSON between `start` and `end`.
4. **Download the source video once.** Call `ce_download_video` with the same URL and pass the `path` it returns to `ce_cut_clips` as `video_path`. From a shell, `python ce_cli.py download "<url>" --out <folder>` saves `<video_id>.mp4`. A repeat call for the same video reuses the saved file, so if a long download times out, call it again.
5. **Write `clips.json`.** A JSON list, one entry per cut:

   ```json
   [{"label": "phoenix-1", "orientation": "v", "start": 412.0, "end": 489.5},
    {"label": "phoenix-1-wide", "orientation": "h", "start": 412.0, "end": 489.5}]
   ```

   `label`: letters, digits, `_` or `-` only. `orientation`: `v` for TikTok, Shorts, Reels; `h` for X, Facebook, YouTube. Keep the engine's start and end unless the text shows the cut lands mid-sentence.

6. **Cut them.** Call `ce_cut_clips` with the transcript segments, or run the `cut` command. The engine trims silence, normalizes loudness to -14 LUFS, burns word-chunked subtitles from the transcript, face-tracks the vertical crop when OpenCV is installed, and probes every file.
7. **Check the results and report.** Every clip returns `verified`, `size_mb`, `duration`, `crop_mode` (`face` or `center`), `subs` (cue count) and `output` (the file path). The CLI also returns `dest_path` when `--dest` copied the file out. List the output folder and each clip's status in a short table. When `verified` is false, read `verify.notes` and tell the user what failed. Do not call a clip done on a failed probe.
8. **Copy comes last.** Never invent a link and never use the source video URL as the clip link. If the clip is not published yet, leave the link out. After the user publishes and gives you the live URL, run `ce_write_copy` with the real clip text and that URL.

## Copy rules

- The engine's copy is a scaffold. Rewrite it before handing it over: hook first, plain sentences, client voice.
- If a PX brand or voice skill is available for that client, load it first. If you do not know which client this is for, ask.
- No em dashes. No "delve", "tapestry", "it's worth noting", "in the realm of", "leverage", "synergy", "circle back".
- X and Facebook get the real link. Shorts, TikTok and Instagram get "Link in bio."
- Deliver copy paste-ready: one block per platform, no placeholders, no notes in the copy itself.

## Limits to respect

- Output paths stay inside the Content Engine work dir (`~/.content-engine` by default, or `CE_HOME`). On the CLI, always pass `--dest` on `cut` so finished files land in a folder the user can open. Through the MCP tools, finished clips stay in the work dir: give the user the folder that holds each `output` path.
- Face-aware vertical crop needs OpenCV (`pip install opencv-python-headless`). Without it, vertical clips use a center crop and `crop_mode` reads `center`.
- No captions on the video: the engine falls back to youtube-transcript-api, then to faster-whisper if installed. If fetch fails with "No transcript found", tell the user the video has no captions available.
- The engine never posts. The user publishes; you write copy after.
- The Ollama judge (`judge_model`) is optional and off by default. Do not turn it on unless the user already runs Ollama.
- The `ce_run` / `run` copy block is a pre-publish scaffold. It has no link by design.
