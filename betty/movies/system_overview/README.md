# Betty: system overview movie

`system_overview.mp4` is a 62 s, 1920x1080 H.264 video with no voice-over and no audio. It explains how the whole
Betty system works in a paper-cutout stop-motion style. Every frame is drawn in code by
`make_movie.py` with Pillow: felt/paper sprites with rough hand-cut edges and drop shadows,
popping and sliding in at 10 fps; each frame is held for 3 frames of the 30 fps file. Pieces hold still once
they land, so the text is easy to read. `--shake 1` brings back the original per-frame wobble and light flicker.

## Re-render

```bash
cd betty/movies/system_overview
python3 make_movie.py                  # writes system_overview.mp4 (~1 min on 8 cores)
python3 make_movie.py --still 25.0     # one PNG of the frame at 25.0 s, for checking a layout
python3 make_movie.py --shake 1        # the original wobbly stop-motion version
```

It needs Python 3 with Pillow, numpy and fontTools, plus `ffmpeg` on the PATH. Frames are piped straight
into ffmpeg, so no frame files are written. The fonts are the macOS system fonts Chalkboard SE,
Avenir Next, Menlo and Apple Color Emoji.

## Scenes

| # | Time | Scene |
|---|---|---|
| – | 0–6 s | Title: Betty, a walkie-talkie unicorn; ME193; Qwen2.5-1.5B on the Uno Q, no cloud |
| 1 | 6–15 s | What's inside: Uno Q (Linux + STM32 mouth), ESP32-S3 body, Wi-Fi HTTP between them, laptop helpers |
| 2 | 15–23 s | She hears you: kid → listen.py → whisper.cpp → wake word → HTTPS `/api/command` (MQTT backup) |
| 3 | 23–32.5 s | She makes a plan: sanitize → instant rule → guard → LLM → grounding → validated plan → skills; GBNF tokens `[["send","jakey"]]` |
| 4 | 32.5–41 s | Skills run: `record_message(jakey)` with TTS, jingles, the mic recording, and the LED mouth animating |
| 5 | 41–49.5 s | Jakey answers from the phone web app (HTTPS :7000); the announcement; "play my messages" |
| 6 | 49.5–56.5 s | Extras: IMU reactions ("Weee!", "Can I have a hug?"), chat, and refusals |
| 7 | 56.5–62 s | Whole-system diagram + "Betty 🦄" end card |

All labels follow `betty/README.md`, `betty/CLAUDE.md` and the code. The mouth bitmaps are copied from
`uno_q_hat/sketch/sketch.ino`, the compact plan format and grammar come from `llm_engine.py`, and the spoken lines are from
`persona.py`. Timings and layouts live in the `scene_*` functions and the `SCENES` table.
