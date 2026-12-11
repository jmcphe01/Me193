# Betty: unicorn plushie agent (ME193 final)

Betty is named after Betty Shannon, mathematician and Claude Shannon's wife. She is a
cute unicorn plushie with the Uno Q sewn inside (its LED matrix is her mouth). Since
2026-12-09 she is a friendly, helpful **walkie-talkie friend** (like Toymail Talkies):
the kid records voice messages for named contacts (Mommy, Jakey, edited in the phone web
app), and hears the ones they send back. She still chats a little and knows her limits.
Commands arrive over MQTT (from `listen.py`, the always-listening laptop mic, or typed);
exact phrases are planned instantly by rules, everything else by the local LLM. IMU
reactions (tipped -> "Weee!", picked up -> "Can I have a hug?") need no LLM.

## Two nodes, no wires between them

- **Hat: Arduino Uno Q 4GB** (`uno_q_hat/`, an Arduino App Lab app)
  - `python/` runs on the Linux side: MQTT client, planner (rules or LLM), skills, TTS.
  - `sketch/sketch.ino` runs on the STM32: 8x13 LED matrix + RGB status LEDs, called
    over the Bridge (`display_text`, `display_icon`, `set_status`).
- **Body: ESP32-S3 N16R8** (`esp32_plushie/`): HTTP server on local Wi-Fi, API in
  `esp32_plushie/API.md` (`/health`, `/imu`, `/imu/calibrate`, `/imu/events`, `/record`,
  `/jingle`, `/play_wav`, ...). MAX98357A amp (BCLK 5, LRC 6, DIN 7, 3V3, GAIN to GND)
  + 2" 4 ohm speaker, MPU6050 IMU on SDA 42 / SCL 39 (the BMP280 squeeze bulb is
  unplugged), INMP441 mic (15/16/17). Every clip is auto-gained to full volume.
  WiFiMulti (school + home), ArduinoOTA. Flash with arduino-cli (see README).
- **Phone web app** (`uno_q_hat/python/web.py` + `uno_q_hat/web/index.html`): served by
  the Uno Q on port 7000, HTTPS with a self-signed cert in `uno_q_hat/certs/` (phones
  only allow the mic on secure pages). Messages + contacts: `python/messages.py`, stored
  in `uno_q_hat/.betty_data/` on the board (dot-folder: deploys never overwrite it).

- **Laptop stand-in** (`laptop_body/laptop_body.py`): same HTTP API, plays audio on the
  Mac speakers, fake IMU. Used while the ESP32 isn't available; `ESP32_HOST` in
  `config.py` points at whichever is in use.
- Models (`uno_q_hat/models/*.gguf`) and the Piper voice (`uno_q_hat/voices/`) are
  downloaded on the board only, never committed.

## MQTT (name = `jake`)

- Broker `ws://test.mosquitto.org:8080` (public!).
- Subscribe ONLY to `ME193/q/jake/cmd`. Reply on `jake`. Status JSON on `jake/status`.
- Never subscribe to `#` or to `jake` (feedback loop).

## Hard constraints (do not violate)

1. LLM runs 100% on the Uno Q via llama.cpp. No cloud LLM calls, ever.
2. Q4_K_M GGUF, <= 1.7B params (~1.3 GB), `n_ctx=1024`, model loaded once and kept.
3. Timeouts: 15 s LLM, 3 s per ESP32 HTTP call, bounded LED display time.
4. Sanitize every MQTT payload: ASCII only, matrix text <= 64 chars.
5. Bridge: max 256 bytes per call. Never call `Bridge.call()` or `Monitor.print()` inside
   a `Bridge.provide()` callback (deadlock).

## Personality rules

Betty's personality lives only in the *wording* (speech, chat, replies, refusals):
friendly, cheerful, simple words for a small kid (no longer the unnerving persona). The
JSON plan structure is fixed by the grammar. LLM-written lines are short (one sentence).
Every canned line is in `python/persona.py`. The matrix icon set is
`none | happy | sad | thinking | confused | neutral | talking` (mouth shapes behind
the mouth cutout; happy is the resting mouth, talking animates while she speaks).

The user's reading of the assignment: an LLM must run on the Arduino; the laptop may run
helpers (e.g. realistic TTS, speech-to-text). Betty's words still come from the Uno Q.
Laptop helpers: `listen.py` (whisper.cpp STT, wake word), `voice/voice_server.py`
(Kokoro TTS; `python/laptop_voice.py` on the board falls back to Piper),
`debug_dash/dash.py`. They reach Betty directly over Wi-Fi through her web app
(`/api/command`, `/api/debug/stream`, `/api/voice`), with MQTT as the backup.

## Skills (the only actions that exist)

`display_matrix(text, mode: scroll|icon, icon)`, `speak_audio(text)`, `read_imu()`,
`mqtt_reply(message)`, `chat(text)` (spoken + published; kept only when no command step
was asked for), `unsupported_request(reason)`, and the walkie-talkie skills
`record_message(person)`, `play_new()`, `play_last(person)`, `play_tune()`. The LLM's
grammar only allows the current contact ids as `person`; it is rebuilt when contacts
change (the names are not in the prompt, so no re-warm). Announcements, IMU reactions
and squeezes are fixed lines from persona.py, no LLM. Plans are
`{"actions": [{"skill": ..., "args": {...}}, ...]}`, max 6 actions.

## Deploying

The App Lab copy lives at `~/ArduinoApps/betty`, which is a symlink to
`uno_q_hat/`. Deploy from `~/ArduinoApps` with `python3 tools/deploy.py betty`
(see `~/ArduinoApps/CLAUDE.md`). Never ssh/scp by hand.

## Testing off-board

```
cd betty
.venv/bin/python -m pytest tests -q
.venv/bin/python uno_q_hat/python/main.py --mock-mcu --mock-esp32 --name jake
```

`arduino.app_utils` only exists on the board; `devices.py` falls back to mocks.

## Stages

1. Deterministic plumbing, rule-based planner (`rule_parser.py`), no LLM.
2. Benchmark >= 2 GGUF models on the Uno Q (`benchmarks/`).
3. GBNF-constrained LLM planner (`llm_engine.py`) + `guard.py`; the rule parser is the fallback when the LLM times out.
4. Hardening, CLI flags, README.
