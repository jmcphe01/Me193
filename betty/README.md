# Betty 🦄

A unicorn plushie (ME193 final project), named after Betty Shannon. She's a friendly
**walkie-talkie friend** for a kid, like a Toymail Talkie: the kid says "send Jakey a
message", talks for up to 30 s, and Jakey hears it in a web app on his phone; messages
Jakey records there are announced by Betty and played when the kid asks. She also
chats a little, knows her limits, says "Weee!" when she's tipped over and "Can I have
a hug?" when she's picked up. She plans with a language model running **entirely on
her Arduino Uno Q** (exact phrases are matched instantly by rules first), and answers
with her LED-matrix mouth, her voice and her IMU.

```
 MQTT  ME193/q/jake/cmd ──▶  Uno Q hat (Linux)                         ┌──▶ reply topic  jake
                              sanitize → planner → validate → skills ──┼──▶ status topic jake/status
                              (rules or llama.cpp + GBNF grammar)      ├──▶ STM32 over Bridge: LED matrix, RGB LEDs
                                                                       └──▶ HTTP ESP32-S3 body: speaker, IMU,
                                                                            squeeze bulb (polled 4x/s)
```

## What's in here

| Path | What |
|---|---|
| `uno_q_hat/` | The Arduino App Lab app (symlinked as `~/ArduinoApps/betty`) |
| `uno_q_hat/sketch/sketch.ino` | STM32: 5x7 font scroller, faces, status LEDs |
| `uno_q_hat/python/main.py` | MQTT client, state machine, command queue, heartbeat |
| `uno_q_hat/python/llm_engine.py` | llama.cpp planner, GBNF grammar, Betty's system prompt |
| `uno_q_hat/python/rule_parser.py` | Stage 1 deterministic planner (no LLM) |
| `uno_q_hat/python/skills.py` | The skills + plan validation |
| `uno_q_hat/python/messages.py` | The mailbox: contacts + voice messages on the Uno Q's disk (`.betty_data/`) |
| `uno_q_hat/python/web.py`, `uno_q_hat/web/index.html` | The phone web app (port 7000, HTTPS) |
| `uno_q_hat/python/persona.py` | Every canned line Betty says (refusals, squeeze lines, IMU quips) |
| `uno_q_hat/python/guard.py` | Refuses unsafe requests and tasks before the LLM; drops steps nobody asked for |
| `uno_q_hat/python/tts.py` | Piper (or espeak-ng) speech, 16 kHz mono WAV |
| `uno_q_hat/python/devices.py` | Bridge + ESP32 HTTP clients and their mocks |
| `uno_q_hat/benchmarks/` | Model benchmark + the 24 shared test prompts + results |
| `esp32_plushie/` | ESP32-S3 firmware: speaker, mic recording, jingles, IMU events (see `esp32_plushie/API.md`) |
| `listen.py` | Always-listening laptop mic for the demo (whisper.cpp), wake word "Betty" |
| `debug_dash/` | Live debug dashboard in the browser: mic, pipeline, LLM tokens, mouth, sound, IMU |
| `voice/voice_server.py` | Optional nicer voice: Kokoro TTS on the laptop (Piper on the board is the fallback) |
| `laptop_mqtt.py` | Broker connection for the laptop scripts (websockets, falls back to TCP, retries) |
| `chat.py` | Chat with Betty from the laptop terminal |
| `talk.py` | Talk to Betty out loud with the laptop mic (whisper.cpp speech-to-text) |
| `laptop_body/laptop_body.py` | Stand-in for the ESP32: plays Betty's voice on a Mac |
| `tests/` | Stage 1 and Stage 3 test suites |

## Skills

| Skill | Does |
|---|---|
| `display_matrix(text, mode, icon)` | Scrolls text (≤ 64 chars) or shows a mouth: happy, sad, neutral, thinking, confused (resting mouth is happy; it animates "talking" while she speaks) |
| `speak_audio(text)` | Piper TTS on the Uno Q → WAV → `POST /play_wav` on the body |
| `read_imu()` | `GET /imu` → yaw/pitch/roll/orientation, published to `jake` (with a quip) |
| `mqtt_reply(message)` | Publishes to `jake` |
| `chat(text)` | Betty answering someone who's talking to her: her own words, spoken *and* published to `jake` |
| `unsupported_request(reason)` | Confused face, the reason spoken and published on `jake` |
| `record_message(person)` | "Starting recording now!", start jingle, up to 30 s on her mic (stops after 3 s of quiet), done jingle, "Nice! If you want to record more, just say the command again!" |
| `play_new()` | Plays every message the kid hasn't heard yet, oldest first ("Here's a message from Mommy!") |
| `play_last(person)` | Plays that person's newest message |
| `play_tune()` | A short song from the body |

**Instant phrases (no LLM):** "send/record/tell \<name\> (a message)", "any new
messages?", "play my messages", "play the last message from \<name\>", "play a song",
"say hi"/"hello". Names tolerate speech-to-text spellings ("Jackie" → Jakey, "mom" →
Mommy). Anything else goes to the LLM, whose grammar only allows the current
contacts' names.

**On her own (no LLM):** a message from the phone → message chime + "You have a new
message from Jakey!" (not played until asked). Tipped over → "Weee!"/"Woohoo!".
Picked up → "Can I have a hug?". Reactions only fire while she's idle.

`chat` only survives when the message isn't a command (the guard drops it if any real
step was asked for), so "show a happy face" never grows a chatty extra step.

**Squeeze (currently unplugged):** the BMP280 squeeze bulb gave instant reactions; its
wires now carry the IMU. The code still handles it if it comes back.

## The phone web app

Betty serves it herself: open **https://\<uno-q-ip\>:7000** on a phone on the same
Wi-Fi (e.g. `https://192.168.0.84:7000` at home, `https://10.247.137.42:7000` on
Tufts_Robot). The certificate is self-signed, so the phone warns once: tap
"Show details → visit this website" (Safari) or "Advanced → Proceed" (Chrome). HTTPS is
what lets the phone use its microphone.

- One colorful folder per person. Tap it to hear what the kid sent (new ones are
  marked) and see whether Betty has played yours.
- The big pink button records a message (tap, talk, tap), then Listen / Redo / Send.
- ⚙️ adds or removes people; Betty can message them right away.

Make the certificate once on the laptop (it's gitignored; deploy copies it):

```bash
cd betty/uno_q_hat && mkdir -p certs && openssl req -x509 -newkey rsa:2048 -nodes -days 365 \
  -subj "/CN=betty" -keyout certs/key.pem -out certs/cert.pem
```

Messages live on the board in `~/ArduinoApps/betty/.betty_data/` (a dot-folder, so
deploys never overwrite them). This is a same-Wi-Fi demo: reaching Betty from anywhere
would need a relay server.

## Setup from scratch

### 1. Hat (Arduino Uno Q)

```bash
# on the laptop, with the ArduinoApps deploy tools set up
ln -s "$PWD/uno_q_hat" ~/ArduinoApps/betty
cd ~/ArduinoApps && python3 tools/deploy.py betty
# make Betty start on power-up (instead of whatever app was the default)
python3 tools/deploy.py --cmd "arduino-app-cli properties set default /home/arduino/ArduinoApps/betty"
```

The first start installs `requirements.txt` (paho-mqtt, piper-tts, and a **prebuilt**
aarch64 llama-cpp-python wheel, since the container has no compiler). Then download
the models and voice **on the board** (they're too big for Git):

```bash
python3 tools/deploy.py --shell
cd ~/ArduinoApps/betty && mkdir -p models voices
curl -L -o voices/en_US-amy-low.onnx      https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/low/en_US-amy-low.onnx
curl -L -o voices/en_US-amy-low.onnx.json https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/low/en_US-amy-low.onnx.json
curl -L -o models/qwen2.5-1.5b-instruct-q4_k_m.gguf https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf
curl -L -o models/Llama-3.2-1B-Instruct-Q4_K_M.gguf https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf
```

Settings live in `uno_q_hat/python/config.py`: `PLANNER` (`rules` or `llm`),
`MODEL_FILE`, `ESP32_HOST`, timeouts and limits.

### 2. Body (ESP32-S3 N16R8)

1. Copy `esp32_plushie/secrets.example.h` to `secrets.h` and put in a **2.4 GHz
   WPA2-Personal** network (a phone hotspot works; Tufts' enterprise Wi-Fi doesn't).
   The Uno Q must join the same network.
2. Flash `esp32_plushie.ino` (esp32 core 3.x or 4.x) with the Arduino IDE (board
   **ESP32S3 Dev Module**, PSRAM **OPI PSRAM**, Flash **16MB**, USB CDC On Boot
   **Enabled**) or arduino-cli:

   ```bash
   arduino-cli compile --upload -p /dev/cu.usbmodem* \
     -b "esp32:esp32:esp32s3:PSRAM=opi,FlashSize=16M,PartitionScheme=app3M_fat9M_16MB,CDCOnBoot=cdc,USBMode=hwcdc" \
     esp32_plushie
   ```

   A brand-new board may need download mode once: hold BOOT, tap RST, release BOOT.
3. Wiring (the board's printed numbers are GPIO numbers; full list at the top of the
   sketch):

   | Part | Pins |
   |---|---|
   | MAX98357A amp | BCLK 5, LRC 6, DIN 7, VIN 5V (or 3V3, quieter), GND; GAIN and SD unconnected |
   | MPU6050 IMU | SDA 42, SCL 39, VCC 3V3, GND (took over the BMP280's wires). Keep Betty still for 1 s after power-up; calibrate upright with `POST /imu/calibrate` |
   | INMP441 mic | SCK 15, WS 16, SD 17, L/R GND, VDD 3V3 |
   | BMP280 squeeze sensor | unplugged (was SDA 42 / SCL 39) |

   Many N16R8 clone boards leave the **5V pin dead on USB power** until the **IN-OUT**
   solder pad is bridged; until then run the amp from 3V3. Every header pin must be
   soldered: a cold BCLK joint gives crackle or silence.
4. Put the IP it prints into `ESP32_HOSTS` in `config.py` and redeploy (one address per
   network; Betty uses whichever answers).

**No ESP32 handy?** Run `python3 laptop_body/laptop_body.py` on the laptop and set
`ESP32_HOST = "<laptop-ip>:8032"`. Betty's voice comes out of the laptop speakers and
you fake the IMU by typing `u`/`d`/`l`/`s` + Enter.

## Using her

**Demo: just talk.** The laptop listens all the time and sends what it hears; it goes
deaf while Betty is busy, so she never hears herself:

```bash
cd betty && .venv/bin/python listen.py              # --wake betty for a noisy room
```

**Live debug dashboard** (great for showing how she works):

```bash
cd betty && .venv/bin/python debug_dash/dash.py      # opens http://localhost:7077
```

Run it next to `listen.py`. It shows, live:
- **Laptop mic:** waveform, loudness against the talk threshold, what whisper heard
  and whether it was sent (`listen.py` streams this over local UDP 7078).
- **Pipeline** for each command: instant rule → guard → LLM → grounding → plan →
  skills, with timings.
- **The LLM, token by token:** the command's tokens, how full the 1024-token context
  is, and each generated token colored by the model's confidence. Click a token to
  see the model's top-5 candidates *before* the grammar filtered them, its entropy,
  and whether the grammar overruled its favourite. Also per-token time, entropy and
  speed charts.
- **Her LED-matrix mouth** (drawn from the real bitmaps in `sketch.ino`), what she
  said, TTS timing, jingles, and messages she recorded (waveform + play button).
- **IMU:** a 3D box that follows yaw/pitch/roll, the upright gauge, tip and pickup
  counts.
- Uno Q state, RAM and CPU temperature, plus the raw event stream, and a box to type
  commands.

Betty publishes these events on `jake/debug` (`python/debug.py`). The token tracer
is a llama.cpp logits processor: it reads the raw scores for each token (a few ms per
token, ~0.75 s per token overall). The dashboard polls the ESP32 for IMU data.

**Nicer voice (optional), Kokoro on the laptop.** Betty's words still come from her
LLM on the Uno Q. Each sentence goes to the laptop, which sends back a much more
natural voice clip. If the laptop isn't running it (or takes over 5 s) she uses her
own Piper voice:

```bash
# one-time setup (~350 MB)
/usr/local/bin/python3.11 -m venv .venv-voice && .venv-voice/bin/pip install kokoro-onnx soundfile
mkdir -p ~/.cache/betty/kokoro && cd ~/.cache/betty/kokoro && \
  curl -LO https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx && \
  curl -LO https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
# each time
cd betty && .venv-voice/bin/python voice/voice_server.py      # Emma, pitched up 1.5x (--voice, --pitch, --list)
```

The server tells Betty its address every 30 s (`POST /api/voice`; she only accepts a
server on the machine that sends that request), so there's no IP to set. About 1–1.5 s
per sentence on an M2 Pro. The dashboard marks each line "Kokoro (laptop)" or "piper
(Uno Q)". If macOS asks whether Python may accept incoming connections, allow it.

Or the chat script (type commands, see her replies and state changes):

```bash
cd betty && .venv/bin/python chat.py
```

Out loud, with the laptop's microphone (push-to-talk: Enter, talk, Enter). Speech-to-text
runs offline on the Mac (whisper.cpp); Betty's answer comes from her LLM on the Uno Q and
plays through the ESP32 body:

```bash
brew install whisper-cpp                         # one-time
mkdir -p ~/.cache/betty && curl -L -o ~/.cache/betty/ggml-base.en.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin   # 148 MB
cd betty && .venv/bin/python talk.py             # macOS asks for mic permission once
```

Chat answers get a 40 s LLM budget (commands keep 15 s): a plan that starts with a
`chat` step extends its own deadline while it streams.

Or with the mosquitto clients:

```bash
mosquitto_pub -h test.mosquitto.org -t ME193/q/jake/cmd \
  -m 'Type "Hi" on the LED matrix and then send back on MQTT on topic jake message "I am done"'
mosquitto_sub -h test.mosquitto.org -t jake -t jake/status -v
```

Status LEDs: white booting, blue idle, yellow thinking, green executing, red error.
`jake/status` (retained) has `state`, `free_ram_mb`, `cpu_temp_c`, `esp32_online`,
every 10 s and on every state change.

## Testing

```bash
python3 -m venv .venv && .venv/bin/pip install paho-mqtt pytest
.venv/bin/python -m pytest tests -q                 # offline, fake hardware
.venv/bin/python -m pytest tests/test_mqtt_stage1.py -q --live    # + public broker
.venv/bin/python -m pytest tests/test_grammar_stage3.py -q --live # 15 prompts vs. the real Betty
.venv/bin/python uno_q_hat/python/main.py --mock-mcu --mock-esp32 --mock-tts --offline
```

Benchmark (on the board). Set `PLANNER = "rules"` and redeploy first, so Betty's own
model isn't competing for the CPU and RAM; set it back to `"llm"` afterwards:

```bash
cd ~/ArduinoApps
python3 tools/deploy.py --cmd "docker exec betty-main-1 /app/.cache/.venv/bin/python /app/benchmarks/benchmark_models.py"
```

## Model choice

Full table: [`uno_q_hat/benchmarks/results.md`](uno_q_hat/benchmarks/results.md)
(15 prompts, measured on the Uno Q).

| Model (GGUF) | Peak RAM | Gen tok/s | Median s | Raw | With guard |
|---|---|---|---|---|---|
| **Qwen2.5-1.5B-Instruct Q4_K_M** (used) | 1291 MB | 1.49 | 14.6 | 9/15 | **15/15** |
| Qwen2.5-1.5B-Instruct Q4_0 | 1241 MB | 1.59 | 15.6 | 6/15 | 14/15 |
| Llama-3.2-1B-Instruct Q4_K_M | 1003 MB | 1.84 | 8.6 | 6/15 | 13/15 |
| Qwen2.5-0.5B-Instruct Q4_K_M | 662 MB | 2.48 | 7.2 | 6/15 | 9/15 |

- Every model produced valid JSON 15/15: the grammar does the formatting.
- None of them reliably *refuse* out-of-domain requests on their own, so
  `guard.py` refuses unsafe commands before the LLM runs and drops any step the
  command never asked for.
- Q4_0 (to try llama.cpp's ARM repacked kernels) was barely faster and less accurate,
  and the spec asks for Q4_K_M, so Betty uses Qwen2.5-1.5B Q4_K_M.
- Generation is memory-bandwidth bound at ~1.5 tok/s, so two- and three-step commands
  land right around the 15 s budget. When the LLM times out (or its output is cut off)
  the plan comes from the Stage 1 rule parser instead, still checked by the guard:
  Betty does the right thing with plainer wording instead of erroring.

## Safety and reliability

- Subscribes **only** to `ME193/q/jake/cmd`; never `#`, never her own reply topic.
  Retained (stale) commands are ignored.
- Every incoming string: ASCII only, ≤ 300 chars; matrix text ≤ 64.
- The GBNF grammar allows only the five skills; text fields can't contain quotes or
  backslashes; a refusal is always the whole plan. Plans are validated again in Python.
- Timeouts: 15 s LLM, 3 s per ESP32 call, 2 s per Bridge call; LED display time bounded.
- One failing step (e.g. ESP32 offline) is reported on `jake/status` as `ERROR:...`
  and the rest of the plan still runs. A bounded queue (5) absorbs command floods.
- Model: Q4_K_M, n_ctx 1024, loaded once and warmed up at boot.

## Known limitations

- **Yaw drifts**: the MPU6050 has no magnetometer, so yaw is integrated gyro with a
  deadband. Pitch/roll are corrected by gravity and stay accurate.
- **Latency**: 5-7 s for one step and 14-16 s for two or three on the Uno Q's
  Cortex-A53 cores. Slow plans fall back to the rule parser at 15 s (see
  [Model choice](#model-choice)). Boot takes about a minute while the model warms up.
- **Chat answers are short** (~12 words): at ~1.5 tokens/s a longer answer won't fit
  the 15 s budget, and if one doesn't, the rule parser answers with a stand-in line.
- **Public broker**: anyone can send Betty commands. That's why everything is sanitized
  and why the plan is limited to harmless skills.
