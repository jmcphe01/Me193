"""Betty's settings. Every value can be overridden with an environment variable
(handy on the board) or, for some, a command-line flag in main.py."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _env(name, default):
    return os.environ.get(name, default)


# ---- MQTT ----
NAME = _env("BETTY_NAME", "jake")
BROKER_HOST = _env("BETTY_BROKER", "test.mosquitto.org")
BROKER_PORT = int(_env("BETTY_BROKER_PORT", "8080"))      # plain WebSockets
BROKER_WS_PATH = "/mqtt"
KEEPALIVE_S = 30


def topics(name):
    """cmd is the ONLY topic Betty subscribes to. Never subscribe to `#` or to reply."""
    return {
        "cmd": f"ME193/q/{name}/cmd",
        "reply": name,
        "status": f"{name}/status",
    }


# ---- Body node (ESP32-S3) ----
# Put the IP the ESP32 prints on its serial monitor here (mDNS names often don't
# resolve inside the App Lab container). Until the ESP32 is back, this points at
# laptop_body/laptop_body.py running on the laptop (plays audio on its speakers).
# The body joins whichever known Wi-Fi is in range, so its address depends on where she is.
# The hat tries these in order and sticks with the first that answers.
ESP32_HOSTS = [h.strip() for h in _env("BETTY_ESP32", "10.247.137.118,192.168.0.176").split(",")
               if h.strip()]   # Tufts_Robot, PowderPuffGirls
ESP32_HOST = ESP32_HOSTS[0]
ESP32_TIMEOUT_S = 3.0
SQUEEZE_POLL_S = 0.25          # how often the hat asks the body "squeezed yet?"
SQUEEZE_ABSENT_POLL_S = 30.0   # sensor unplugged (HTTP 503): poll rarely
SQUEEZE_TIMEOUT_S = 1.0

# ---- LLM (Stage 3) ----
PLANNER = _env("BETTY_PLANNER", "llm")          # "rules" (Stage 1) or "llm" (Stage 3)
MODEL_DIR = Path(_env("BETTY_MODEL_DIR", str(HERE.parent / "models")))
MODEL_FILE = _env("BETTY_MODEL", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
N_CTX = 1024
N_THREADS = 4
LLM_TIMEOUT_S = 15.0           # commands (spec)
LLM_CHAT_TIMEOUT_S = 40.0      # chat answers: OK'd by the user, a sentence takes ~15-25 s
LLM_MAX_TOKENS = 200

# ---- TTS ----
TTS_SAMPLE_RATE = 16000
PIPER_VOICE = _env("BETTY_PIPER_VOICE", str(HERE.parent / "voices" / "en_US-amy-low.onnx"))
ESPEAK_VOICE = "en-us+f3"        # female-ish espeak voice, sassier than the default
ESPEAK_SPEED_WPM = 165

# ---- Safety limits ----
MAX_COMMAND_CHARS = 300          # longer MQTT payloads are cut
MAX_MATRIX_CHARS = 64
MAX_SPEECH_CHARS = 160
MAX_CHAT_CHARS = 80             # her own chat lines: short = fast (~1 s per word)
MAX_REPLY_CHARS = 200
MAX_ACTIONS = 6
MATRIX_SCROLL_LOOPS = 1          # bounded display time
ICON_SECONDS = 4
CMD_QUEUE_MAX = 5
BRIDGE_TIMEOUT_S = 2.0

# ---- Walkie-talkie: messages and the phone web app ----
# Hidden folder in the app dir: deploy.py skips dot-folders, so a deploy never
# overwrites the kid's messages. (/app/.betty_data inside the App Lab container.)
DATA_DIR = Path(_env("BETTY_DATA", str(HERE.parent / ".betty_data")))
WEB_PORT = int(_env("BETTY_WEB_PORT", "7000"))      # must match `ports:` in app.yaml
CERT_DIR = HERE.parent / "certs"                     # cert.pem + key.pem -> HTTPS (phone mic)
RECORD_MS = 30000                # longest message the kid can record
RECORD_SILENCE_MS = 3000         # stop early after this much quiet
# Betty's mic, per 20 ms window (raw RMS, measured 2026-12-09: room ~400-1600 with
# spikes, a voice near her 3000-9800). Above SPEECH = talking, below QUIET = silence.
RECORD_SPEECH_RMS = 2500
RECORD_QUIET_RMS = 1500
RECORD_TIMEOUT_S = 40.0          # the ESP32 /record call blocks while it records
MIN_MESSAGE_PEAK = 1500          # quieter than this = nobody spoke; don't save it
MAX_UPLOAD_BYTES = 2 * 1024 * 1024   # ~60 s of 16 kHz WAV from the phone
IMU_EVENT_POLL_S = 0.25

# ---- Telemetry ----
HEARTBEAT_S = 10

# Kokoro voice on the laptop (voice/voice_server.py); Piper on the board if slower than this
LAPTOP_VOICE_TIMEOUT_S = 5.0
