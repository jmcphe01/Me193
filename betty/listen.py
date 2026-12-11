#!/usr/bin/env python3
"""Always-listening Betty (demo): the laptop's mic hears the kid, no button needed.

    cd betty && .venv/bin/python listen.py

The mic runs the whole time. When someone starts talking (the sound gets louder
than the room) it records until they pause, turns it into text on the laptop
(whisper.cpp, offline) and sends it to Betty on ME193/q/jake/cmd. Her Uno Q plans
it (instant rules for "send Jakey a message", "any new messages?", "say hi"; the
LLM for anything else) and she answers through her speaker.

While Betty is busy (thinking, talking, recording a message on her own mic) the
laptop stops listening, so it never hears her own voice as a command.

Wake word: start with "Betty" ("Betty, play my messages"), so ordinary talk in the
room is ignored. You can also say "Betty", hear a ding, then say the command within a
few seconds. The name is cut off before the command is sent. --wake "" turns it off.
Ctrl-C to quit. Setup is the same as talk.py (whisper-cpp + base.en model).
"""
import argparse
import array
import difflib
import json
import math
import re
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import wave
from collections import deque
from pathlib import Path

import paho.mqtt.client as mqtt

sys.path.insert(0, str(Path(__file__).resolve().parent / "uno_q_hat" / "python"))
import config  # noqa: E402
import laptop_mqtt  # noqa: E402
from sanitize import ascii_text  # noqa: E402
from talk import MODEL, find_mic, transcribe  # noqa: E402

RATE = 16000
FRAME = 480                     # 30 ms of audio per loudness check
START_FRAMES = 4                # ~120 ms louder than the room = someone is talking
END_SILENCE_S = 0.9             # this much quiet = they're done
MAX_UTTERANCE_S = 12
PRE_ROLL_FRAMES = 10            # keep ~300 ms before the trigger (first syllable)
QUIET_AFTER_BETTY_S = 1.2       # her speaker can still be ringing in the room
FOLLOW_UP_S = 6.0               # after a bare "Betty", the next phrase is the command
DING = "/System/Library/Sounds/Tink.aiff"
BOARD_HOSTS = ["192.168.0.84", "10.247.137.42"]     # Uno Q at home, at school
UNSSL = ssl.create_default_context()
UNSSL.check_hostname = False
UNSSL.verify_mode = ssl.CERT_NONE                  # Betty's self-signed certificate
DASH = ("127.0.0.1", 7078)      # debug_dash/dash.py listens here (if it's running)
WAVE_POINTS = 24                # min/max pairs per frame sent to the dashboard

_udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


def tele(kind, **fields):
    """Fire-and-forget telemetry for the dashboard; costs nothing if it isn't open."""
    try:
        fields["k"], fields["t"] = kind, round(time.time(), 3)
        _udp.sendto(json.dumps(fields).encode(), DASH)
    except OSError:
        pass


def wave_points(frame_bytes):
    a = array.array("h", frame_bytes)
    step = max(1, len(a) // WAVE_POINTS)
    return [[min(a[i:i + step]), max(a[i:i + step])] for i in range(0, len(a) - step + 1, step)]

# how whisper tends to spell "Betty" in a short clip
WAKE_SPELLINGS = {"betty", "bettie", "betti", "beti", "bety", "betty's", "bedi", "beddy",
                  "bedy", "bette", "betsy", "beatty", "petty", "patty"}


# whisper's sound tags: (laughing), [music], *coughing*, and leading dashes
_TAGS = re.compile(r"\([^)]*\)|\[[^\]]*\]|\*[^*]*\*|^\s*-+\s*")
_STRICT = {"betty", "bettie", "betti", "betty's"}      # safe to trust mid-sentence


def _norm(w):
    return re.sub(r"[^a-z']", "", w.lower())


def split_wake(text, wake):
    """("betty, play my messages", "betty") -> (True, "play my messages").

    The name can come anywhere, so it still works when you were already talking
    ("okay so um Betty, play my messages") or whisper adds a tag ("(laughing) Betty,
    you're funny"). Near the start, loose spellings count (Bettie, Patty, ...); later in
    the sentence only clear ones do, so "itty bitty" never wakes her. A repeated
    "Betty, thank you. Betty, thank you." sends the first one."""
    clean = " ".join(_TAGS.sub(" ", text).split())
    words = clean.split()
    loose = {wake.lower()} | (WAKE_SPELLINGS if wake.lower() == "betty" else set())
    strict = {wake.lower()} | (_STRICT if wake.lower() == "betty" else set())
    if len(words) == 1:            # a bare name in a short clip gets misheard most
        w = re.sub(r"[^a-z]", "", words[0].lower())
        if w in loose or w in {"ready", "eddie", "bed", "beddie"} or \
                difflib.SequenceMatcher(None, w, wake.lower()).ratio() >= 0.6:
            return True, ""
    for i, w in enumerate(words):
        if _norm(w) in (loose if i < 2 else strict):
            rest = words[i + 1:]
            for k, r in enumerate(rest):              # stop at a repeated wake word
                if _norm(r) in strict:
                    rest = rest[:k]
                    break
            return True, " ".join(rest).strip(" ,.!?-")
    return False, text


def rms(frame_bytes):
    a = array.array("h", frame_bytes)
    return math.sqrt(sum(x * x for x in a) / len(a)) if a else 0.0


def save_wav(path, pcm):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mic", default="MacBook", help="part of the microphone's name")
    ap.add_argument("--name", default=config.NAME)
    ap.add_argument("--board", default="", help="Uno Q address (default: try home, then school)")
    ap.add_argument("--wake", default="betty",
                    help='wake word that must start a command ("" = send everything)')
    ap.add_argument("--sensitivity", type=float, default=3.0,
                    help="how much louder than the room counts as talking (lower = more sensitive)")
    args = ap.parse_args()

    # one listener only: two copies would each hear you and send every command twice
    global _lock
    _lock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        _lock.bind(("127.0.0.1", 7076))
    except OSError:
        sys.exit("listen.py is already running in another terminal (stop that one first).")

    whisper = shutil.which("whisper-cli")
    if not whisper or not MODEL.exists():
        sys.exit("Speech-to-text isn't set up: brew install whisper-cpp, and put "
                 f"ggml-base.en.bin in {MODEL.parent} (see README).")
    mic, mic_name = find_mic(args.mic)
    t = config.topics(args.name)

    busy_until = [0.0]          # don't listen before this time
    state = ["IDLE"]
    ready = threading.Event()

    direct = {"host": None}      # Betty's board, when we can reach it over Wi-Fi
    mq = [None]

    def on_state(st):
        if st != state[0]:
            if st == "IDLE":
                busy_until[0] = time.time() + QUIET_AFTER_BETTY_S
                print("  [listening]")
            elif st.startswith("RECORDING"):
                print("  [Betty is recording your message on her own mic]")
        state[0] = st

    def on_connect(c, *a):
        c.subscribe([(t["reply"], 0), (t["status"], 0)])
        ready.set()

    def on_message(c, u, m):
        if direct["host"]:           # the direct link already tells us everything
            return
        text = m.payload.decode(errors="replace")
        if m.topic == t["reply"]:
            print(f"  Betty: {text}")
            return
        try:
            on_state(json.loads(text).get("state", ""))
        except ValueError:
            return

    def mqtt_thread():               # backup path; the broker comes and goes
        while mq[0] is None:
            try:
                mq[0] = laptop_mqtt.connect(on_connect, on_message)
            except SystemExit:
                time.sleep(10)

    def board_thread():
        """Betty's state and words straight from her web app (no broker)."""
        while True:
            for host in ([args.board] if args.board else BOARD_HOSTS):
                try:
                    r = urllib.request.urlopen(f"https://{host}:{config.WEB_PORT}/api/debug/stream",
                                               timeout=30, context=UNSSL)
                    direct["host"] = host
                    print(f"  [direct link to Betty at {host}]")
                    for line in r:
                        if not line.startswith(b"data: "):
                            continue
                        e = json.loads(line[6:])
                        if e.get("ev") == "state":
                            on_state(e.get("state", ""))
                        elif e.get("ev") == "tts":
                            print(f"  Betty: {e.get('text')}")
                except Exception:
                    pass
                if direct["host"]:
                    print("  [direct link lost; using the MQTT broker]")
                direct["host"] = None
            time.sleep(3)

    def send(text):
        if direct["host"]:
            try:
                req = urllib.request.Request(f"https://{direct['host']}:{config.WEB_PORT}/api/command",
                                             data=json.dumps({"text": text}).encode(), method="POST",
                                             headers={"Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=4, context=UNSSL).read()
                return "direct"
            except Exception:
                pass
        if mq[0]:
            mq[0].publish(t["cmd"], text)
            return "mqtt"
        return None

    threading.Thread(target=board_thread, daemon=True).start()
    threading.Thread(target=mqtt_thread, daemon=True).start()

    def deaf():
        return state[0] not in ("IDLE", "OFFLINE", "") or time.time() < busy_until[0]

    ff = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "avfoundation", "-i", f":{mic}",
         "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"],
        stdout=subprocess.PIPE)
    print(f"Mic: {mic_name}. Measuring the room for 1 second, stay quiet...")
    floor = [rms(ff.stdout.read(FRAME * 2)) for _ in range(33)]
    noise = max(sorted(floor)[len(floor) // 2], 60.0)
    print(f"Room noise {noise:.0f}. Talk to Betty any time. Ctrl-C quits."
          + (f' Start with "{args.wake.title()}", e.g. "{args.wake.title()}, play my messages".'
             if args.wake else ""))

    wav = Path(tempfile.gettempdir()) / "betty_listen.wav"
    pre = deque(maxlen=PRE_ROLL_FRAMES)
    loud, talking, quiet_s, pcm = 0, False, 0.0, bytearray()
    awake_until = 0.0               # a bare "Betty" was heard: the next phrase is the command
    tele("mic", name=mic_name, noise=round(noise), wake=args.wake, sensitivity=args.sensitivity)
    mode = None

    def set_mode(m):
        nonlocal mode
        if m != mode:
            mode = m
            tele("mode", mode=m)
    try:
        while True:
            f = ff.stdout.read(FRAME * 2)
            if len(f) < FRAME * 2:
                break
            level = rms(f)
            now_mode = ("deaf" if deaf() else "hearing" if talking
                        else "awake" if time.time() < awake_until else "listening")
            set_mode(now_mode)
            tele("lvl", rms=round(level), noise=round(noise),
                 start=round(noise * args.sensitivity), wave=wave_points(f))
            if deaf():                       # Betty is talking/recording: ignore the room
                loud, talking, pcm = 0, False, bytearray()
                pre.clear()
                continue
            if not talking:
                pre.append(f)
                if not loud and level < noise * 1.5:     # slowly follow the room's hum
                    noise = 0.98 * noise + 0.02 * max(level, 30.0)
                loud = loud + 1 if level > noise * args.sensitivity else 0
                if loud >= START_FRAMES:
                    talking, quiet_s, pcm = True, 0.0, bytearray(b"".join(pre))
                continue
            pcm += f
            quiet_s = quiet_s + FRAME / RATE if level < noise * args.sensitivity * 0.7 else 0.0
            if quiet_s >= END_SILENCE_S or len(pcm) >= MAX_UTTERANCE_S * RATE * 2:
                talking, loud = False, 0
                pre.clear()
                if len(pcm) < RATE * 2 * 0.3:          # under 0.3 s: a bump
                    continue
                save_wav(wav, bytes(pcm))
                t0 = time.time()
                set_mode("transcribing")
                tele("utterance", secs=round(len(pcm) / (RATE * 2), 2))
                heard = ascii_text(transcribe(whisper, wav), config.MAX_COMMAND_CHARS)
                tele("stt", text=heard, secs=round(time.time() - t0, 2), model=MODEL.name)
                if not heard or len(re.findall(r"[a-z]", heard.lower())) < 2:
                    tele("decision", what="noise", text=heard)
                    continue
                if args.wake:
                    woke, rest = split_wake(heard, args.wake)
                    if woke and not re.search(r"[a-z]{2}", rest.lower()):
                        print(f"  {args.wake.title()}? I'm listening...")
                        tele("decision", what="wake_only", text=heard)
                        subprocess.Popen(["afplay", DING])
                        busy_until[0] = time.time() + 0.4          # don't hear the ding
                        awake_until = time.time() + FOLLOW_UP_S
                        continue
                    if not woke and time.time() > awake_until:
                        print(f"  (ignored, no \"{args.wake.title()}\": {heard})")
                        tele("decision", what="ignored", text=heard)
                        continue
                    heard, awake_until = rest, 0.0
                print(f"  You: {heard}   [{time.time() - t0:.1f}s]")
                busy_until[0] = time.time() + 2.0      # until her status says THINKING
                via = send(heard)
                if not via:
                    print("  (Betty unreachable: no board on this Wi-Fi and no broker)")
                    tele("decision", what="ignored", text=heard)
                    continue
                tele("decision", what="sent", text=heard, topic=t["cmd"], via=via)
    except KeyboardInterrupt:
        pass
    ff.terminate()
    if mq[0]:
        mq[0].loop_stop()


if __name__ == "__main__":
    main()
