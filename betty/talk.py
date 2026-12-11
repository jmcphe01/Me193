#!/usr/bin/env python3
"""Talk to Betty out loud, using the laptop's microphone (push-to-talk).

    cd betty && .venv/bin/python talk.py

Press Enter to start talking, Enter again when you're done. Your words are turned
into text on the laptop (whisper.cpp, offline) and sent to Betty on
ME193/q/jake/cmd exactly like a typed command. Her LLM on the Uno Q writes the
answer, and she speaks it through the ESP32 body. Her text replies print here too.

This is the stand-in for the real thing: later the ESP32's own mic records you and
a squeeze replaces the Enter key. Ctrl-C to quit.

Needs (one-time): `brew install whisper-cpp` and the base.en model in
~/.cache/betty/ggml-base.en.bin (see README). ffmpeg records the mic; macOS will ask
your terminal app for microphone permission the first time.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import paho.mqtt.client as mqtt

sys.path.insert(0, str(Path(__file__).resolve().parent / "uno_q_hat" / "python"))
import config  # noqa: E402
import laptop_mqtt  # noqa: E402
from sanitize import ascii_text  # noqa: E402

MODEL = Path.home() / ".cache" / "betty" / "ggml-base.en.bin"
MAX_SECONDS = 15
# whisper prints these for silence or noise; never send them to Betty
NOISE = re.compile(r"^\W*(\[.*?\]|\(.*?\)|blank_audio|you|thank you\.?)\W*$", re.IGNORECASE)


def find_mic(preferred="MacBook"):
    """Index of the avfoundation audio input whose name contains `preferred`."""
    out = subprocess.run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices",
                          "true", "-i", ""], capture_output=True, text=True).stderr
    audio = out.split("audio devices:", 1)[-1]
    devices = re.findall(r"\[(\d+)\] (.+)", audio)
    for idx, name in devices:
        if preferred.lower() in name.lower():
            return idx, name.strip()
    if devices:
        return devices[0][0], devices[0][1].strip()
    sys.exit("No microphone found (ffmpeg -f avfoundation -list_devices true -i '')")


def record(mic, path):
    """Record until Enter (or MAX_SECONDS). 16 kHz mono 16-bit WAV, what whisper wants."""
    p = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "avfoundation",
         "-i", f":{mic}", "-t", str(MAX_SECONDS), "-ac", "1", "-ar", "16000",
         "-sample_fmt", "s16", str(path)],
        stdin=subprocess.PIPE)
    t0 = time.time()
    input()                                   # Enter = stop
    try:
        p.communicate(b"q", timeout=3)         # ffmpeg stops cleanly on "q"
    except subprocess.TimeoutExpired:
        p.kill()
    return time.time() - t0


def transcribe(whisper, path):
    r = subprocess.run([whisper, "-m", str(MODEL), "-f", str(path), "-l", "en", "-nt", "-np"],
                       capture_output=True, text=True, timeout=60)
    text = " ".join(r.stdout.split())
    return "" if NOISE.match(text or "") else text


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mic", default="MacBook", help="part of the microphone's name")
    ap.add_argument("--name", default=config.NAME)
    args = ap.parse_args()

    whisper = shutil.which("whisper-cli")
    if not whisper or not MODEL.exists():
        sys.exit("Speech-to-text isn't set up: brew install whisper-cpp, and put "
                 f"ggml-base.en.bin in {MODEL.parent} (see README).")
    mic, mic_name = find_mic(args.mic)
    t = config.topics(args.name)

    ready, last_state = threading.Event(), [None]

    def on_connect(c, *a):
        c.subscribe([(t["reply"], 0), (t["status"], 0)])
        ready.set()

    def on_message(c, u, m):
        text = m.payload.decode(errors="replace")
        if m.topic == t["reply"]:
            print(f"\r  Betty: {text}")
            return
        try:
            st = json.loads(text)
        except ValueError:
            return
        if m.retain:
            print(f"  [Betty is {st.get('state')}, body online: {st.get('esp32_online')}]")
        elif st.get("state") != last_state[0] and st.get("state") in ("THINKING", "IDLE"):
            print(f"  [{st.get('state').lower()}]")
        last_state[0] = st.get("state")

    c = laptop_mqtt.connect(on_connect, on_message)
    print(f"Mic: {mic_name}. Press Enter, talk, press Enter again. Ctrl-C quits.")

    wav = Path(tempfile.gettempdir()) / "betty_talk.wav"
    try:
        while True:
            input()
            print("  listening... (Enter to send)")
            secs = record(mic, wav)
            if secs < 0.4 or not wav.exists():
                print("  (too short)")
                continue
            t0 = time.time()
            heard = ascii_text(transcribe(whisper, wav), config.MAX_COMMAND_CHARS)
            if not heard:
                print("  (didn't catch that)")
                continue
            print(f"  You: {heard}   [{time.time() - t0:.1f}s to transcribe]")
            c.publish(t["cmd"], heard)
    except (KeyboardInterrupt, EOFError):
        pass
    c.loop_stop()
    c.disconnect()


if __name__ == "__main__":
    main()
