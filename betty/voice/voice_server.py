#!/usr/bin/env python3
"""Betty's fancy voice, made on the laptop (Kokoro TTS, offline).

    cd betty && .venv-voice/bin/python voice/voice_server.py          # Emma (British), pitched up 1.5x

Betty's words still come from her LLM on the Uno Q. She sends each sentence here,
gets back a WAV (16 kHz mono, what her ESP32 speaker plays) and plays it exactly like
her own Piper voice. If this server isn't running or is slow, she falls back to Piper
on the board by herself, so she never goes silent.

This server tells Betty its address every 30 s (POST /api/voice on her web app), so
there's no IP to type. Same Wi-Fi as Betty, like the phone app.

Options: --voice af_bella | af_heart | af_sky | bf_emma | ...  (see --list)
         --speed 1.0       --pitch 1.5  (2.0 = an octave up; 1.0 = her natural voice)

One-time setup (see README):
    /usr/local/bin/python3.11 -m venv .venv-voice
    .venv-voice/bin/pip install kokoro-onnx soundfile
    model files in ~/.cache/betty/kokoro/ (kokoro-v1.0.onnx, voices-v1.0.bin)
"""
import argparse
import io
import json
import socket
import ssl
import sys
import threading
import time
import urllib.request
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

MODEL_DIR = Path.home() / ".cache" / "betty" / "kokoro"
PORT = 7090
OUT_RATE = 16000
BOARD_HOSTS = ["192.168.0.84", "10.247.137.42"]       # Uno Q at home, at school
BOARD_PORT = 7000
MAX_CHARS = 400
UNSSL = ssl.create_default_context()
UNSSL.check_hostname = False
UNSSL.verify_mode = ssl.CERT_NONE                       # Betty's self-signed cert


def resample(x, src, dst):
    """Windowed-sinc low-pass, then linear interpolation. Plenty for a 2" speaker."""
    if src == dst:
        return x
    if dst < src:                                       # anti-alias before going down
        cutoff = 0.45 * dst / src
        n = np.arange(-32, 33)
        h = np.sinc(2 * cutoff * n) * np.hamming(len(n))
        x = np.convolve(x, h / h.sum(), mode="same")
    t = np.arange(0, len(x) * dst / src) * src / dst
    return np.interp(t, np.arange(len(x)), x)


def to_wav(x, rate):
    peak = float(np.max(np.abs(x))) or 1.0
    pcm = (x / peak * 0.95 * 32767).astype("<i2")         # the ESP32 auto-gains anyway
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


class Voice:
    def __init__(self, voice, speed, pitch):
        from kokoro_onnx import Kokoro
        t0 = time.time()
        self.k = Kokoro(str(MODEL_DIR / "kokoro-v1.0.onnx"), str(MODEL_DIR / "voices-v1.0.bin"))
        self.voice, self.speed, self.pitch = voice, speed, pitch
        self.lock = threading.Lock()                    # one sentence at a time
        if voice not in self.k.get_voices():
            sys.exit(f"Unknown voice {voice!r}. Try --list.")
        self.synth("Hi!")                               # warm up
        print(f"Kokoro ready in {time.time() - t0:.1f}s, voice {voice}, "
              f"speed {speed}, pitch {pitch}")

    def synth(self, text):
        # pitch: make it slower by `pitch`, then play it back `pitch` times faster;
        # same length, higher voice.
        with self.lock:
            audio, sr = self.k.create(text, voice=self.voice, speed=self.speed / self.pitch,
                                      lang="en-us")
        return to_wav(resample(np.asarray(audio, dtype=np.float64), sr * self.pitch, OUT_RATE), OUT_RATE)


def my_ip_towards(host):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((host, BOARD_PORT))
        return s.getsockname()[0]
    finally:
        s.close()


def announce(port, voice_name, board_arg):
    """Tell Betty where this server is (and keep telling her, every 30 s)."""
    told = None
    while True:
        for host in ([board_arg] if board_arg else BOARD_HOSTS):
            try:
                url = f"http://{my_ip_towards(host)}:{port}"
                req = urllib.request.Request(
                    f"https://{host}:{BOARD_PORT}/api/voice",
                    data=json.dumps({"url": url, "voice": voice_name}).encode(), method="POST",
                    headers={"Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=4, context=UNSSL).read()
                if told != host:
                    print(f"Betty at {host} will use this voice ({url})")
                    told = host
                break
            except Exception:
                continue
        else:
            if told is not None:
                print("Lost Betty; she's using her own voice until she's back.")
            told = None
        time.sleep(30)


def make_handler(voice):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                return self.send(200, json.dumps({"ok": True, "voice": voice.voice}).encode(),
                                 "application/json")
            self.send(404, b"{}", "application/json")

        def do_POST(self):
            if self.path != "/tts":
                return self.send(404, b"{}", "application/json")
            try:
                n = min(int(self.headers.get("Content-Length", 0)), 4000)
                text = str(json.loads(self.rfile.read(n)).get("text", ""))[:MAX_CHARS].strip()
                if not text:
                    return self.send(400, b'{"error": "no text"}', "application/json")
                t0 = time.time()
                wav = voice.synth(text)
                print(f"  {time.time() - t0:4.2f}s  {text}")
                self.send(200, wav, "audio/wav")
            except Exception as e:
                self.send(500, json.dumps({"error": str(e)}).encode(), "application/json")
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--voice", default="bf_emma")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--pitch", type=float, default=1.5)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--board", default="", help="Uno Q address (default: try home, then school)")
    ap.add_argument("--list", action="store_true", help="list the voices and quit")
    ap.add_argument("--say", help="just make one WAV (to voice_test.wav) and quit")
    args = ap.parse_args()
    if not (MODEL_DIR / "kokoro-v1.0.onnx").exists():
        sys.exit(f"Kokoro model missing: put kokoro-v1.0.onnx and voices-v1.0.bin in {MODEL_DIR}")
    if args.list:
        from kokoro_onnx import Kokoro
        k = Kokoro(str(MODEL_DIR / "kokoro-v1.0.onnx"), str(MODEL_DIR / "voices-v1.0.bin"))
        print(" ".join(sorted(v for v in k.get_voices() if v[:2] in ("af", "am", "bf", "bm"))))
        return
    voice = Voice(args.voice, args.speed, args.pitch)
    if args.say:
        Path("voice_test.wav").write_bytes(voice.synth(args.say))
        print("wrote voice_test.wav")
        return
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(voice))
    threading.Thread(target=announce, args=(args.port, args.voice, args.board), daemon=True).start()
    print(f"Voice server on port {args.port}. Ctrl-C to stop (Betty goes back to Piper).")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
