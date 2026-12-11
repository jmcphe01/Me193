#!/usr/bin/env python3
"""Stand-in for Betty's ESP32 body: your Mac's speakers play her voice.

Speaks the same HTTP API as esp32_plushie.ino, so the hat can't tell the difference:
  GET  /health    -> {"ok": true, ...}
  GET  /imu       -> a pretend IMU reading (change it with the keys below)
  POST /play_wav  -> plays the WAV on the laptop speakers (macOS `afplay`)

Run it on the laptop (same Wi-Fi as the Uno Q):
    python3 laptop_body.py              # listens on port 8032
Then point the hat at it: ESP32_HOST = "<laptop-ip>:8032" in uno_q_hat/python/config.py
(or BETTY_ESP32 env var). The laptop IP is printed below.

While it runs, type a letter + Enter to fake an orientation:
    u upright   d upside_down   l lying_down   s shaken
"""
import json
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8032
MAX_BYTES = 4 * 1024 * 1024
START = time.time()

state = {"orientation": "upright", "player": None}
ANGLES = {"upright": (0, 0), "upside_down": (0, 180), "lying_down": (85, 0), "shaken": (20, -15)}
lock = threading.Lock()


def play(wav):
    f = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    f.write(wav)
    f.close()
    with lock:
        old = state["player"]
        if old and old.poll() is None:
            old.terminate()          # new speech interrupts old speech, like the ESP32
        state["player"] = subprocess.Popen(["afplay", "-v", "0.8", f.name])


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            p = state["player"]
            self._send(200, {"ok": True, "uptime_s": round(time.time() - START),
                             "device": "laptop", "playing": bool(p and p.poll() is None),
                             "imu": True})
        elif self.path == "/imu":
            o = state["orientation"]
            pitch, roll = ANGLES[o]
            self._send(200, {"ok": True, "yaw": round((time.time() * 3) % 360 - 180, 1),
                             "pitch": pitch, "roll": roll, "orientation": o})
        else:
            self._send(404, {"ok": False})

    def do_POST(self):
        if self.path != "/play_wav":
            return self._send(404, {"ok": False})
        n = int(self.headers.get("Content-Length", 0))
        if n <= 44 or n > MAX_BYTES:
            return self._send(413 if n > MAX_BYTES else 400, {"ok": False, "error": "bad size"})
        wav = self.rfile.read(n)
        if wav[:4] != b"RIFF" or wav[8:12] != b"WAVE":
            return self._send(400, {"ok": False, "error": "not a WAV"})
        play(wav)
        self._send(200, {"ok": True, "bytes": n})

    def log_message(self, fmt, *args):
        print(f"[{time.strftime('%H:%M:%S')}] {self.address_string()} {fmt % args}")


def local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    finally:
        s.close()


def keyboard():
    keys = {"u": "upright", "d": "upside_down", "l": "lying_down", "s": "shaken"}
    for line in sys.stdin:
        k = line.strip().lower()[:1]
        if k in keys:
            state["orientation"] = keys[k]
            print(f"orientation -> {keys[k]}")


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)   # logs show up immediately
    ip = local_ip()
    print(f"Betty's laptop body on http://{ip}:{PORT}")
    print(f'Set ESP32_HOST = "{ip}:{PORT}" in uno_q_hat/python/config.py')
    print("Keys: u upright, d upside_down, l lying_down, s shaken (then Enter)")
    if sys.stdin.isatty():
        threading.Thread(target=keyboard, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
