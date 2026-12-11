#!/usr/bin/env python3
"""Betty's live debug dashboard (runs on the laptop).

    cd betty && .venv/bin/python debug_dash/dash.py        # opens http://localhost:7077

Everything Betty does, live, in one browser page:
  - the laptop mic: waveform, loudness vs. the talk threshold, what whisper heard, and
    whether it was sent (needs listen.py running in another terminal)
  - the pipeline for each command: instant rule -> guard -> LLM -> grounding -> skills
  - the LLM: the command's tokens, the context window, and every generated token with
    the model's top-5 candidates and probabilities, entropy, speed, and where the
    grammar overruled the model's favourite (from jake/debug on the MQTT broker)
  - speech, jingles, recordings (with the waveform of the message she recorded),
    her LED-matrix mouth, and the ESP32's IMU (orientation, up-vector, tip/pick counts)

Sources: MQTT (jake, jake/status, jake/debug, ME193/q/jake/cmd), UDP 7078 from
listen.py, HTTP polling of the ESP32, and the Uno Q's web app for recorded audio.
Nothing here can change Betty except the "send a command" box (it publishes to her
command topic, exactly like typing in chat.py).
"""
import argparse
import json
import queue
import re
import socket
import ssl
import sys
import threading
import time
import urllib.request
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "uno_q_hat" / "python")]
import config  # noqa: E402
import laptop_mqtt  # noqa: E402
from sanitize import ascii_text  # noqa: E402

PORT = 7077                       # (7000 is taken by macOS AirPlay)
UDP_PORT = 7078
BOARD_HOSTS = ["192.168.0.84", "10.247.137.42"]
HISTORY = 600                     # events replayed when the page (re)loads

clients = []                      # one queue per open browser tab
clients_lock = threading.Lock()
history = deque(maxlen=HISTORY)
latest = {}                       # last value of each "sticky" kind (status, imu, mic...)
UNSSL = ssl.create_default_context()
UNSSL.check_hostname = False
UNSSL.verify_mode = ssl.CERT_NONE  # the Uno Q's self-signed cert


def broadcast(src, data, keep=True):
    msg = {"src": src, "rx": round(time.time(), 3), **data}
    line = json.dumps(msg)
    if keep:
        history.append(line)
    with clients_lock:
        for q in clients:
            try:
                q.put_nowait(line)
            except queue.Full:
                pass


# ------------------------------------------------------------------ sources
def mqtt_source(name, state, mq):
    topics = config.topics(name)
    want = [(topics["reply"], 0), (topics["status"], 0), (f"{name}/debug", 0), (topics["cmd"], 0)]

    def on_connect(c, *a):
        c.subscribe(want)
        broadcast("sys", {"kind": "mqtt", "ok": True, "broker": config.BROKER_HOST})

    def on_message(c, u, m):
        text = m.payload.decode(errors="replace")
        if m.topic == f"{name}/debug":
            if DIRECT["live"]:           # already getting these straight from the board
                return
            try:
                broadcast("betty", json.loads(text))
            except ValueError:
                pass
        elif m.topic == topics["status"]:
            try:
                st = json.loads(text)
            except ValueError:
                return
            state["betty"] = st.get("state", "")
            latest["status"] = st
            broadcast("status", st, keep=False)
        elif m.topic == topics["reply"]:
            broadcast("reply", {"text": text})
        elif m.topic == topics["cmd"]:
            broadcast("cmd", {"text": text})

    def on_disconnect(c, *a):
        broadcast("sys", {"kind": "mqtt", "ok": False})

    while True:                      # the public broker comes and goes: never give up
        try:
            c = laptop_mqtt.connect(on_connect, on_message)
            c.on_disconnect = on_disconnect
            mq[0] = c
            return
        except SystemExit as e:
            broadcast("sys", {"kind": "mqtt", "ok": False, "detail": str(e)[:160]}, keep=False)
            print(f"  {e} Trying again in 10 s.")
            time.sleep(10)


def udp_source():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.bind(("127.0.0.1", UDP_PORT))
    except OSError:
        print(f"  (another dashboard already has the mic feed on UDP {UDP_PORT}; this one won't show the mic)")
        return
    while True:
        data, _ = s.recvfrom(65535)
        try:
            msg = json.loads(data)
        except ValueError:
            continue
        kind = msg.pop("k", "?")
        if kind == "lvl":
            broadcast("mic", {"kind": "lvl", **msg}, keep=False)
        else:
            if kind == "mic":
                latest["mic"] = msg
            broadcast("mic", {"kind": kind, **msg})


def get_json(url, timeout):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def imu_source(state):
    """Poll the ESP32 gently (it's single-threaded and also serves Betty)."""
    hosts = list(config.ESP32_HOSTS)
    host, last_health, fails = None, 0.0, 0
    while True:
        if host is None:
            for h in hosts:
                try:
                    get_json(f"http://{h}/health", 2.5)
                    host = h
                    broadcast("sys", {"kind": "esp32", "ok": True, "host": h})
                    break
                except Exception:
                    pass
            if host is None:
                broadcast("sys", {"kind": "esp32", "ok": False}, keep=False)
                time.sleep(5)
                continue
        if state.get("betty", "").startswith("RECORDING"):
            time.sleep(0.5)             # /record blocks the ESP32: don't pile up requests
            continue
        try:
            ev = get_json(f"http://{host}/imu/events", 2.0)
            imu = get_json(f"http://{host}/imu", 2.0)
            msg = {**imu, "up": ev.get("up"), "tipped": ev.get("tipped"),
                   "picked_up": ev.get("picked_up")}
            latest["imu"] = msg
            broadcast("imu", msg, keep=False)
            if time.time() - last_health > 5:
                hl = get_json(f"http://{host}/health", 2.0)
                latest["esp32"] = hl
                broadcast("esp32", hl, keep=False)
                last_health = time.time()
            fails = 0
        except Exception:
            fails += 1
            if fails >= 6:
                broadcast("sys", {"kind": "esp32", "ok": False}, keep=False)
                host, fails = None, 0
        time.sleep(0.2)


def find_board():
    for h in BOARD_HOSTS:
        try:
            urllib.request.urlopen(f"https://{h}:{config.WEB_PORT}/api/state", timeout=2,
                                   context=UNSSL).read()
            return h
        except Exception:
            pass
    return None


def board_source(board):
    """Poll the Uno Q's web app (it answers ~5 s into her boot, long before MQTT) so the
    page can show BOOTING with a progress bar, or 'not answering' while the App Lab
    container itself is still starting."""
    last = None
    while True:
        st = None
        if board[0] is None:
            board[0] = find_board()
        if board[0]:
            try:
                with urllib.request.urlopen(f"https://{board[0]}:{config.WEB_PORT}/api/state",
                                            timeout=3, context=UNSSL) as r:
                    st = json.loads(r.read()).get("betty") or {}
            except Exception:
                board[0] = None if last is None else board[0]
        msg = {"reachable": st is not None, "host": board[0], "state": (st or {}).get("state"),
               "boot": (st or {}).get("boot")}
        latest["board"] = msg
        broadcast("board", msg, keep=False)
        last = st
        time.sleep(2 if (st or {}).get("state") in (None, "BOOTING") else 5)


DIRECT = {"live": False}


def board_debug_source(board):
    """Betty's debug events straight from her web app (Server-Sent Events over the local
    Wi-Fi): ~instant, and immune to the public broker's stalls. MQTT jake/debug is the
    backup while this isn't connected."""
    while True:
        host = board[0]
        if not host:
            time.sleep(2)
            continue
        try:
            r = urllib.request.urlopen(f"https://{host}:{config.WEB_PORT}/api/debug/stream",
                                       timeout=30, context=UNSSL)
            DIRECT["live"] = True
            broadcast("sys", {"kind": "direct", "ok": True, "host": host})
            for line in r:
                if not line.startswith(b"data: "):
                    continue
                try:
                    broadcast("betty", json.loads(line[6:]))
                except ValueError:
                    pass
        except Exception:
            pass
        if DIRECT["live"]:
            broadcast("sys", {"kind": "direct", "ok": False})
        DIRECT["live"] = False
        time.sleep(2)


def parse_icons():
    """Betty's real mouth bitmaps, straight from the STM32 sketch."""
    src = (ROOT / "uno_q_hat" / "sketch" / "sketch.ino").read_text()
    block = src[src.index("const char* const ICONS"):src.index("};", src.index("const char* const ICONS"))]
    names = re.findall(r"//\s*\d+\s+(\w+)", block)
    rows = re.findall(r'"([.X]{13})"', block)
    icons = {n: rows[i * 8:(i + 1) * 8] for i, n in enumerate(names)}
    half = re.search(r"TALK_HALF\[ROWS\] = \{(.*?)\};", src, re.S)
    if half:
        icons["talk_half"] = re.findall(r'"([.X]{13})"', half.group(1))
    return icons


# ------------------------------------------------------------------ web server
def make_handler(mq, name, board):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="application/json"):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                return self.send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            if self.path == "/api/init":
                return self.send(200, {"icons": ICONS, "latest": latest, "name": name,
                                       "board": board[0], "n_ctx": config.N_CTX,
                                       "model": config.MODEL_FILE})
            if self.path.startswith("/api/audio/"):
                mid = re.sub(r"[^\w.-]", "", self.path.rsplit("/", 1)[-1])
                if not board[0]:
                    board[0] = find_board()
                try:
                    with urllib.request.urlopen(f"https://{board[0]}:{config.WEB_PORT}/api/audio/{mid}",
                                                timeout=8, context=UNSSL) as r:
                        return self.send(200, r.read(), "audio/wav")
                except Exception as e:
                    return self.send(502, {"error": str(e)})
            if self.path == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                q = queue.Queue(maxsize=2000)
                for line in list(history):
                    q.put_nowait(line)
                with clients_lock:
                    clients.append(q)
                try:
                    while True:
                        try:
                            line = q.get(timeout=15)
                            self.wfile.write(f"data: {line}\n\n".encode())
                        except queue.Empty:
                            self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                except OSError:
                    pass
                finally:
                    with clients_lock:
                        clients.remove(q)
                return
            self.send(404, {"error": "not found"})

        def do_POST(self):
            if self.path == "/api/cmd":
                n = min(int(self.headers.get("Content-Length", 0)), 2000)
                text = ascii_text(json.loads(self.rfile.read(n) or b"{}").get("text", ""),
                                  config.MAX_COMMAND_CHARS)
                if not text:
                    return self.send(400, {"ok": False, "error": "empty"})
                if board[0]:                # straight to Betty over Wi-Fi (no broker needed)
                    try:
                        req = urllib.request.Request(
                            f"https://{board[0]}:{config.WEB_PORT}/api/command",
                            data=json.dumps({"text": text}).encode(), method="POST",
                            headers={"Content-Type": "application/json"})
                        urllib.request.urlopen(req, timeout=4, context=UNSSL).read()
                        broadcast("cmd", {"text": text, "via": "direct"})
                        return self.send(200, {"ok": True, "sent": text, "via": "direct"})
                    except Exception:
                        pass
                if not mq[0]:
                    return self.send(503, {"ok": False, "error": "Betty unreachable (no board, no broker)"})
                mq[0].publish(config.topics(name)["cmd"], text)
                return self.send(200, {"ok": True, "sent": text, "via": "mqtt"})
            self.send(404, {"error": "not found"})
    return H


ICONS = {}


def main():
    global ICONS
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", default=config.NAME)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    ICONS = parse_icons()
    state = {}
    print("Connecting to the MQTT broker...")
    mq = [None]
    threading.Thread(target=mqtt_source, args=(args.name, state, mq), daemon=True).start()
    threading.Thread(target=udp_source, daemon=True).start()
    threading.Thread(target=imu_source, args=(state,), daemon=True).start()
    board = [None]
    threading.Thread(target=board_source, args=(board,), daemon=True).start()
    threading.Thread(target=board_debug_source, args=(board,), daemon=True).start()

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(mq, args.name, board))
    srv.daemon_threads = True
    url = f"http://localhost:{args.port}"
    print(f"Betty dashboard: {url}   (run listen.py in another terminal for the mic panel)")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
