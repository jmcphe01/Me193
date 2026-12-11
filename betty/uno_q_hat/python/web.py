"""Betty's phone web app: a tiny HTTP(S) server on the Uno Q (port 7000).

Open https://<board-ip>:7000 on a phone on the same Wi-Fi. HTTPS (self-signed, from
../certs) is needed because phones only allow the microphone on secure pages; the
phone shows a warning once, tap through it. Without certs it serves plain HTTP
(listening works, recording on the phone doesn't).

API (JSON unless noted):
  GET    /                         the app (../web/index.html)
  GET    /api/state                contacts with counts + Betty's status
  GET    /api/messages?contact=id  that contact's messages, oldest first
  GET    /api/audio/<id>           the WAV (supports Range, which iOS needs)
  POST   /api/send?contact=id      body = WAV recorded on the phone -> Betty announces it
  POST   /api/messages/<id>/heard  the phone played a message the kid sent
  DELETE /api/messages/<id>
  POST   /api/contacts             {"name": "Grandma"}
  DELETE /api/contacts/<id>
"""
import io
import json
import re
import ssl
import socket
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import config
from sanitize import ascii_text
from messages import StoreError

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def clean_wav(data):
    """Phone upload -> 16 kHz mono 16-bit WAV, or raise StoreError."""
    try:
        with wave.open(io.BytesIO(data)) as w:
            ok = w.getsampwidth() == 2 and w.getnframes() > 0
            rate, ch = w.getframerate(), w.getnchannels()
    except (wave.Error, EOFError) as e:
        raise StoreError(f"not a WAV file ({e})")
    if not ok:
        raise StoreError("WAV must be 16-bit")
    if rate != config.TTS_SAMPLE_RATE or ch != 1:
        from tts import resample_wav
        data = resample_wav(data)
    return data


def make_handler(store, betty, on_message, on_command=None, voice=None):
    class Handler(BaseHTTPRequestHandler):
        server_version = "Betty/1"

        def log_message(self, fmt, *args):      # quiet: only errors get printed
            pass

        # ---- helpers ----
        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _error(self, msg, code=400):
            self._json({"ok": False, "error": msg}, code)

        def _body(self, limit):
            n = int(self.headers.get("Content-Length", 0) or 0)
            if n <= 0 or n > limit:
                raise StoreError("upload too big or empty")
            return self.rfile.read(n)

        def _debug_stream(self):
            """Server-sent events: Betty's debug events, live, for the laptop dashboard
            (same Wi-Fi, so it doesn't depend on the public MQTT broker)."""
            import debug
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seq, _ = debug.wait_events(-1)
            try:
                while True:
                    seq, events = debug.wait_events(seq, timeout=15)
                    if events:
                        self.wfile.write("".join(f"data: {m}\n\n" for m in events).encode())
                    else:
                        self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
            except (OSError, ValueError):
                pass

        def _route(self):
            u = urlparse(self.path)
            return [unquote(p) for p in u.path.strip("/").split("/") if p], parse_qs(u.query)

        # ---- GET ----
        def do_GET(self):
            parts, q = self._route()
            try:
                if not parts or parts == ["index.html"]:
                    return self._file(WEB_DIR / "index.html", "text/html; charset=utf-8")
                if parts == ["api", "state"]:
                    return self._json(self._state())
                if parts == ["api", "messages"]:
                    cid = (q.get("contact") or [""])[0]
                    return self._json({"ok": True, "messages": store.messages(cid)})
                if len(parts) == 3 and parts[:2] == ["api", "audio"]:
                    return self._audio(parts[2])
                if parts == ["api", "debug", "stream"]:
                    return self._debug_stream()
                return self._error("not found", 404)
            except StoreError as e:
                return self._error(str(e), 404)

        def _file(self, path, ctype):
            try:
                body = path.read_bytes()
            except OSError:
                return self._error("missing web/index.html", 500)
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _audio(self, mid):
            data = store.wav(mid.removesuffix(".wav"))
            start, end = 0, len(data) - 1
            rng = self.headers.get("Range", "")
            if rng.startswith("bytes="):            # iOS Safari won't play without this
                a, _, b = rng[6:].partition("-")
                start = int(a) if a else 0
                end = min(int(b), end) if b else end
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            else:
                self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            self.wfile.write(data[start:end + 1])

        def _state(self):
            msgs = store.messages()
            contacts = []
            for c in store.contacts():
                mine = [m for m in msgs if m["contact"] == c["id"]]
                contacts.append(dict(
                    c,
                    count=len(mine),
                    new_from_kid=sum(1 for m in mine if m["direction"] == "to" and not m["heard"]),
                    waiting_for_kid=sum(1 for m in mine if m["direction"] == "from" and not m["heard"]),
                ))
            st = betty.status_payload() if betty else {}
            return {"ok": True, "contacts": contacts,
                    "betty": {k: st.get(k) for k in ("state", "esp32_online", "new_messages", "boot")}}

        # ---- POST / DELETE ----
        def do_POST(self):
            parts, q = self._route()
            try:
                if parts == ["api", "voice"] and voice is not None:
                    # the laptop's Kokoro voice server says where it is. Only accept a
                    # server on the machine that's asking (no pointing Betty elsewhere).
                    body = json.loads(self._body(1000) or b"{}")
                    m = re.fullmatch(r"http://([\d.]+):(\d{2,5})", str(body.get("url", "")))
                    if not m or m.group(1) != self.client_address[0]:
                        return self._error("voice server must be on the sending machine", 400)
                    voice.register(m.group(0), re.sub(r"[^\w-]", "", str(body.get("voice", "")))[:20])
                    return self._json({"ok": True})
                if parts == ["api", "command"] and on_command:
                    # same as a message on ME193/q/jake/cmd (main sanitizes it), but over
                    # the local Wi-Fi, for when the public broker is down
                    text = json.loads(self._body(4000) or b"{}").get("text", "")
                    text = ascii_text(str(text), config.MAX_COMMAND_CHARS)
                    if not text:
                        return self._error("empty command", 400)
                    return self._json({"ok": bool(on_command(text)), "sent": text})
                if parts == ["api", "send"]:
                    cid = (q.get("contact") or [""])[0]
                    if not store.contact(cid):
                        return self._error("no such contact", 404)
                    m = store.add(cid, "from", clean_wav(self._body(config.MAX_UPLOAD_BYTES)))
                    on_message(m["contact"])
                    return self._json({"ok": True, "message": m})
                if len(parts) == 4 and parts[:2] == ["api", "messages"] and parts[3] == "heard":
                    store.mark_heard(parts[2])
                    return self._json({"ok": True})
                if parts == ["api", "contacts"]:
                    name = json.loads(self._body(1000) or b"{}").get("name", "")
                    return self._json({"ok": True, "contact": store.add_contact(name)})
                return self._error("not found", 404)
            except (StoreError, ValueError) as e:
                return self._error(str(e))

        def do_DELETE(self):
            parts, _ = self._route()
            try:
                if len(parts) == 3 and parts[:2] == ["api", "messages"]:
                    store.delete(parts[2])
                    return self._json({"ok": True})
                if len(parts) == 3 and parts[:2] == ["api", "contacts"]:
                    store.remove_contact(parts[2])
                    return self._json({"ok": True})
                return self._error("not found", 404)
            except StoreError as e:
                return self._error(str(e))

    return Handler


class _TlsOrRedirect(ThreadingHTTPServer):
    """HTTPS, but a browser that comes in with plain http:// (people type the address
    without it) gets a redirect to the https:// page instead of a dead connection."""
    ctx = None

    # The TLS-or-plain check runs in each connection's own thread, never in the accept
    # loop: browsers open spare connections and send nothing on them, and waiting on
    # those in the accept loop froze the whole site for everyone.
    def finish_request(self, sock, addr):
        sock.settimeout(10)
        try:
            first = sock.recv(1, socket.MSG_PEEK)
            if first == b"\x16":                      # a TLS handshake starts with 0x16
                tls = self.ctx.wrap_socket(sock, server_side=True)
                tls.settimeout(None)
                try:
                    self.RequestHandlerClass(tls, addr, self)
                finally:
                    try:
                        tls.close()
                    except OSError:
                        pass
                return
            if not first:
                return
            req = sock.recv(4096).decode("latin-1", "replace")
            host = re.search(r"(?im)^host:\s*([^\s:]+)", req)
            url = f"https://{host.group(1) if host else 'betty'}:{self.server_address[1]}/"
            sock.sendall(f"HTTP/1.1 301 Moved Permanently\r\nLocation: {url}\r\n"
                         "Content-Length: 0\r\nConnection: close\r\n\r\n".encode())
        except (OSError, ssl.SSLError):
            pass                                      # e.g. a browser rejecting the cert

    def handle_error(self, request, client_address):
        pass                                          # dropped phone connections are normal


def start(store, betty, on_message, port=config.WEB_PORT, on_command=None, voice=None):
    """Serve in a background thread. Returns the server (tests call shutdown())."""
    cert, key = config.CERT_DIR / "cert.pem", config.CERT_DIR / "key.pem"
    handler = make_handler(store, betty, on_message, on_command, voice)
    scheme = "http"
    if cert.exists() and key.exists():
        server = _TlsOrRedirect(("0.0.0.0", port), handler)
        server.ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        server.ctx.load_cert_chain(str(cert), str(key))
        scheme = "https"
    else:
        server = ThreadingHTTPServer(("0.0.0.0", port), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Web app: {scheme}://<board-ip>:{port}")
    return server
