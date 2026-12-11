"""Kokoro-on-the-laptop voice with Piper fallback, and its registration endpoint."""
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "uno_q_hat" / "python"))

import config
import web
from devices import tone_wav
from laptop_voice import LaptopVoice
from messages import MessageStore
from tts import MockTts

FANCY = tone_wav(0.3, freq=880)


@pytest.fixture
def fake_laptop():
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Length", str(len(FANCY)))
            self.end_headers()
            self.wfile.write(FANCY)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_uses_piper_until_a_laptop_registers():
    v = LaptopVoice(MockTts())
    v.synthesize("hi")
    assert v.last_engine == "mock" and v.spoken == ["hi"]


def test_uses_the_laptop_when_registered(fake_laptop):
    v = LaptopVoice(MockTts())
    v.register(fake_laptop, "af_bella")
    assert v.synthesize("hello") == FANCY and v.last_engine == "kokoro:af_bella"
    assert v.spoken == []                          # Piper wasn't needed


def test_falls_back_to_piper_when_the_laptop_is_gone(monkeypatch):
    monkeypatch.setattr(config, "LAPTOP_VOICE_TIMEOUT_S", 0.5)
    v = LaptopVoice(MockTts())
    v.register("http://127.0.0.1:9", "af_bella")   # nothing listens there
    v.synthesize("still talking")
    assert v.last_engine == "mock" and not v.available()   # backs off for a while


def test_voice_server_must_be_the_sender(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CERT_DIR", tmp_path / "none")
    v = LaptopVoice(MockTts())

    class B:
        def status_payload(self):
            return {}
    srv = web.start(MessageStore(tmp_path), B(), lambda c: None, port=0, voice=v)
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def post(url):
        req = urllib.request.Request(base + "/api/voice", data=json.dumps({"url": url, "voice": "af_sky"}).encode(),
                                     method="POST", headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=3).read()
    with pytest.raises(urllib.error.HTTPError):
        post("http://10.1.2.3:7090")               # someone else's machine: refused
    post("http://127.0.0.1:7090")
    assert v.url == "http://127.0.0.1:7090" and v.voice == "af_sky"
    srv.shutdown()
