"""The fancy voice (Kokoro on the laptop), with Betty's own Piper as the fallback.

The laptop's voice/voice_server.py registers itself through the web app every 30 s
(POST /api/voice). While it's registered and answering, each sentence is sent there
and the WAV it returns is what she plays. If it's missing, slow or broken, she uses
Piper on the Uno Q, and stops asking the laptop for a while so she doesn't stall.
Her words are the same either way: they come from her LLM / persona.py.
"""
import json
import time
import urllib.request

import config

FORGET_AFTER_S = 90        # no heartbeat from the laptop for this long: forget it
BACKOFF_S = 30             # after a failure, use Piper for this long before retrying


class LaptopVoice:
    def __init__(self, local=None):
        self.local = local                 # tts.Tts (Piper / espeak-ng); set once loaded
        self.url = None
        self.voice = None
        self.seen = 0.0
        self.down_until = 0.0
        self.last_engine = None

    @property
    def engine(self):
        return self.local.engine if self.local else None

    def register(self, url, voice=None):
        if url != self.url or voice != self.voice:
            print(f"laptop voice: {voice or '?'} at {url}")
        self.down_until = 0.0              # it just said it's alive (e.g. after a restart)
        self.url, self.voice, self.seen = url, voice, time.time()

    def available(self):
        return (self.url is not None and time.time() - self.seen < FORGET_AFTER_S
                and time.time() >= self.down_until)

    def synthesize(self, text):
        if self.available():
            try:
                req = urllib.request.Request(f"{self.url}/tts", data=json.dumps({"text": text}).encode(),
                                             method="POST", headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=config.LAPTOP_VOICE_TIMEOUT_S) as r:
                    wav = r.read()
                if wav[:4] == b"RIFF":
                    self.last_engine = f"kokoro:{self.voice}" if self.voice else "laptop"
                    return wav
            except Exception as e:
                print(f"laptop voice failed ({e}); using Piper for {BACKOFF_S} s")
                self.down_until = time.time() + BACKOFF_S
        self.last_engine = self.local.engine
        return self.local.synthesize(text)

    def __getattr__(self, name):           # anything else (e.g. MockTts.spoken): the local one
        return getattr(self.__dict__["local"], name)

    def status(self):
        return {"laptop_voice": self.voice if self.available() else None}
