"""Hardware Betty talks to: the STM32 (over the Bridge) and the ESP32 body (over HTTP).

Each has a real and a mock version with the same methods, so all the Python can be
tested on a laptop (`--mock-mcu`, `--mock-esp32`).
"""
import json
import math
import struct
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import config

ICONS = {"none": 0, "happy": 1, "sad": 2, "thinking": 3, "confused": 4, "neutral": 5,
         "talking": 6}   # same numbers as ICONS[] in sketch.ino (mouth shapes)
STATUS_CODES = {"IDLE": 0, "THINKING": 1, "EXECUTING": 2, "ERROR": 3, "BOOTING": 4}


class DeviceError(Exception):
    pass


# ---------------------------------------------------------------- MCU (STM32)
class Mcu:
    """Calls the functions sketch.ino registers with Bridge.provide()."""

    def __init__(self):
        from arduino.app_utils import Bridge   # only exists on the board
        self._bridge = Bridge
        self._pool = ThreadPoolExecutor(max_workers=1)   # one Bridge call at a time

    def _call(self, name, *args):
        # 256-byte limit per message: our args are tiny, but check anyway.
        if sum(len(str(a)) for a in args) > 200:
            raise DeviceError(f"bridge args too long for {name}")
        fut = self._pool.submit(self._bridge.call, name, *args)
        try:
            return fut.result(timeout=config.BRIDGE_TIMEOUT_S)
        except Exception as e:
            raise DeviceError(f"bridge {name} failed: {e}") from e

    def display_text(self, text, loops=1):
        self._call("display_text", text[: config.MAX_MATRIX_CHARS], int(loops))

    def display_icon(self, icon, seconds=4):
        self._call("display_icon", ICONS.get(icon, 0), int(seconds))

    def set_status(self, state):
        self._call("set_status", STATUS_CODES.get(state.split(":")[0], 3))

    def ping(self):
        return self._call("ping") == 1


class MockMcu:
    def __init__(self):
        self.calls = []

    def display_text(self, text, loops=1):
        self.calls.append(("display_text", text[: config.MAX_MATRIX_CHARS], loops))
        print(f"[matrix] scroll {text!r}")

    def display_icon(self, icon, seconds=4):
        self.calls.append(("display_icon", icon, seconds))
        print(f"[matrix] icon {icon}")

    def set_status(self, state):
        self.calls.append(("set_status", state))

    def ping(self):
        return True


# ---------------------------------------------------------------- ESP32 body
class Esp32:
    def __init__(self, host=None, timeout=config.ESP32_TIMEOUT_S, hosts=None):
        self.hosts = [host] if host else list(hosts or config.ESP32_HOSTS)
        self.base = f"http://{self.hosts[0]}"
        self.timeout = timeout

    def relocate(self):
        """Find the body at another known address (she moved networks). True if found."""
        for h in self.hosts:
            base = f"http://{h}"
            try:
                with urllib.request.urlopen(base + "/health", timeout=1.5) as r:
                    if json.loads(r.read().decode() or "{}").get("ok"):
                        if base != self.base:
                            print(f"ESP32 found at {h}")
                        self.base = base
                        return True
            except Exception:
                continue
        return False

    def _request(self, path, data=None, timeout=None):
        req = urllib.request.Request(
            self.base + path, data=data, method="POST" if data is not None else "GET",
            headers={"Content-Type": "audio/wav"} if data is not None else {},
        )
        # The first request after a quiet spell can take ~2.5 s while the Wi-Fi link wakes
        # up, so a GET (safe to repeat) gets one retry. A POST (play_wav) never does.
        tries = 2 if data is None else 1
        for attempt in range(tries):
            try:
                with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                    return json.loads(r.read().decode() or "{}")
            except urllib.error.HTTPError as e:
                raise DeviceError(f"ESP32 {path}: HTTP {e.code}") from e
            except Exception as e:
                if attempt == tries - 1:
                    raise DeviceError(f"ESP32 {path}: {e}") from e

    def health(self):
        return self._request("/health")

    def imu(self):
        d = self._request("/imu")
        if not d.get("ok", True):
            raise DeviceError(d.get("error", "imu error"))
        return d

    def play_wav(self, wav_bytes):
        return self._request("/play_wav", data=wav_bytes)

    def squeeze(self):
        """{"count": n, "squeezed": bool, ...}. Short timeout: it's polled often."""
        d = self._request("/squeeze", timeout=config.SQUEEZE_TIMEOUT_S)
        if not d.get("ok", True):
            raise DeviceError(d.get("error", "squeeze sensor error"))
        return d

    # ---- walkie-talkie (see esp32_plushie/API.md) ----
    def jingle(self, name):
        """Built-in jingle: start | done | message | tune. Returns at once."""
        return self._request(f"/jingle?name={name}", data=b"")

    def imu_events(self):
        """{"tipped": n, "picked_up": m, ...}: counters that rise on each event."""
        d = self._request("/imu/events", timeout=config.SQUEEZE_TIMEOUT_S)
        if not d.get("ok", True):
            raise DeviceError(d.get("error", "imu events error"))
        return d

    def record(self, ms=config.RECORD_MS, silence_ms=config.RECORD_SILENCE_MS):
        """Record on her mic (blocks while recording). Returns (wav bytes, peak)."""
        url = (f"{self.base}/record?ms={int(ms)}&silence_ms={int(silence_ms)}"
               f"&speech_rms={config.RECORD_SPEECH_RMS}&quiet_rms={config.RECORD_QUIET_RMS}")
        try:
            with urllib.request.urlopen(url, timeout=config.RECORD_TIMEOUT_S) as r:
                return r.read(), int(r.headers.get("X-Peak", "0") or 0)
        except urllib.error.HTTPError as e:
            raise DeviceError(f"ESP32 /record: HTTP {e.code}") from e
        except Exception as e:
            raise DeviceError(f"ESP32 /record: {e}") from e

    def wait_quiet(self, limit_s=15.0):
        """Block until the speaker has finished (polls /health "playing")."""
        end = time.time() + limit_s
        time.sleep(0.15)
        while time.time() < end:
            try:
                if not self._request("/health", timeout=1.0).get("playing"):
                    return
            except DeviceError:
                return
            time.sleep(0.1)


class MockEsp32:
    def __init__(self, online=True):
        self.online = online
        self.played = []
        self.imu_reading = {"yaw": 12.5, "pitch": -3.0, "roll": 1.2, "orientation": "upright"}
        self.squeezes = 0
        self.jingles = []
        self.tipped = self.picked_up = 0
        self.recordings = 0
        self.next_recording, self.next_peak = tone_wav(0.5), 9000

    def _check(self):
        if not self.online:
            raise DeviceError("ESP32 offline (mock)")

    def health(self):
        self._check()
        return {"ok": True, "uptime_s": 1, "playing": False}

    def imu(self):
        self._check()
        return dict(self.imu_reading, ok=True)

    def squeeze(self):
        self._check()
        return {"ok": True, "count": self.squeezes, "squeezed": False}

    def play_wav(self, wav_bytes):
        self._check()
        self.played.append(wav_bytes)
        print(f"[speaker] {len(wav_bytes)} bytes of WAV")
        return {"ok": True, "bytes": len(wav_bytes)}

    def jingle(self, name):
        self._check()
        self.jingles.append(name)
        print(f"[speaker] jingle {name}")
        return {"ok": True}

    def imu_events(self):
        self._check()
        return {"ok": True, "tipped": self.tipped, "picked_up": self.picked_up}

    def record(self, ms=config.RECORD_MS, silence_ms=config.RECORD_SILENCE_MS):
        self._check()
        self.recordings += 1
        return self.next_recording, self.next_peak

    def wait_quiet(self, limit_s=15.0):
        return


def make_devices(mock_mcu=False, mock_esp32=False):
    mcu = None
    if not mock_mcu:
        try:
            mcu = Mcu()
        except ImportError:
            print("arduino.app_utils not found (not on the board): using mock MCU")
    return (mcu or MockMcu()), (MockEsp32() if mock_esp32 else Esp32())


def tone_wav(seconds=0.3, freq=660, rate=config.TTS_SAMPLE_RATE):
    """A short beep as a WAV, used by the mock TTS and for hardware checks."""
    n = int(seconds * rate)
    pcm = b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * freq * i / rate)))
                   for i in range(n))
    return wav_bytes(pcm, rate)


def wav_bytes(pcm, rate, channels=1):
    return (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt "
            + struct.pack("<IHHIIHH", 16, 1, channels, rate, rate * 2 * channels, 2 * channels, 16)
            + b"data" + struct.pack("<I", len(pcm)) + pcm)
