"""Text to speech, fully on the Uno Q. Returns 16 kHz mono 16-bit WAV bytes.

Tries, in order:
  1. piper (`pip install piper-tts` + a voice .onnx in ../voices/): natural voice
  2. espeak-ng (if the binary exists in the container): robotic but tiny
Use MockTts for tests.
"""
import array
import io
import shutil
import subprocess
import wave
from pathlib import Path

import config
from devices import tone_wav, wav_bytes


class TtsUnavailable(Exception):
    pass


def resample_wav(data, rate_out=config.TTS_SAMPLE_RATE):
    """Any 16-bit PCM WAV -> mono 16-bit at rate_out (linear interpolation, no numpy)."""
    with wave.open(io.BytesIO(data)) as w:
        ch, rate, width = w.getnchannels(), w.getframerate(), w.getsampwidth()
        frames = w.readframes(w.getnframes())
    if width != 2:
        raise TtsUnavailable("TTS produced non 16-bit audio")
    s = array.array("h", frames)
    if ch == 2:
        s = array.array("h", ((s[i] + s[i + 1]) // 2 for i in range(0, len(s) - 1, 2)))
    if rate != rate_out and len(s) > 1:
        n = int(len(s) * rate_out / rate)
        step = (len(s) - 1) / max(n - 1, 1)
        out = array.array("h", bytes(2 * n))
        for i in range(n):
            x = i * step
            j = int(x)
            f = x - j
            b = s[j + 1] if j + 1 < len(s) else s[j]
            out[i] = int(s[j] + (b - s[j]) * f)
        s = out
    return wav_bytes(s.tobytes(), rate_out)


class Tts:
    def __init__(self):
        self._piper = None
        voice = Path(config.PIPER_VOICE)
        if voice.exists():
            try:
                from piper import PiperVoice
                self._piper = PiperVoice.load(str(voice))   # loaded once, kept in RAM
            except Exception as e:
                print(f"piper not usable ({e}); falling back to espeak-ng")
        self._espeak = shutil.which("espeak-ng") or shutil.which("espeak")
        self.engine = "piper" if self._piper else ("espeak-ng" if self._espeak else None)
        print(f"TTS engine: {self.engine or 'NONE (speech disabled)'}")

    def synthesize(self, text):
        if self._piper:
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                self._piper.synthesize_wav(text, w)
            return resample_wav(buf.getvalue())
        if self._espeak:
            r = subprocess.run(
                [self._espeak, "-v", config.ESPEAK_VOICE, "-s", str(config.ESPEAK_SPEED_WPM),
                 "--stdout", text],
                capture_output=True, timeout=10,
            )
            if r.returncode != 0 or not r.stdout:
                raise TtsUnavailable(r.stderr.decode(errors="ignore")[:100])
            return resample_wav(r.stdout)
        raise TtsUnavailable("no TTS engine installed (piper or espeak-ng)")


class MockTts:
    engine = "mock"

    def __init__(self):
        self.spoken = []

    def synthesize(self, text):
        self.spoken.append(text)
        return tone_wav(0.2)
