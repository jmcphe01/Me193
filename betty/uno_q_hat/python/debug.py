"""Debug events for the laptop dashboard (betty/debug_dash).

Betty publishes small JSON events on `jake/debug` (publish only; she never subscribes to
it). Every event is {"ev": name, "t": unix time, ...}. Nothing here may slow her down
or crash her: emit() swallows every error, and is a no-op until main.py calls setup().

Events: heard, plan, stage, llm_start, tok, llm_done, skill, tts, face, play, jingle,
record, recorded, announce, imu_event.
"""
import json
import threading
import time
from collections import deque

_publish = None
_topic = None
MAX_BYTES = 1800
# The same events, kept for the web app's /api/debug/stream (same Wi-Fi, no broker):
# a ring buffer of (seq, json) plus a condition the stream waits on.
_ring = deque(maxlen=400)
_seq = 0
_cond = threading.Condition()


def setup(publish, name):
    global _publish, _topic
    _publish, _topic = publish, f"{name}/debug"


def enabled():
    return _publish is not None


def emit(ev, **fields):
    if _publish is None:
        return
    try:
        fields["ev"], fields["t"] = ev, round(time.time(), 3)
        msg = json.dumps(fields, default=str)
        if len(msg) > MAX_BYTES:
            msg = json.dumps({"ev": ev, "t": fields["t"], "truncated": True,
                              **{k: (v if len(str(v)) < 200 else str(v)[:200])
                                 for k, v in fields.items() if k not in ("ev", "t")}},
                             default=str)[:MAX_BYTES]
        _push(msg)
        _publish(_topic, msg)
    except Exception:
        pass


def _push(msg):
    global _seq
    with _cond:
        _seq += 1
        _ring.append((_seq, msg))
        _cond.notify_all()


def wait_events(after, timeout=15.0):
    """Events newer than seq `after` (blocks up to `timeout` for the first one).
    Returns (last_seq, [json strings]). after=-1 means only new ones from now."""
    with _cond:
        if after < 0:
            return _seq, []
        if not any(s > after for s, _ in _ring):
            _cond.wait(timeout)
        return _seq, [m for s, m in _ring if s > after]


def instrument(obj, method, ev, describe=lambda args, kw, result, secs: {}, before=False):
    """Wrap obj.method so every call emits `ev`, with timing, after it returns.
    before=True: emit when the call starts (for things the eye should see at once,
    like the mouth), with result=None and secs=0."""
    if before:
        inner0 = getattr(obj, method)

        def early(*args, **kw):
            try:
                emit(ev, **describe(args, kw, None, 0))
            except Exception:
                pass
            return inner0(*args, **kw)
        setattr(obj, method, early)
        return
    inner = getattr(obj, method)

    def wrapped(*args, **kw):
        t0 = time.time()
        result = inner(*args, **kw)
        try:
            emit(ev, secs=round(time.time() - t0, 3), **describe(args, kw, result, time.time() - t0))
        except Exception:
            pass
        return result
    setattr(obj, method, wrapped)


def wav_seconds(wav):
    try:
        return round((len(wav) - 44) / 32000, 2)          # 16 kHz mono 16-bit
    except Exception:
        return None


def hook_devices(mcu, esp32, tts):
    """Report faces, speech, sounds and recordings without touching the skill code."""
    instrument(tts, "synthesize", "tts",
               lambda a, k, r, s: {"text": a[0] if a else k.get("text"), "audio_s": wav_seconds(r),
                                   "engine": getattr(tts, "last_engine", None) or getattr(tts, "engine", None)})
    # the mouth: reported *before* the Bridge call, with how long the sketch holds it
    # (it falls back to the happy resting mouth by itself afterwards)
    instrument(mcu, "display_icon", "face",
               lambda a, k, r, s: {"icon": a[0] if a else k.get("icon"),
                                   "seconds": a[1] if len(a) > 1 else k.get("seconds", 4)},
               before=True)
    instrument(mcu, "display_text", "face", lambda a, k, r, s: {"icon": "text", "text": a[0] if a else ""},
               before=True)
    instrument(esp32, "play_wav", "play", lambda a, k, r, s: {"audio_s": wav_seconds(a[0]) if a else None})
    instrument(esp32, "jingle", "jingle", lambda a, k, r, s: {"name": a[0] if a else k.get("name")})
    instrument(esp32, "record", "record",
               lambda a, k, r, s: {"audio_s": wav_seconds(r[0]), "peak": r[1]})


class TokenTracer:
    """llama.cpp logits processor: sees the model's raw scores for every generated token
    *before* the grammar filters them, so the dashboard can show what the model wanted
    (top-5 candidates with probabilities) next to what the grammar let it say."""

    TOP = 5

    def __init__(self, llm):
        self.llm = llm
        self.pending = None          # step whose chosen token we learn on the next call
        self.i = 0
        self.t_last = time.time()

    def piece(self, tok):
        try:
            return self.llm.detokenize([int(tok)]).decode("utf-8", errors="replace")
        except Exception:
            return "?"

    def __call__(self, input_ids, scores):
        try:
            import numpy as np
            n = self.llm.n_tokens
            if self.pending is not None and n > 0:
                self._finish(int(self.llm._input_ids[n - 1]))
            x = np.asarray(scores, dtype=np.float32)
            top = np.argpartition(-x, self.TOP)[:self.TOP]
            top = top[np.argsort(-x[top])]
            m = float(x.max())
            ex = np.exp(x - m)
            z = float(ex.sum())
            p = ex / z
            nz = p[p > 1e-9]
            entropy = float(-(nz * np.log2(nz)).sum())
            now = time.time()
            self.pending = {"i": self.i, "n_ctx_used": int(n), "ms": round((now - self.t_last) * 1000),
                            "entropy": round(entropy, 2),
                            "top": [[self.piece(t), round(float(p[t]), 4), int(t)] for t in top],
                            "_p": p}
            self.t_last = now
            self.i += 1
        except Exception:
            pass
        return scores

    def _finish(self, chosen):
        st, self.pending = self.pending, None
        p = st.pop("_p")
        st["chosen"] = self.piece(chosen)
        st["chosen_p"] = round(float(p[chosen]), 4)
        st["forced"] = chosen != st["top"][0][2]          # the grammar overruled the model
        st["rank"] = int((p > p[chosen]).sum()) + 1
        for t in st["top"]:
            t.pop()
        emit("tok", **st)

    def close(self, last_text=None):
        """The stream stopped: report the final step (its token never got evaluated)."""
        if self.pending is None:
            return
        try:
            st, self.pending = self.pending, None
            st.pop("_p")
            st["chosen"] = last_text if last_text is not None else st["top"][0][0]
            st["chosen_p"] = st["top"][0][1] if st["chosen"] == st["top"][0][0] else None
            st["forced"] = st["chosen"] != st["top"][0][0]
            for t in st["top"]:
                t.pop()
            emit("tok", **st)
        except Exception:
            pass
