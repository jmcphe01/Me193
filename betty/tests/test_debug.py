"""Dashboard debug events: the token tracer and the pipeline events."""
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")   # comes with llama-cpp-python on the board

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "uno_q_hat" / "python"))

import debug
import main
from devices import MockEsp32, MockMcu
from messages import MessageStore
from tts import MockTts

VOCAB = ["[", "[\"", "chat", "send", "\",\"", "Hi", "]", "]]", "x", "y"]


class FakeLlm:
    """Enough of llama_cpp.Llama for TokenTracer: n_tokens, _input_ids, detokenize."""
    def __init__(self):
        self._input_ids = np.zeros(64, dtype=np.intc)
        self.n_tokens = 10                          # the prompt

    def detokenize(self, ids):
        return VOCAB[ids[0]].encode()

    def accept(self, tok):
        self._input_ids[self.n_tokens] = tok
        self.n_tokens += 1


def collect(monkeypatch):
    got = []
    debug.setup(lambda topic, payload: got.append((topic, json.loads(payload))), "jake")
    monkeypatch.setattr(debug, "_publish", debug._publish)
    return got


def test_token_tracer_reports_top_candidates_and_grammar_overrides(monkeypatch):
    got = collect(monkeypatch)
    llm = FakeLlm()
    tr = debug.TokenTracer(llm)
    # step 0: model prefers "x" (8) but the grammar picks "[" (0)
    s0 = np.full(len(VOCAB), -5.0, dtype=np.float32); s0[8] = 3.0; s0[0] = 2.0
    tr(None, s0); llm.accept(0)
    # step 1: model prefers "chat" (2) and gets it
    s1 = np.full(len(VOCAB), -5.0, dtype=np.float32); s1[2] = 4.0
    tr(None, s1); llm.accept(2)
    tr.close("chat")
    toks = [p for t, p in got if p["ev"] == "tok"]
    assert all(t == "jake/debug" for t, _ in got)
    assert toks[0]["chosen"] == "[" and toks[0]["forced"] and toks[0]["rank"] == 2
    assert toks[0]["top"][0][0] == "x" and 0 < toks[0]["chosen_p"] < toks[0]["top"][0][1]
    assert toks[1]["chosen"] == "chat" and not toks[1]["forced"]
    assert len(toks[1]["top"]) == debug.TokenTracer.TOP
    debug._publish = None


def test_pipeline_events_for_a_command(tmp_path, monkeypatch):
    got = collect(monkeypatch)
    store = MessageStore(tmp_path)
    plan, _ = main.make_planner("rules", store)
    mcu, esp, tts = MockMcu(), MockEsp32(), MockTts()
    debug.hook_devices(mcu, esp, tts)
    b = main.Betty("jake", mcu, esp, tts, plan, publish=lambda *a, **k: None, store=store)
    b.runner.sleep = lambda s: None
    b.handle_command("send jakey a message")
    evs = [p["ev"] for _, p in got]
    for e in ("heard", "stage", "plan", "skill", "tts", "jingle", "record", "recorded", "face"):
        assert e in evs, e
    debug._publish = None


def test_emit_is_silent_without_setup():
    debug._publish = None
    debug.emit("heard", cmd="hi")                    # no error, nothing to send
