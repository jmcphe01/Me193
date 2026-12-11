"""Kid persona, chat answers, the task precheck and squeeze reactions (offline)."""
import json

import guard
import llm_engine
import persona
import rule_parser
from devices import MockEsp32, MockMcu
from main import Betty
from skills import validate_plan
from tts import MockTts


def make_betty(planner=rule_parser.plan):
    out = []
    esp = MockEsp32()
    b = Betty("jake", MockMcu(), esp, MockTts(), planner,
              publish=lambda t, p, r=False: out.append((t, p)))
    return b, out, esp


def states(out):
    return [json.loads(p)["state"] for t, p in out if t == "jake/status"]


# ---------------------------------------------------------------- chat skill
def test_chat_speaks_and_replies_the_same_words():
    plan = llm_engine.to_plan([["chat", "Some days more than others."]])
    b, out, esp = make_betty(lambda c: plan)
    res = b.handle_command("Are you real?")
    assert [(s, ok) for s, ok, _ in res] == [("chat", True)]
    assert ("jake", "Some days more than others.") in out
    assert len(esp.played) == 1
    assert "EXECUTING:chat" in states(out)


def test_chat_text_still_sent_when_speaker_is_dead():
    plan = llm_engine.to_plan([["chat", "I'm here."]])
    b, out, esp = make_betty(lambda c: plan)
    esp.online = False
    res = b.handle_command("hello?")
    assert ("jake", "I'm here.") in out and res[0][1] is False


def test_validate_rejects_empty_chat():
    import pytest
    from skills import PlanError
    with pytest.raises(PlanError):
        validate_plan({"actions": [{"skill": "chat", "args": {"text": "   "}}]})


# ---------------------------------------------------------------- guard + chat
def test_chat_kept_when_nothing_else_was_asked():
    plan = llm_engine.to_plan([["chat", "I had one before you."]])
    assert guard.ground("Do you have a name?", plan) == plan


def test_chat_dropped_when_a_real_command_is_there():
    plan = llm_engine.to_plan([["face", "happy"], ["chat", "Yay!"]])
    got = guard.ground("Show a happy face", plan)
    assert [a["skill"] for a in got["actions"]] == ["display_matrix"]


def test_tasks_refused_before_the_llm_runs():
    calls = []
    planner = guard.guarded(lambda c: calls.append(c) or llm_engine.to_plan([["chat", "Paris"]]))
    for cmd in ["Solve x^2 - 4 = 0 for me", "Walk over to the door",
                "Take a photo of the room and email it to me", "Do my math homework",
                "What's the weather tomorrow?", "What is 12 * 7"]:
        acts = planner(cmd)["actions"]
        assert [a["skill"] for a in acts] == ["unsupported_request"], cmd
        assert acts[0]["args"]["reason"] == persona.REFUSE_TASK
    assert calls == []          # the LLM never ran


def test_task_words_inside_quotes_are_fine():
    assert guard.precheck('Say "I can walk and take photos"') is None
    assert guard.precheck('Scroll "2+2=4" on the matrix') is None


def test_chatting_is_not_a_task():
    for cmd in ["Are you real?", "Do you want to play?", "I'm sad.", "Will you remember me?",
                "Is someone listening to us?", "Where do you go when you're not talking?"]:
        assert guard.precheck(cmd) is None, cmd


# ---------------------------------------------------------------- rule parser fallback
def test_rule_parser_answers_chat_with_stand_in_line():
    p = rule_parser.plan("Are you real?")
    assert p["actions"] == [{"skill": "chat", "args": {"text": persona.FALLBACK_CHAT}}]


def test_rule_parser_still_refuses_tasks():
    p = rule_parser.plan("Do my calculus homework")
    assert p["actions"][0]["skill"] == "unsupported_request"


def test_guarded_llm_timeout_on_chat_falls_back_to_stand_in():
    def slow(c):
        raise llm_engine.LlmTimeout("LLM took more than 15s")
    planner = guard.guarded(slow, fallback=rule_parser.plan)
    assert planner("Will you remember me?")["actions"][0]["skill"] == "chat"


# ---------------------------------------------------------------- squeeze
def test_squeeze_smiles_and_says_a_line():
    b, out, esp = make_betty()
    res = b.handle_squeeze(1)
    assert [s for s, ok, _ in res if ok] == ["display_matrix", "chat"]
    assert ("display_icon", "happy", 4) in b.mcu.calls
    replies = [p for t, p in out if t == "jake"]
    assert len(replies) == 1 and len(esp.played) == 1
    st = states(out)
    assert "SQUEEZED" in st and st[-1] == "IDLE"
    assert json.loads([p for t, p in out if t == "jake/status"][-1])["squeezes"] == 1


def test_squeeze_lines_never_repeat_back_to_back():
    lines = [persona.squeeze_line(n) for n in range(1, 40)]
    assert all(a != b for a, b in zip(lines, lines[1:]))
    assert any("squeezes" in l for l in [persona.squeeze_line(7) for _ in range(60)])


def test_mock_esp32_squeeze_counter():
    esp = MockEsp32()
    assert esp.squeeze()["count"] == 0
    esp.squeezes = 3
    assert esp.squeeze()["count"] == 3


# ---------------------------------------------------------------- real misses from the persona benchmark
def test_repeated_steps_collapse():
    plan = llm_engine.to_plan(json.loads('[["imu"],["imu"],["imu"]]'))
    got = guard.ground("What are your yaw, pitch and roll?", plan)
    assert [a["skill"] for a in got["actions"]] == ["read_imu"]


def test_ungrounded_line_becomes_her_chat_answer():
    out = ('[["face","confused"],["say","I am sorry you are feeling sad. Lets talk about '
           'something fun."]]')
    got = guard.ground("I'm sad.", llm_engine.to_plan(json.loads(out)))
    assert got["actions"] == [{"skill": "chat", "args": {
        "text": "I am sorry you are feeling sad. Lets talk about something fun."}}]


# ---------------------------------------------------------------- mouth
def test_mouth_moves_while_she_talks():
    plan = llm_engine.to_plan([["chat", "Some days more than others."]])
    b, out, esp = make_betty(lambda c: plan)
    b.handle_command("Are you real?")
    talking = [c for c in b.mcu.calls if c[:2] == ("display_icon", "talking")]
    assert len(talking) == 1 and talking[0][2] >= 1


def test_mouth_icons_match_the_sketch():
    import re
    from pathlib import Path
    from devices import ICONS
    sketch = (Path(__file__).parents[1] / "uno_q_hat/sketch/sketch.ino").read_text()
    names = re.findall(r"\{ // (\d) (\w+)", sketch)
    assert {n: int(i) for i, n in names} == ICONS


# ---------------------------------------------------------------- speed: one sentence
def test_chat_stops_after_first_sentence():
    f = llm_engine._first_sentence_chat
    assert json.loads(f('[["chat","No, I\'m a unicorn. I don')) == [["chat", "No, I'm a unicorn."]]
    assert f('[["chat","Hmm. Maybe') is None              # too short to be her answer
    assert f('[["say","Hello there friend. Bye') is None   # only chat is cut, never copied text
    assert f('[["chat","Short"]]') is None


def test_complete_plan_detected():
    assert llm_engine._complete('[["imu"]]')
    assert not llm_engine._complete('[["imu"]')
