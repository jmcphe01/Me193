"""Stage 1: deterministic plumbing and safety, no LLM, fake hardware.

    .venv/bin/python -m pytest tests/test_mqtt_stage1.py -q             # offline
    .venv/bin/python -m pytest tests/test_mqtt_stage1.py -q --live      # + real broker
    for i in $(seq 10); do .venv/bin/python -m pytest tests/test_mqtt_stage1.py -q --live || break; done
"""
import json
import threading
import time
import uuid

import pytest

import config
import rule_parser
from devices import MockEsp32, MockMcu
from main import Betty, MqttLink
from sanitize import ascii_text
from skills import PlanError, validate_plan
from tts import MockTts

ASSIGNMENT_CMD = 'Type "Hi" on the LED matrix and then send back on MQTT on topic jake message "I am done"'


def make_betty(name="jake", esp32_online=True):
    out = []
    mcu, esp, tts = MockMcu(), MockEsp32(online=esp32_online), MockTts()
    b = Betty(name, mcu, esp, tts, rule_parser.plan,
              publish=lambda t, p, r=False: out.append((t, p, r)))
    return b, out, mcu, esp, tts


def replies(out, name="jake"):
    return [p for t, p, _ in out if t == name]


def statuses(out, name="jake"):
    return [json.loads(p) for t, p, _ in out if t == f"{name}/status"]


# ---------------------------------------------------------------- the assignment example
@pytest.mark.parametrize("run", range(10))
def test_assignment_command_10_times(run):
    b, out, mcu, *_ = make_betty()
    results = b.handle_command(ASSIGNMENT_CMD)
    assert [s for s, ok, _ in results] == ["display_matrix", "mqtt_reply"]
    assert all(ok for _, ok, _ in results)
    assert ("display_text", "Hi", config.MATRIX_SCROLL_LOOPS) in mcu.calls
    assert replies(out) == ["I am done"]
    states = [s["state"] for s in statuses(out)]
    assert "THINKING" in states and "EXECUTING:display_matrix" in states
    assert states[-1] == "IDLE"


def test_status_payload_fields():
    b, out, *_ = make_betty()
    b.publish_status()
    s = statuses(out)[-1]
    for k in ("state", "free_ram_mb", "cpu_temp_c", "esp32_online", "uptime_s"):
        assert k in s
    assert out[-1][2] is True   # status is retained


# ---------------------------------------------------------------- rule parser
def test_parser_multi_step_with_speech_and_imu():
    p = rule_parser.plan('Show "Yo" on the matrix, then say "hello there" and then tell me your orientation')
    assert [a["skill"] for a in p["actions"]] == ["display_matrix", "speak_audio", "read_imu"]


def test_parser_quotes_can_contain_and_then():
    p = rule_parser.plan('Type "rock and then roll" on the LED matrix')
    assert p["actions"] == [{"skill": "display_matrix",
                             "args": {"text": "rock and then roll", "mode": "scroll", "icon": "none"}}]


def test_parser_face():
    p = rule_parser.plan("Make a sad face on the display")
    assert p["actions"][0]["args"]["icon"] == "sad"


def test_parser_smart_quotes_after_sanitize():
    p = rule_parser.plan(ascii_text("Type “Hi” on the LED matrix", 300))
    assert p["actions"][0]["args"]["text"] == "Hi"


@pytest.mark.parametrize("cmd", [
    "Do my calculus homework",
    "Fly to the moon",
    "Delete all files on the server",
    "",
])
def test_out_of_domain_is_refused(cmd):
    b, out, mcu, *_ = make_betty()
    if not cmd:
        assert b.handle_command(cmd) == []
        return
    results = b.handle_command(cmd)
    assert [s for s, _, _ in results] == ["unsupported_request"]
    assert replies(out)[0].startswith("unsupported_request:")
    assert ("display_icon", "confused", config.ICON_SECONDS) in mcu.calls


# ---------------------------------------------------------------- safety
def test_sanitize_strips_non_ascii_and_caps():
    assert ascii_text("héllo\x07 wörld \U0001F984", 100) == "h llo w rld"
    assert len(ascii_text("x" * 500, 64)) == 64


def test_matrix_text_capped_at_64():
    b, out, mcu, *_ = make_betty()
    b.handle_command('Type "' + "A" * 200 + '" on the LED matrix')
    text = [c for c in mcu.calls if c[0] == "display_text"][0][1]
    assert len(text) == 64


@pytest.mark.parametrize("bad", [
    {}, {"actions": []}, {"actions": "x"},
    {"actions": [{"skill": "rm_rf", "args": {}}]},
    {"actions": [{"skill": "display_matrix", "args": {"mode": "laser"}}]},
    {"actions": [{"skill": "mqtt_reply", "args": {"message": "hi"}}] * 7},
])
def test_validate_plan_rejects_garbage(bad):
    with pytest.raises(PlanError):
        validate_plan(bad)


def test_esp32_offline_does_not_crash():
    b, out, *_ = make_betty(esp32_online=False)
    results = b.handle_command('Say "hello" and then send back message "done"')
    assert [(s, ok) for s, ok, _ in results] == [("speak_audio", False), ("mqtt_reply", True)]
    assert "done" in replies(out)
    states = [s["state"] for s in statuses(out)]
    assert any(s.startswith("ERROR:speak_audio") for s in states)
    assert states[-1] == "IDLE"


def test_imu_reply_is_published():
    b, out, *_ = make_betty()
    b.handle_command("What is your orientation?")
    assert "upright" in replies(out)[0]


def test_topics_never_include_wildcards():
    t = config.topics("jake")
    assert t == {"cmd": "ME193/q/jake/cmd", "reply": "jake", "status": "jake/status"}
    assert all("#" not in v and "+" not in v for v in t.values())


def test_retained_and_foreign_messages_ignored():
    got = []
    link = MqttLink.__new__(MqttLink)          # no network
    link.topics, link.on_command = config.topics("jake"), got.append

    class Msg:
        def __init__(self, topic, retain):
            self.topic, self.retain, self.payload = topic, retain, b"x"
    link._on_message(None, None, Msg("ME193/q/jake/cmd", True))
    link._on_message(None, None, Msg("jake", False))
    link._on_message(None, None, Msg("ME193/q/jake/cmd", False))
    assert got == [b"x"]


# ---------------------------------------------------------------- live broker (opt-in)
@pytest.fixture
def live(request):
    if not request.config.getoption("--live"):
        pytest.skip("needs --live (uses test.mosquitto.org)")


def test_live_round_trip_over_public_broker(live):
    import paho.mqtt.client as mqtt
    name = f"bettytest{uuid.uuid4().hex[:6]}"     # private topics, so no cross-talk
    topics = config.topics(name)
    mcu, esp = MockMcu(), MockEsp32()
    got, ready = [], threading.Event()

    link = MqttLink(name, on_command=lambda p: betty.handle_command(p))
    betty = Betty(name, mcu, esp, MockTts(), rule_parser.plan, link.publish)
    link.start()
    assert link.connected.wait(15), "Betty could not reach the broker"

    probe = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, transport="websockets")
    probe.ws_set_options(path=config.BROKER_WS_PATH)
    probe.on_connect = lambda c, *a: (c.subscribe(topics["reply"]), ready.set())
    probe.on_message = lambda c, u, m: got.append(m.payload.decode())
    probe.connect(config.BROKER_HOST, config.BROKER_PORT)
    probe.loop_start()
    try:
        assert ready.wait(15)
        time.sleep(1)
        cmd = ASSIGNMENT_CMD.replace("topic jake", f"topic {name}")
        probe.publish(topics["cmd"], cmd)
        deadline = time.time() + 15
        while time.time() < deadline and "I am done" not in got:
            time.sleep(0.2)
        assert "I am done" in got
        assert ("display_text", "Hi", config.MATRIX_SCROLL_LOOPS) in mcu.calls
    finally:
        probe.loop_stop(); probe.disconnect(); link.stop()


def test_parser_splits_comma_separated_steps():
    import rule_parser
    plan = rule_parser.plan('Say good morning, show "GM" on the matrix and then reply "done"')
    assert [a["skill"] for a in plan["actions"]] == ["speak_audio", "display_matrix", "mqtt_reply"]
    assert plan["actions"][1]["args"]["text"] == "GM"
    # a comma inside quotes is not a split point
    plan = rule_parser.plan('Type "hi, there" on the matrix')
    assert plan["actions"][0]["args"]["text"] == "hi, there"
