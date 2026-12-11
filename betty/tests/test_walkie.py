"""Walkie-talkie Betty: mailbox, instant phrase rules, record/play skills, web API."""
import json
import sys
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "uno_q_hat" / "python"))

import llm_engine
import main
import persona
import rule_parser
import web
from devices import MockEsp32, MockMcu, tone_wav
from messages import MessageStore, StoreError
from skills import validate_plan
from tts import MockTts

C = [{"id": "mommy", "name": "Mommy"}, {"id": "jakey", "name": "Jakey"}]


@pytest.fixture
def store(tmp_path):
    return MessageStore(tmp_path)


def make_betty(store, planner=None):
    out = []
    esp = MockEsp32()
    plan, _ = main.make_planner("rules", store)
    b = main.Betty("jake", MockMcu(), esp, MockTts(), planner or plan,
                   publish=lambda t, p, r=False: out.append((t, p)), store=store)
    b.runner.sleep = lambda s: None
    return b, out, esp


def replies(out):
    return [p for t, p in out if t == "jake"]


# ---------------------------------------------------------------- mailbox
def test_store_starts_with_mommy_and_jakey(store):
    assert store.contact_ids() == ["mommy", "jakey"]


def test_store_contacts_and_messages(store, tmp_path):
    store.add_contact("Grandma")
    assert "grandma" in store.contact_ids()
    with pytest.raises(StoreError):
        store.add_contact("grandma")
    m = store.add("jakey", "from", tone_wav(1.0))
    assert m["seconds"] == 1.0 and not m["heard"]
    assert store.unheard_for_kid()[0]["id"] == m["id"]
    store.mark_heard(m["id"])
    assert store.unheard_for_kid() == []
    assert MessageStore(tmp_path).last_from("jakey")["id"] == m["id"]   # survives a restart
    store.remove_contact("jakey")
    assert store.messages("jakey") == []


def test_store_rejects_unknown_contact(store):
    with pytest.raises(StoreError):
        store.add("santa", "to", tone_wav())


# ---------------------------------------------------------------- instant rules
@pytest.mark.parametrize("cmd,skill,person", [
    ("Send Jakey a message", "record_message", "jakey"),
    ("send a message to mom", "record_message", "mommy"),
    ("Hey Betty, tell mommy something", "record_message", "mommy"),
    ("record a message for Jackie", "record_message", "jakey"),
    ("Any new messages?", "play_new", None),
    ("play my messages", "play_new", None),
    ("Play the last message from Jakey", "play_last", "jakey"),
    ("Play a song", "play_tune", None),
    ("say hi", "chat", None),
    ("Hi Betty!", "chat", None),
])
def test_quick_rules(cmd, skill, person):
    p = rule_parser.quick(cmd, C)
    a = validate_plan(p)[0]
    assert a["skill"] == skill
    if person:
        assert a["args"]["person"] == person


@pytest.mark.parametrize("cmd", ["How are you?", "What's the weather?", "Can you tell me a story?",
                                 "Tell me a joke"])
def test_everything_else_goes_to_the_llm(cmd):
    assert rule_parser.quick(cmd, C) is None


def test_send_without_a_name_asks_who():
    a = rule_parser.quick("I want to send a message", C)["actions"][0]
    assert a["skill"] == "chat" and "Mommy or Jakey" in a["args"]["text"]


# ---------------------------------------------------------------- skills
def test_record_message_flow(store):
    b, out, esp = make_betty(store)
    b.handle_command("send jakey a message")
    assert esp.jingles == ["start", "done"] and esp.recordings == 1
    assert store.messages("jakey")[0]["direction"] == "to"
    r = replies(out)
    assert r[0] == persona.RECORD_START and r[-1].startswith("Nice!")


def test_silent_recording_is_not_saved(store):
    b, out, esp = make_betty(store)
    esp.next_peak = 100
    b.handle_command("send jakey a message")
    assert store.messages() == [] and persona.RECORD_EMPTY in replies(out)


def test_play_new_plays_each_unheard_message_once(store):
    store.add("mommy", "from", tone_wav(0.5))
    store.add("jakey", "from", tone_wav(0.5))
    b, out, esp = make_betty(store)
    b.handle_command("any new messages?")
    r = replies(out)
    assert r[0] == "Here's a message from Mommy!" and r[1] == "Here's a message from Jakey!"
    assert store.unheard_for_kid() == []
    b.handle_command("any new messages?")
    assert replies(out)[-1] == persona.NO_NEW


def test_play_last(store):
    b, out, esp = make_betty(store)
    b.handle_command("play the last message from mommy")
    assert replies(out)[-1] == "There aren't any messages from Mommy yet."
    store.add("mommy", "from", tone_wav(0.5))
    b.handle_command("play the last message from mommy")
    assert replies(out)[-1] == "Here's the last message from Mommy!"


def test_unknown_person_from_the_llm_gets_who_line(store):
    b, out, esp = make_betty(store, planner=lambda c: llm_engine.to_plan([["send", "santa"]]))
    b.handle_command("send santa a message")
    assert "Who should I send it to?" in replies(out)[-1] and esp.recordings == 0


def test_announce_and_imu_reactions(store):
    b, out, esp = make_betty(store)
    b.handle_announce("mommy")
    assert esp.jingles == ["message"] and "new message from Mommy" in replies(out)[-1]
    b.handle_imu("tipped")
    assert replies(out)[-1] in persona.TIPPED
    b.handle_imu("picked_up")
    assert replies(out)[-1] == "Can I have a hug?"


def test_llm_steps_expand(store):
    plan = llm_engine.to_plan([["send", "mommy"]])
    assert validate_plan(plan) == [{"skill": "record_message", "args": {"person": "mommy"}}]
    assert validate_plan(llm_engine.to_plan([["playnew"]]))[0]["skill"] == "play_new"
    assert validate_plan(llm_engine.to_plan([["song"]]))[0]["skill"] == "play_tune"


def test_grammar_names_follow_contacts():
    g = llm_engine.make_grammar(["mommy", "grandma"])
    assert 'person   ::= "\\"mommy\\"" | "\\"grandma\\""' in g


# ---------------------------------------------------------------- web API
@pytest.fixture
def server(store, tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "CERT_DIR", tmp_path / "no-certs")   # plain HTTP in tests
    got = []
    b, out, esp = make_betty(store)
    srv = web.start(store, b, got.append, port=0)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    yield base, got
    srv.shutdown()


def call(url, data=None, method=None, ctype="application/json"):
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": ctype})
    with urllib.request.urlopen(req, timeout=5) as r:
        body = r.read()
        return json.loads(body) if r.headers.get("Content-Type", "").startswith("application/json") else body


def test_web_send_and_list(server, store):
    base, got = server
    st = call(base + "/api/state")
    assert [c["id"] for c in st["contacts"]] == ["mommy", "jakey"]
    r = call(base + "/api/send?contact=jakey", data=tone_wav(1.0), method="POST", ctype="audio/wav")
    assert r["ok"] and got == ["jakey"]                    # Betty gets told to announce it
    msgs = call(base + "/api/messages?contact=jakey")["messages"]
    assert msgs[0]["direction"] == "from"
    wav = call(base + f"/api/audio/{msgs[0]['id']}.wav")
    assert wav[:4] == b"RIFF"


def test_web_contacts_and_bad_upload(server):
    base, _ = server
    call(base + "/api/contacts", data=b'{"name": "Grandma"}', method="POST")
    assert "grandma" in [c["id"] for c in call(base + "/api/state")["contacts"]]
    with pytest.raises(urllib.error.HTTPError):
        call(base + "/api/send?contact=jakey", data=b"not audio", method="POST", ctype="audio/wav")


def test_web_serves_the_app(server):
    base, _ = server
    page = call(base + "/")
    assert b"Betty's Mailbox" in page
