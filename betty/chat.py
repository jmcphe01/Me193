#!/usr/bin/env python3
"""Chat with Betty from the laptop terminal.

    cd betty && .venv/bin/python chat.py

Type a command and press Enter. It is published to ME193/q/jake/cmd; Betty's
replies (topic `jake`) and her state changes (topic `jake/status`) print below.
Ctrl-C or "quit" to leave.
"""
import json
import sys
import threading
from pathlib import Path

import paho.mqtt.client as mqtt

sys.path.insert(0, str(Path(__file__).resolve().parent / "uno_q_hat" / "python"))
import config  # noqa: E402
import laptop_mqtt  # noqa: E402

NAME = sys.argv[1] if len(sys.argv) > 1 else config.NAME
T = config.topics(NAME)
ready = threading.Event()
last_state = [None]


def on_connect(c, userdata, flags, rc, props=None):
    c.subscribe([(T["reply"], 0), (T["status"], 0)])
    ready.set()


def on_message(c, userdata, m):
    text = m.payload.decode(errors="replace")
    if m.topic == T["reply"]:
        print(f"\r  Betty: {text}\n> ", end="", flush=True)
        return
    try:
        st = json.loads(text)
    except ValueError:
        return
    state = st.get("state")
    if m.retain:          # status left on the broker: tells us if she's online
        print(f"\r  [Betty is {state}, planner {st.get('planner')}, "
              f"body online: {st.get('esp32_online')}]\n> ", end="", flush=True)
    elif state != last_state[0]:
        print(f"\r  [{state}]\n> ", end="", flush=True)
    last_state[0] = state


c = laptop_mqtt.connect(on_connect, on_message)
print(f"Talking to Betty on {T['cmd']}. Type a command, or 'quit'.")
try:
    while True:
        line = input("> ").strip()
        if line.lower() in ("quit", "exit"):
            break
        if line:
            c.publish(T["cmd"], line)
except (KeyboardInterrupt, EOFError):
    pass
c.loop_stop()
c.disconnect()
