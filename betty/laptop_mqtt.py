"""MQTT client for the laptop scripts.

The public course broker is flaky: sometimes the websocket handshake fails, sometimes
it connects but never answers. So this tries websockets, then plain TCP 1883, several
rounds, and only returns once the broker has really accepted the connection. The
returned client is already running (loop_start)."""
import threading
import time

import paho.mqtt.client as mqtt

import config

ROUNDS = 4
WAIT_S = 6


def connect(on_connect, on_message):
    last = "no answer"
    for rnd in range(ROUNDS):
        for transport, port in (("websockets", config.BROKER_PORT), ("tcp", 1883)):
            accepted = threading.Event()

            def _on_connect(c, userdata, flags, rc, props=None, _ev=accepted):
                if not rc.is_failure:
                    _ev.set()
                if on_connect:
                    on_connect(c, userdata, flags, rc, props)

            c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, transport=transport)
            if transport == "websockets":
                c.ws_set_options(path=config.BROKER_WS_PATH)
            c.on_connect, c.on_message = _on_connect, on_message
            try:
                c.connect(config.BROKER_HOST, port, keepalive=30)
                c.loop_start()
                if accepted.wait(WAIT_S):
                    return c
                last = f"{transport}:{port} connected but the broker never answered"
            except Exception as e:          # handshake refused, port blocked, DNS, ...
                last = f"{transport}:{port} {e}"
            c.loop_stop()
            try:
                c.disconnect()
            except Exception:
                pass
        print(f"  broker not answering ({last}), retrying...")
        time.sleep(2)
    raise SystemExit(f"Could not reach {config.BROKER_HOST} after {ROUNDS} tries: {last}. "
                     "Check the laptop's internet connection.")
