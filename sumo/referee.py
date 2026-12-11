import json
import time
import numpy as np
import sounddevice as sd
from mqttlib import MQTTClient

DIST_TOPIC = "ME193/1129/distance"
CMD_TOPIC = "ME193/1129/cmd"
STOP_MSG = "STOP_1129"     # distinctive, since the broker is public
RESET_MSG = "RESET_1129"

def on_distance(topic, payload):
    if isinstance(payload, bytes):   # unsure whether mqttlib gives str or bytes
        payload = payload.decode()
    try:
        m = json.loads(payload)
        print(f"angle {m['angle']:4d}  {m['dist_mm']:4d} mm  target={m['target']}  mode={m['mode']}")
    except Exception:
        print(f"[{topic}] {payload}")

def play_sad(start_hz=440.0, steps=8, note_s=0.35, fs=44100):
    chunks = []
    for n in range(steps):
        f = start_hz * 2 ** (-n / 12)               # one semitone down per step
        dur = note_s if n < steps - 1 else note_s * 3   # hold the last note
        t = np.arange(int(fs * dur)) / fs
        env = np.minimum(1, np.minimum(t / 0.02, (dur - t) / 0.05))  # remove clicks
        chunks.append(0.4 * np.sin(2 * np.pi * f * t) * env)
    sd.play(np.concatenate(chunks).astype(np.float32), fs)
    sd.wait()

with MQTTClient() as client:
    client.subscribe(DIST_TOPIC, on_distance)
    print("Enter = trigger loss.  r + Enter = reset robot.  Ctrl+C = quit.")
    while True:
        s = input().strip().lower()
        if s == "r":
            client.publish(CMD_TOPIC, RESET_MSG)
            print("reset sent")
        else:
            client.publish(CMD_TOPIC, STOP_MSG)   # stop the robot first
            play_sad()