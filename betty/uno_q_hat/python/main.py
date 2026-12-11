"""Betty, hat node entry point (Arduino Uno Q, Linux side).

MQTT command -> sanitize -> planner (exact phrase rules, else LLM) -> validate -> skills -> reply.
Also: the phone web app (web.py, port 7000), new-message announcements, and IMU
reactions (tipped -> "Weee!", picked up -> "Can I have a hug?").

On the board App Lab runs this with no arguments (settings come from config.py and
BETTY_* environment variables). On a laptop:

    python main.py --mock-mcu --mock-esp32 --name jake          # real broker, fake hardware
    python main.py --mock-mcu --mock-esp32 --offline            # type commands, no broker
"""
import argparse
import json
import queue
import threading
import time
import uuid

import config
import debug
import persona
from devices import DeviceError, make_devices
from messages import MessageStore
from sanitize import ascii_text
from skills import PlanError, SkillRunner, validate_plan
import rule_parser

try:
    from arduino.app_utils import App
except ImportError:
    App = None


# ---------------------------------------------------------------- system stats
def free_ram_mb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return round(int(line.split()[1]) / 1024)
    except OSError:
        pass
    return None


def cpu_temp_c():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return round(int(f.read().strip()) / 1000, 1)
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------- Betty
class Betty:
    """Everything except the network. `publish(topic, payload, retain)` is injected,
    so tests can capture output without a broker."""

    def __init__(self, name, mcu, esp32, tts, planner, publish, planner_name="rules", store=None):
        self.name = name
        self.topics = config.topics(name)
        self.mcu, self.esp32 = mcu, esp32
        self.planner, self.planner_name = planner, planner_name
        self._publish = publish
        self.state = "BOOTING"
        self.esp32_online = False
        self.started = time.time()
        self.commands_done = 0
        self.squeezes = 0
        self._lock = threading.Lock()
        self.store = store
        self.reactions = 0
        self.runner = SkillRunner(mcu, esp32, tts, publish=self.reply, on_state=self.set_state,
                                  store=store)

    # ---- output ----
    def reply(self, text):
        self._publish(self.topics["reply"], ascii_text(text, config.MAX_REPLY_CHARS), False)

    def status_payload(self):
        return {
            "state": self.state,
            "name": self.name,
            "planner": self.planner_name,
            "uptime_s": round(time.time() - self.started),
            "free_ram_mb": free_ram_mb(),
            "cpu_temp_c": cpu_temp_c(),
            "esp32_online": self.esp32_online,
            "commands_done": self.commands_done,
            "squeezes": self.squeezes,
            "reactions": self.reactions,
            "new_messages": len(self.store.unheard_for_kid()) if self.store else 0,
            "voice": getattr(self.runner.tts, "last_engine", None) or getattr(self.runner.tts, "engine", None),
            "laptop_voice": (self.runner.tts.status().get("laptop_voice")
                             if hasattr(self.runner.tts, "status") else None),
        }

    def publish_status(self):
        self._publish(self.topics["status"], json.dumps(self.status_payload()), True)

    def set_state(self, state):
        with self._lock:
            changed = state != self.state
            self.state = state
        if changed:
            debug.emit("state", state=state)
            try:
                self.mcu.set_status(state)
            except DeviceError as e:
                print(f"status LED: {e}")
            self.publish_status()

    def check_esp32(self):
        try:
            self.esp32.health()
            self.esp32_online = True
        except DeviceError:
            relocate = getattr(self.esp32, "relocate", None)
            self.esp32_online = bool(relocate and relocate())
        return self.esp32_online

    # ---- the main job ----
    def handle_command(self, raw):
        """Run one command end to end. Returns the list of (skill, ok, detail)."""
        cmd = ascii_text(raw, config.MAX_COMMAND_CHARS)
        if not cmd:
            return []
        print(f"\n>>> {cmd}")
        debug.emit("heard", raw=raw[:200], cmd=cmd, sanitized=raw.strip() != cmd)
        t_plan = time.time()
        self.set_state("THINKING")
        try:
            self.mcu.display_icon("thinking", config.ICON_SECONDS)
        except DeviceError:
            pass
        try:
            actions = validate_plan(self.planner(cmd))
        except PlanError as e:
            actions = validate_plan({"actions": [{"skill": "unsupported_request",
                                                  "args": {"reason": persona.PARSE_FAIL}}]})
            print(f"bad plan: {e}")
        except Exception as e:   # planner crashed or timed out: report, don't die
            debug.emit("stage", stage="planner", ok=False, detail=str(e)[:200])
            self.set_state(f"ERROR:planner {ascii_text(str(e), 60)}")
            self.reply(persona.PLANNER_GLITCH)
            self.set_state("IDLE")
            return [("planner", False, str(e))]
        print("plan:", json.dumps(actions))
        debug.emit("plan", actions=actions, secs=round(time.time() - t_plan, 2))

        results = self.runner.run(actions)
        failed = [(s, d) for s, ok, d in results if not ok]
        for s, ok, d in results:
            print(f"  {'ok ' if ok else 'ERR'} {s}: {d}")
        self.commands_done += 1
        if failed:
            skill, detail = failed[0]
            self.set_state(f"ERROR:{skill} {ascii_text(detail, 60)}")
        self.set_state("IDLE")
        return results

    def handle_announce(self, contact):
        """A message arrived from the web app: chime + "You have a new message from X!"."""
        print(f"\n*** new message from {contact}")
        debug.emit("announce", contact=contact)
        self.set_state("ANNOUNCING")
        try:
            self.runner.announce(contact)
        except (DeviceError, Exception) as e:
            print(f"  ERR announce: {e}")
        self.set_state("IDLE")

    def handle_imu(self, event):
        """Tipped over or picked up: instant line, no LLM."""
        self.reactions += 1
        print(f"\n*** {event}")
        debug.emit("imu_event", event=event)
        self.set_state(f"REACTING:{event}")
        try:
            print("  said", self.runner.imu_reaction(event))
        except (DeviceError, Exception) as e:
            print(f"  ERR imu reaction: {e}")
        self.set_state("IDLE")

    def handle_squeeze(self, count):
        """Someone squeezed her (the bulb in her body). Instant, no LLM: a smile and a
        line from persona.py. Later this is where push-to-talk starts."""
        self.squeezes += 1
        print(f"\n*** squeeze ({count} on the body)")
        self.set_state("SQUEEZED")
        results = self.runner.run([
            {"skill": "display_matrix", "args": {"text": "", "mode": "icon", "icon": "happy"}},
            {"skill": "chat", "args": {"text": persona.squeeze_line(self.squeezes)}},
        ])
        for s, ok, d in results:
            print(f"  {'ok ' if ok else 'ERR'} {s}: {d}")
        self.set_state("IDLE")
        return results


# ---------------------------------------------------------------- MQTT
class MqttLink:
    def __init__(self, name, on_command):
        import paho.mqtt.client as mqtt
        self.mqtt = mqtt
        self.topics = config.topics(name)
        self.on_command = on_command
        self.name = name
        self.connected = threading.Event()
        self.client = self._make_client()

    def _make_client(self):
        mqtt = self.mqtt
        client_id = f"betty-{self.name}-{uuid.uuid4().hex[:6]}"
        try:   # paho-mqtt 2.x
            c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id,
                            transport="websockets")
        except AttributeError:   # paho-mqtt 1.x
            c = mqtt.Client(client_id=client_id, transport="websockets")
        c.ws_set_options(path=config.BROKER_WS_PATH)
        c.reconnect_delay_set(min_delay=1, max_delay=30)
        c.will_set(self.topics["status"], json.dumps({"state": "OFFLINE", "name": self.name}),
                   retain=True)
        c.on_connect = self._on_connect
        c.on_disconnect = self._on_disconnect
        c.on_message = self._on_message
        return c

    def _on_disconnect(self, *a):
        self.connected.clear()
        print("MQTT disconnected, will retry")

    def _watchdog(self):
        """The public broker sometimes accepts the connection and then never answers;
        paho can wait on that forever. Rebuild the client if we're not connected."""
        down_since = None
        while True:
            time.sleep(10)
            if self.connected.is_set():
                down_since = None
                continue
            down_since = down_since or time.time()
            if time.time() - down_since >= 30:
                print("MQTT still not connected after 30 s; starting a fresh connection")
                old, self.client = self.client, self._make_client()
                try:
                    old.loop_stop()
                except Exception:
                    pass
                self.client.connect_async(config.BROKER_HOST, config.BROKER_PORT, config.KEEPALIVE_S)
                self.client.loop_start()
                down_since = time.time()

    def _on_connect(self, client, userdata, flags, rc, *props):
        print(f"MQTT connected ({rc}); subscribing to {self.topics['cmd']} only")
        client.subscribe(self.topics["cmd"], qos=0)   # ONLY the command topic
        self.connected.set()

    def _on_message(self, client, userdata, msg):
        if msg.retain:            # stale command left on the public broker: ignore
            print("ignoring retained command")
            return
        if msg.topic != self.topics["cmd"]:
            return
        self.on_command(msg.payload)

    def start(self):
        self.client.connect_async(config.BROKER_HOST, config.BROKER_PORT, config.KEEPALIVE_S)
        self.client.loop_start()
        threading.Thread(target=self._watchdog, daemon=True).start()

    def publish(self, topic, payload, retain=False):
        assert topic != self.topics["cmd"], "Betty must never publish to her own cmd topic"
        self.client.publish(topic, payload, qos=0, retain=retain)

    def stop(self):
        self.client.loop_stop()
        self.client.disconnect()


# ---------------------------------------------------------------- wiring
class Boot:
    """Startup progress for the web app / dashboard while Betty isn't up yet. Phase
    lengths are measured on the Uno Q (the LLM warm-up dominates: 120-145 s)."""
    PHASES = [("start", "Starting Python", 3), ("tts", "Loading her voice (Piper)", 6),
              ("llm_load", "Loading the language model", 6),
              ("warmup", "Warming up the LLM (reading her system prompt once)", 130),
              ("connect", "Connecting to MQTT and her ESP32 body", 6)]

    def __init__(self):
        self.t0 = time.time()
        self.phase, self.phase_t0 = "start", self.t0

    def set(self, phase):
        self.phase, self.phase_t0 = phase, time.time()
        print(f"boot: {phase}")

    def payload(self):
        now = time.time()
        names = [p[0] for p in self.PHASES]
        i = names.index(self.phase)
        total = sum(p[2] for p in self.PHASES)
        done = sum(p[2] for p in self.PHASES[:i])
        cur = self.PHASES[i][2]
        in_phase = now - self.phase_t0
        frac = (done + min(in_phase, cur * 0.97)) / total
        return {"phase": self.phase, "label": self.PHASES[i][1], "step": i + 1,
                "steps": len(self.PHASES), "elapsed_s": round(now - self.t0),
                "phase_elapsed_s": round(in_phase), "phase_expected_s": cur,
                "progress": round(frac, 3),
                "eta_s": max(0, round(total - done - in_phase)) if in_phase < cur
                else None}


def make_planner(kind, store=None, boot=None):
    """Exact walkie-talkie phrases ("send jakey a message", "say hi") are planned
    instantly by rules; everything else goes to the LLM (or the Stage 1 rules)."""
    if kind == "llm":
        from guard import guarded
        from llm_engine import LlmPlanner
        if boot:
            boot.set("llm_load")
        llm = LlmPlanner()              # loaded once, stays in RAM
        if boot:
            boot.set("warmup")
        llm.warmup()
        if store is not None:
            llm.set_contacts(store.contact_ids())
            store.on_change = lambda: llm.set_contacts(store.contact_ids())
        slow = guarded(llm, fallback=rule_parser.plan)
    else:
        slow = rule_parser.plan

    def plan(command):
        t0 = time.time()
        fast = rule_parser.quick(command, store.contacts()) if store is not None else None
        debug.emit("stage", stage="rule", ok=bool(fast), ms=round((time.time() - t0) * 1000, 1),
                   detail="instant rule matched" if fast else "no exact phrase: ask the LLM")
        if fast:
            print("plan: instant rule")
            return fast
        return slow(command)
    plan.inner = slow
    return plan, kind


def run(args):
    from tts import MockTts, Tts
    boot = Boot()
    store = MessageStore()
    commands = queue.Queue(maxsize=config.CMD_QUEUE_MAX)

    def on_web_message(contact):
        """The phone sent a message: Betty announces it (queued behind anything running)."""
        try:
            commands.put(("announce", contact), timeout=5)
        except queue.Full:
            print("queue full: announcement dropped")

    class Status:                 # the web app is up during the 2 min LLM warm-up
        betty = None

        def status_payload(self):
            if self.betty is None:
                return {"state": "BOOTING", "boot": boot.payload()}
            return self.betty.status_payload()

    def on_web_command(text):
        """A command sent straight to the board over Wi-Fi (dashboard / listen.py), for
        when the public broker is down. Same queue as MQTT commands."""
        try:
            commands.put_nowait(text)
            return True
        except queue.Full:
            return False

    from laptop_voice import LaptopVoice
    voice = LaptopVoice()        # voice/voice_server.py on the laptop registers itself here
    status = Status()
    import web
    web.start(store, status, on_web_message, on_command=on_web_command, voice=voice)

    mcu, esp32 = make_devices(args.mock_mcu, args.mock_esp32)
    boot.set("tts")
    voice.local = MockTts() if args.mock_tts else Tts()
    tts = voice                  # Kokoro on the laptop when it's registered, else Piper here
    planner, planner_name = make_planner(args.planner, store, boot)
    boot.set("connect")

    def enqueue(payload):
        try:
            commands.put_nowait(payload)
        except queue.Full:
            betty.reply(persona.QUEUE_FULL)

    if args.offline:
        link = None
        publish = lambda topic, payload, retain=False: print(f"[{topic}] {payload}")
    else:
        link = MqttLink(args.name, enqueue)
        publish = link.publish

    debug.setup(publish, args.name)
    debug.hook_devices(mcu, esp32, tts)
    betty = Betty(args.name, mcu, esp32, tts, planner, publish, planner_name, store=store)
    if link:
        link.start()
        link.connected.wait(timeout=15)
    betty.check_esp32()
    status.betty = betty
    betty.set_state("IDLE")
    try:
        mcu.display_icon("happy", config.ICON_SECONDS)
    except DeviceError:
        pass

    def worker():
        while True:
            payload = commands.get()
            try:
                if isinstance(payload, tuple) and payload[0] == "squeeze":
                    betty.handle_squeeze(payload[1])
                elif isinstance(payload, tuple) and payload[0] == "announce":
                    betty.handle_announce(payload[1])
                elif isinstance(payload, tuple) and payload[0] == "imu":
                    betty.handle_imu(payload[1])
                else:
                    betty.handle_command(payload)
            except Exception as e:   # never let one bad command kill Betty
                print(f"command crashed: {e!r}")
                betty.set_state(f"ERROR:{ascii_text(str(e), 60)}")
                betty.set_state("IDLE")

    def heartbeat():
        while True:
            time.sleep(config.HEARTBEAT_S)
            betty.check_esp32()
            betty.publish_status()

    def squeeze_watch():
        """Poll the body's squeeze counter. A rise while Betty is idle = a squeeze.
        (Squeezes while she's busy are ignored rather than queued up.)"""
        last = None
        while True:
            time.sleep(config.SQUEEZE_POLL_S)
            if not betty.esp32_online:
                last = None
                continue
            try:
                count = int(esp32.squeeze().get("count", 0))
            except DeviceError as e:
                if "HTTP 503" in str(e):      # no squeeze sensor fitted: check rarely
                    time.sleep(config.SQUEEZE_ABSENT_POLL_S)
                continue
            except (ValueError, TypeError):
                continue
            if last is not None and count > last and betty.state == "IDLE" and commands.empty():
                try:
                    commands.put_nowait(("squeeze", count))
                except queue.Full:
                    pass
            last = count          # also resyncs after the ESP32 reboots (count drops)

    def imu_watch():
        """Poll the body's IMU event counters; a rise while she's idle = a reaction.
        (Events while she's busy, e.g. recording, are skipped, not queued.)"""
        last = None
        while True:
            time.sleep(config.IMU_EVENT_POLL_S)
            if not betty.esp32_online:
                last = None
                continue
            try:
                d = esp32.imu_events()
                now = (int(d.get("tipped", 0)), int(d.get("picked_up", 0)))
            except DeviceError as e:
                if "HTTP 404" in str(e) or "HTTP 503" in str(e):   # old firmware / no IMU
                    time.sleep(30)
                continue
            except (ValueError, TypeError):
                continue
            idle = betty.state == "IDLE" and commands.empty()
            if last is not None and idle:
                event = "tipped" if now[0] > last[0] else "picked_up" if now[1] > last[1] else None
                if event:
                    try:
                        commands.put_nowait(("imu", event))
                    except queue.Full:
                        pass
            last = now            # also resyncs after the ESP32 reboots

    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=heartbeat, daemon=True).start()
    threading.Thread(target=squeeze_watch, daemon=True).start()
    threading.Thread(target=imu_watch, daemon=True).start()
    print(f"Betty is up. Commands on {betty.topics['cmd']}, replies on {betty.topics['reply']}")

    if args.offline:
        while True:
            try:
                line = input("cmd> ")
            except EOFError:
                break
            betty.handle_command(line)   # synchronous, so the prompt waits for Betty
        return
    if App is not None:
        App.run(user_loop=lambda: time.sleep(1))
    else:
        while True:
            time.sleep(1)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Betty, the unicorn plushie (hat node)")
    p.add_argument("--name", default=config.NAME, help="first name used in MQTT topics")
    p.add_argument("--mock-mcu", action="store_true", help="fake LED matrix / status LEDs")
    p.add_argument("--mock-esp32", action="store_true", help="fake speaker and IMU")
    p.add_argument("--mock-tts", action="store_true", help="beep instead of speech")
    p.add_argument("--planner", choices=("rules", "llm"), default=config.PLANNER)
    p.add_argument("--offline", action="store_true", help="read commands from stdin, no MQTT")
    a = p.parse_args(argv)
    a.name = ascii_text(a.name, 32).replace("/", "").replace("#", "").replace("+", "") or "jake"
    return a


if __name__ == "__main__":
    run(parse_args())
