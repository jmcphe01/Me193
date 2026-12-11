"""Betty's skills: the only things she can do. A plan is

    {"actions": [{"skill": "display_matrix", "args": {...}}, ...]}

`validate_plan` cleans a plan from any planner (rules or LLM). `SkillRunner` runs it.
"""
import io
import math
import random
import time
import wave

import config
import debug
import persona
from devices import ICONS, DeviceError
from sanitize import ascii_text
from tts import TtsUnavailable

SKILLS = ("display_matrix", "speak_audio", "read_imu", "mqtt_reply", "chat",
          "unsupported_request",
          # walkie-talkie
          "record_message", "play_new", "play_last", "play_tune")
PERSON_SKILLS = ("record_message", "play_last")
ICON_ALIASES = {"grumpy": "sad", "frown": "sad", "sassy": "neutral", "smile": "happy",
                "think": "thinking"}


def _wav_seconds(wav):
    try:
        with wave.open(io.BytesIO(wav)) as w:
            return w.getnframes() / float(w.getframerate())
    except (wave.Error, EOFError, ZeroDivisionError):
        return 1.0


class PlanError(Exception):
    pass


def validate_plan(plan):
    """Return a cleaned list of actions, or raise PlanError. Never trusts its input."""
    if not isinstance(plan, dict) or not isinstance(plan.get("actions"), list):
        raise PlanError("plan must be {'actions': [...]}")
    actions = plan["actions"]
    if not actions:
        raise PlanError("plan has no actions")
    if len(actions) > config.MAX_ACTIONS:
        raise PlanError(f"plan has more than {config.MAX_ACTIONS} actions")
    out = []
    for a in actions:
        if not isinstance(a, dict) or a.get("skill") not in SKILLS:
            raise PlanError(f"unknown skill: {a.get('skill') if isinstance(a, dict) else a!r}")
        skill, args = a["skill"], a.get("args") or {}
        if not isinstance(args, dict):
            raise PlanError(f"{skill}: args must be an object")
        if skill == "display_matrix":
            mode = args.get("mode", "scroll")
            icon = ICON_ALIASES.get(args.get("icon", "none"), args.get("icon", "none"))
            if mode not in ("scroll", "icon") or icon not in ICONS:
                raise PlanError(f"display_matrix: bad mode/icon {mode}/{icon}")
            text = ascii_text(args.get("text", ""), config.MAX_MATRIX_CHARS)
            if mode == "scroll" and not text:
                raise PlanError("display_matrix: nothing to scroll")
            args = {"text": text, "mode": mode, "icon": icon}
        elif skill == "speak_audio":
            args = {"text": ascii_text(args.get("text", ""), config.MAX_SPEECH_CHARS)}
            if not args["text"]:
                raise PlanError("speak_audio: empty text")
        elif skill == "chat":
            args = {"text": ascii_text(args.get("text", ""), config.MAX_SPEECH_CHARS)}
            if not args["text"]:
                raise PlanError("chat: empty text")
        elif skill == "mqtt_reply":
            args = {"message": ascii_text(args.get("message", ""), config.MAX_REPLY_CHARS)}
            if not args["message"]:
                raise PlanError("mqtt_reply: empty message")
        elif skill in PERSON_SKILLS:
            person = ascii_text(args.get("person", ""), 16).lower().strip()
            if not person:
                raise PlanError(f"{skill}: who?")
            args = {"person": person}
        elif skill in ("play_new", "play_tune"):
            args = {}
        elif skill == "unsupported_request":
            args = {"reason": ascii_text(args.get("reason", ""), config.MAX_REPLY_CHARS)
                    or "That is outside what I can do."}
        else:   # read_imu
            args = {}
        out.append({"skill": skill, "args": args})
    return out


class SkillRunner:
    """Runs validated actions. `publish(text)` sends to the reply topic;
    `on_state(state)` reports EXECUTING:<skill> etc."""

    def __init__(self, mcu, esp32, tts, publish, on_state=lambda s: None, store=None):
        self.mcu, self.esp32, self.tts = mcu, esp32, tts
        self.publish, self.on_state = publish, on_state
        self.store = store                     # messages.MessageStore (walkie-talkie)
        self.sleep = time.sleep                # tests swap this out

    def run(self, actions):
        """Run every action in order. Returns a list of (skill, ok, detail).
        One failing action is reported but doesn't stop the rest."""
        results = []
        for a in actions:
            self.on_state(f"EXECUTING:{a['skill']}")
            debug.emit("skill", phase="start", skill=a["skill"], args=a["args"])
            t0 = time.time()
            try:
                detail = getattr(self, a["skill"])(**a["args"])
                results.append((a["skill"], True, detail))
            except (DeviceError, TtsUnavailable) as e:
                detail = str(e)
                results.append((a["skill"], False, detail))
            debug.emit("skill", phase="done", skill=a["skill"], ok=results[-1][1],
                       detail=str(detail)[:160], secs=round(time.time() - t0, 2))
        return results

    # ---- the skills ----
    def display_matrix(self, text, mode, icon):
        if mode == "icon":
            self.mcu.display_icon(icon, config.ICON_SECONDS)
            return f"icon {icon}"
        self.mcu.display_text(text, config.MATRIX_SCROLL_LOOPS)
        return f"scrolled {text!r}"

    def speak_audio(self, text, wait=False):
        wav = self.tts.synthesize(text)
        self.play(wav, wait=wait, mouth=True)
        return f"said {text!r}"

    # ---- audio helpers ----
    def play(self, wav, wait=True, mouth=True):
        """Play a WAV on the body. wait=True blocks until it has finished (needed before
        recording, so her mic doesn't hear her own voice)."""
        secs = _wav_seconds(wav)
        self.esp32.play_wav(wav)
        if mouth:
            try:                               # move the mouth while she speaks
                self.mcu.display_icon("talking", max(1, math.ceil(secs)))
            except DeviceError:
                pass
        if wait:
            self.sleep(secs + 0.3)

    def say(self, text, wait=True):
        """Speak a line (and publish it), optionally waiting until it's done."""
        self.publish(text)
        try:
            self.play(self.tts.synthesize(text), wait=wait)
        except TtsUnavailable as e:
            print(f"tts: {e}")

    def jingle(self, name):
        try:
            self.esp32.jingle(name)
            self.esp32.wait_quiet()
        except DeviceError as e:
            print(f"jingle {name}: {e}")

    def face(self, icon, seconds=config.ICON_SECONDS):
        try:
            self.mcu.display_icon(icon, seconds)
        except DeviceError:
            pass

    def _name(self, person):
        return self.store.display_name(person) if self.store else person.title()

    def _known(self, person):
        return self.store is not None and self.store.contact(person) is not None

    def _who(self):
        names = [c["name"] for c in self.store.contacts()] if self.store else []
        return persona.who_line(names)

    # ---- walkie-talkie skills ----
    def record_message(self, person):
        """"Starting recording now!" + jingle, up to 30 s on her mic, jingle + "Nice!"."""
        if not self._known(person):
            self.say(self._who())
            return f"unknown contact {person!r}"
        name = self._name(person)
        self.say(persona.RECORD_START)
        self.jingle("start")
        self.face("neutral", 30)
        self.on_state(f"RECORDING:{person}")
        wav, peak = self.esp32.record()
        self.on_state("EXECUTING:record_message")
        if peak < config.MIN_MESSAGE_PEAK or _wav_seconds(wav) < 0.5:
            self.face("confused")
            self.say(persona.RECORD_EMPTY)
            return f"nothing heard (peak {peak})"
        msg = self.store.add(person, "to", wav)
        debug.emit("recorded", id=msg.get("id"), person=person, seconds=msg.get("seconds"), peak=peak)
        self.jingle("done")
        self.face("happy")
        self.say(persona.RECORD_DONE.format(name=name))
        return f"recorded {_wav_seconds(wav):.1f}s for {person}"

    def play_new(self):
        """Every message the kid hasn't heard yet, oldest first."""
        new = self.store.unheard_for_kid() if self.store else []
        if not new:
            self.say(persona.NO_NEW)
            return "no new messages"
        for m in new:
            self.say(persona.MESSAGE_FROM.format(name=self._name(m["contact"])))
            self.play(self.store.wav(m["id"]))
            self.store.mark_heard(m["id"])
        self.say(persona.THATS_ALL if len(new) > 1 else persona.THATS_IT)
        return f"played {len(new)} new"

    def play_last(self, person):
        if not self._known(person):
            self.say(self._who())
            return f"unknown contact {person!r}"
        name = self._name(person)
        m = self.store.last_from(person)
        if not m:
            self.say(persona.NONE_FROM.format(name=name))
            return f"no messages from {person}"
        self.say(persona.LAST_FROM.format(name=name))
        self.play(self.store.wav(m["id"]))
        self.store.mark_heard(m["id"])
        return f"played last from {person}"

    def play_tune(self):
        self.face("happy", 12)
        self.jingle("tune")
        return "played a tune"

    # ---- not planner skills: Betty does these on her own (main.py) ----
    def announce(self, person):
        """A message arrived from the web app: chime + say so. Not played yet."""
        self.face("happy", 6)
        self.jingle("message")
        self.say(persona.NEW_MESSAGE.format(name=self._name(person)))

    def imu_reaction(self, event):
        self.face("happy", 3)
        line = random.choice(persona.TIPPED if event == "tipped" else persona.PICKED_UP)
        self.say(line, wait=False)
        return line

    def read_imu(self):
        try:
            d = self.esp32.imu()
        except DeviceError:
            self.publish(persona.BODY_SILENT)
            raise
        deg = {k: int(round(float(d[k]))) + 0 for k in ("yaw", "pitch", "roll")}   # no "-0"
        msg = (f"Yaw {deg['yaw']}, pitch {deg['pitch']}, roll {deg['roll']} degrees. "
               f"I'm {d['orientation'].replace('_', ' ')}. {_imu_quip(d['orientation'])}")
        self.publish(msg)
        return msg

    def mqtt_reply(self, message):
        self.publish(message)
        return message

    def chat(self, text):
        """Talking back: the same words go to the reply topic (text chat) and the
        speaker. The text goes out first, so a dead speaker still leaves an answer."""
        self.publish(text)
        self.speak_audio(text)
        return f"chatted {text!r}"

    def unsupported_request(self, reason):
        self.publish(f"unsupported_request: {reason}")
        errors = []
        for step in (lambda: self.mcu.display_icon("confused", config.ICON_SECONDS),
                     lambda: self.esp32.play_wav(self.tts.synthesize(reason))):
            try:
                step()
            except (DeviceError, TtsUnavailable) as e:
                errors.append(str(e))
        return reason + (f" (partial: {'; '.join(errors)})" if errors else "")


def _imu_quip(orientation):
    return persona.IMU_QUIPS.get(orientation, "")
