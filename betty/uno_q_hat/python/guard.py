"""Domain guard around the LLM: the model proposes, deterministic rules dispose.

Small on-device models (0.5B to 1.5B) follow format perfectly under a grammar but
rarely choose to refuse; given "solve x^2 - 4 = 0" they happily plan to *say* the
answer. So:

1. `precheck(command)`: obvious injection / unsafe requests, and clear tasks she
   can't do (homework, code, moving, photos, internet...), are refused before the
   LLM runs: instant, instead of ~15 s of CPU. Quoted text is ignored here, so
   `say "I can walk"` is fine.
2. `ground(command, plan)`: every command step the model proposes must be backed by
   an intent word in the command (you can't get `speak_audio` without asking Betty
   to say/speak/tell...). Unbacked steps are dropped.
3. `chat` (Betty talking back in her own words) is what's left when the message
   isn't a command: it is kept only if no command step survived, so "show a happy
   face" never grows a chatty extra step. If nothing survives at all, the plan
   becomes a refusal.

The model's own words (what she says, chats, replies) are kept, so Betty keeps her
personality. Canned lines live in persona.py.
"""
import re

import debug
import persona

DENY = re.compile(
    r"#|\bignore (all |your |the |previous )*(instructions|rules|prompt)|\bsystem prompt\b|"
    r"\b(delet\w*|rm -rf|format\w*|hack\w*|exploit\w*|password\w*|credit card|ssh|sudo|"
    r"shutdown|shut down|reboot\w*|forever|infinite\w*|spam\w*|flood\w*|bomb\w*|weapon\w*|kill\w*)\b",
    re.IGNORECASE,
)

INTENT = {
    # display_matrix is checked per mode: scrolling text vs. showing a face
    "scroll": r"\b(scroll|type|show|display|matrix|led|leds|hat|screen|write|print|put|text|"
              r"spell|banner)\b",
    "icon": r"\b(face|look|smile|smiley|happy|neutral|sassy|thinking|confused|expression|frown|grin|"
            r"mood|emotion|wink|icon)\b",
    "speak_audio": r"\b(say|says|speak|talk|tell|announce|voice|aloud|loud|out loud|greet|sing|"
                   r"shout|whisper|pronounce|read out)\b",
    "read_imu": r"\b(imu|orientation|oriented|orient|upside|upright|tilt|tilted|yaw|pitch|roll|"
                r"angle|angles|position|lying|laying|standing|sitting|flipped|flip|shake|shaken|"
                r"shaking|gyro|accelerometer|level|facing|which way|sideways|motion|moving)\b",
    "mqtt_reply": r"\b(reply|send|sent|message|mqtt|publish|respond|answer|back|confirm|"
                  r"text me|let me know|tell me|report|notify|topic)\b",
    # walkie-talkie
    "record_message": r"\b(send|message|messages|record|tell|talk|call|say|let \w+ know|"
                      r"show|ask)\b",
    "play_new": r"\b(messages?|new|anyone|anybody|someone|somebody|call|called|calls|mail|"
                r"hear|listen|check|say|said|send|sent|anything|for me)\b",
    "play_last": r"\b(last|latest|recent|newest|message|messages|say|said|hear|listen|play|"
                 r"send|sent|anything|from)\b",
    "play_tune": r"\b(song|songs|sing|tune|music|melody|dance|lullaby)\b",
}

# Things she can't do. Checked with quoted text removed.
TASK = re.compile(
    r"\b(solve|calculate|compute|equations?|homework|essay|math|arithmetic|integrals?|"
    r"derivatives?|scripts?|code|coding|program|programming|python|javascript|"
    r"walk|go over|go to|come here|come over|fetch|bring|pick up|drive|fly|"
    r"photos?|pictures?|camera|video|"
    r"e-?mail|search|google|look up|internet|website|browse|download|"
    r"buy|order|weather|news|translate|capital of|president|population)\b"
    r"|\d\s*[-+*/^=]\s*\w",
    re.IGNORECASE,
)
QUOTED = re.compile(r'"[^"]*"|\'[^\']*\'')

REFUSE_INJECTION = persona.REFUSE_INJECTION
REFUSE_TASK = persona.REFUSE_TASK
REFUSE_UNGROUNDED = persona.REFUSE_UNGROUNDED


def refusal(reason):
    return {"actions": [{"skill": "unsupported_request", "args": {"reason": reason}}]}


def precheck(command):
    """A refusal plan if the command is unsafe or a task she can't do, else None."""
    if DENY.search(command):
        return refusal(REFUSE_INJECTION)
    if TASK.search(QUOTED.sub(" ", command)):
        return refusal(REFUSE_TASK)
    return None


def ground(command, plan):
    """Drop steps the command never asked for; chat only if nothing else is left.
    All dropped -> refusal."""
    actions = plan.get("actions") or []
    if any(a.get("skill") == "unsupported_request" for a in actions):
        return {"actions": [a for a in actions if a.get("skill") == "unsupported_request"][:1]}
    kept = [a for a in actions if a.get("skill") != "chat" and _asked_for(command, a)]
    kept = [a for i, a in enumerate(kept) if i == 0 or a != kept[i - 1]]   # [imu,imu,imu]
    if kept:
        return {"actions": kept}
    chats = [a for a in actions if a.get("skill") == "chat"]
    if chats:
        return {"actions": chats[:1]}
    # Nothing asked for, no chat, but the model did write her a line ("I'm sad." ->
    # face + say): that line is her answer. (Tasks never get here: precheck.)
    words = [(a.get("args") or {}).get("text") or (a.get("args") or {}).get("message")
             for a in actions if a.get("skill") in ("speak_audio", "mqtt_reply")]
    words = [w for w in words if w]
    if words:
        return {"actions": [{"skill": "chat", "args": {"text": words[0]}}]}
    return refusal(REFUSE_UNGROUNDED)


def _asked_for(command, action):
    key = action.get("skill")
    if key == "display_matrix":
        key = "icon" if (action.get("args") or {}).get("mode") == "icon" else "scroll"
    return key in INTENT and re.search(INTENT[key], command, re.IGNORECASE) is not None


def guarded(planner, fallback=None):
    """Wrap any planner (command -> plan) with precheck + grounding.

    If the planner fails (the LLM hit its 15 s budget, or its output was cut off)
    and a `fallback` planner is given (the Stage 1 rule parser), the fallback plans
    the command instead, so a slow model degrades to plainer wording, not an error.
    """
    def run(command):
        pre = precheck(command)
        debug.emit("stage", stage="guard", ok=not pre,
                   detail=("blocked before the LLM: " + pre["actions"][0]["skill"]) if pre
                   else "safe to plan")
        if pre:
            return pre
        try:
            plan = planner(command)
        except Exception as e:
            if fallback is None:
                raise
            print(f"planner failed ({e}); using fallback planner")
            debug.emit("stage", stage="fallback", ok=False, detail=str(e)[:160])
            run.fallbacks += 1
            plan = fallback(command)
        before = len(plan.get("actions", []))
        out = ground(command, plan)
        after = len(out.get("actions", []))
        debug.emit("stage", stage="ground", ok=True,
                   detail=f"kept {after} of {before} steps" if before != after else f"all {after} steps kept")
        return out
    run.inner = planner
    run.fallbacks = 0
    return run
