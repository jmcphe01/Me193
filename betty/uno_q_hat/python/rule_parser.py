"""Stage 1 planner: deterministic rules, no LLM. Same output as the LLM planner:
{"actions": [...]}. Example:

  Type "Hi" on the LED matrix and then send back on MQTT on topic jake message "I am done"
  -> display_matrix("Hi") then mqtt_reply("I am done")

Quoted text is protected before the command is split into steps, so a quote may
contain "and then" without breaking anything.
"""
import re

import persona

from devices import ICONS

_QUOTE = re.compile(r'"([^"]*)"|\'([^\']*)\'')
_SPLIT = re.compile(
    r"\s*(?:,?\s*\band then\b|,?\s*\bthen\b|;|\.\s+|(?:,\s*(?:\band\s+)?|\s+\band\s+)(?=(?:send|say|speak|"
    r"show|display|type|scroll|write|tell|reply|publish|read|report|what|how|make|put|"
    r"look|give)\b))\s*",
    re.IGNORECASE,
)

CHATTY = re.compile(
    r"\?$|^(are|do|did|can|could|will|would|what|who|why|how|where|when|is|i'm|im|i am|"
    r"i feel|i want|hi|hello|hey|good (morning|night)|let's|lets|tell me about|you)\b",
    re.IGNORECASE,
)

DISPLAY_WORDS = r"\b(matrix|led|leds|display|screen|scroll|type|write|show|put)\b"
REPLY_WORDS = r"\b(mqtt|send|reply|publish|message|respond|tell me|text me)\b"
SPEAK_WORDS = r"\b(say|speak|talk|announce|out loud|aloud|voice)\b"
IMU_WORDS = (r"\b(imu|orientation|oriented|upside|upright|tilt|tilted|yaw|pitch|roll|"
             r"lying|shaken|shake|which way|how are you sitting|position|angle)\b")
FACE_WORDS = {"happy": "happy", "smile": "happy", "sad": "sad", "frown": "sad", "grumpy": "sad",
              "neutral": "neutral", "thinking": "thinking", "confused": "confused"}


def _protect(cmd):
    quotes = []

    def sub(m):
        quotes.append(m.group(1) if m.group(1) is not None else m.group(2))
        return f"\x00{len(quotes) - 1}\x00"

    return _QUOTE.sub(sub, cmd), quotes


def _quoted(clause, quotes):
    m = re.search(r"\x00(\d+)\x00", clause)
    return quotes[int(m.group(1))] if m else None


def _plan_clause(clause, quotes):
    low = re.sub(r"\x00\d+\x00", " ", clause).lower()
    text = _quoted(clause, quotes)

    if re.search(SPEAK_WORDS, low):
        spoken = text or re.sub(SPEAK_WORDS, "", low).strip(" :,")
        if spoken:
            return {"skill": "speak_audio", "args": {"text": spoken}}

    if re.search(IMU_WORDS, low):
        return {"skill": "read_imu", "args": {}}

    if re.search(DISPLAY_WORDS, low) or "face" in low:
        for word, icon in FACE_WORDS.items():
            if word in low and (text is None or "face" in low):
                return {"skill": "display_matrix",
                        "args": {"text": "", "mode": "icon", "icon": icon}}
        if text:
            return {"skill": "display_matrix",
                    "args": {"text": text, "mode": "scroll", "icon": "none"}}

    if re.search(REPLY_WORDS, low) and text:
        return {"skill": "mqtt_reply", "args": {"message": text}}

    return None


def plan(command):
    protected, quotes = _protect(command.strip())
    clauses = [c for c in _SPLIT.split(protected) if c and c.strip(" .,")]
    actions = []
    for clause in clauses:
        a = _plan_clause(clause, quotes)
        if a is None:
            from guard import QUOTED, TASK     # (guard never imports this module)
            if TASK.search(QUOTED.sub(" ", command)):
                return {"actions": [{"skill": "unsupported_request",
                                     "args": {"reason": persona.REFUSE_TASK}}]}
            if not actions and CHATTY.search(command.strip()):
                # someone talking to her, not a command: a stand-in answer (the LLM
                # writes real ones; this only runs when it timed out or is off)
                return {"actions": [{"skill": "chat", "args": {"text": persona.FALLBACK_CHAT}}]}
            return {"actions": [{"skill": "unsupported_request",
                                 "args": {"reason": persona.REFUSE_UNGROUNDED}}]}
        actions.append(a)
    if not actions:
        return {"actions": [{"skill": "unsupported_request",
                             "args": {"reason": persona.EMPTY_COMMAND}}]}
    return {"actions": actions}


assert set(FACE_WORDS.values()) <= set(ICONS)


# ---------------------------------------------------------------- walkie-talkie fast path
# Exact phrases run instantly (no LLM): a kid waiting 8 s after "send jakey a message"
# feels broken. Anything these don't match goes to the LLM.
import difflib

FAMILY_ALIASES = {
    "mommy": ["mom", "mommy", "mama", "mum", "mummy", "momma", "mother"],
    "daddy": ["dad", "daddy", "papa", "dada", "father"],
    "grandma": ["grandma", "granny", "nana", "grandmother"],
    "grandpa": ["grandpa", "grandad", "granddad", "papa", "grandfather"],
}
_NOISE = re.compile(r"[,.!?]+|\bplease\b|\bbetty\b", re.IGNORECASE)
_LEAD = re.compile(r"^(hey|hi|ok|okay|um|uh|so)\s+")
GREETING = re.compile(r"^(say )?(hi|hello|hey|hiya|howdy|good morning|good afternoon)( there)?$")
LAST_MSG = re.compile(r"\b(last|latest|newest|most recent|recent)\b.*\bmessages?\b")
NEW_MSGS = re.compile(r"\b(any|new|check|got|have i got|do i have)\b.*\bmessages?\b"
                      r"|\b(play|hear|listen to)\b( to)? (my|the|our)?\s*(new )?messages\b"
                      r"|^(my )?messages$")
RECORD = re.compile(r"\b(send|record|leave|make)\b.*\bmessage\b|\bmessage (to )?\w+"
                    r"|\b(tell|talk to|call)\b")
TUNE = re.compile(r"\b(play|sing|hear)\b.*\b(song|tune|music|melody)\b|^sing( me)?( a song)?$")


def _clean(command):
    t = _NOISE.sub(" ", command.lower())
    return re.sub(r"\s+", " ", t).strip()


def match_contact(text, contacts):
    """The contact a phrase names, tolerating speech-to-text spellings ("jaky",
    "mom" for Mommy). `contacts` = [{"id", "name"}]. Returns an id or None."""
    words = re.findall(r"[a-z]+", text.lower())
    grams = words + [" ".join(p) for p in zip(words, words[1:])]
    best, best_score = None, 0.0
    for c in contacts:
        names = {c["id"], c["name"].lower()} | set(FAMILY_ALIASES.get(c["id"], []))
        for n in names:
            for g in grams:
                if g == n:
                    score = 1.0
                elif len(g) >= 4:                # fuzzy only for real words, not "key"
                    score = difflib.SequenceMatcher(None, g, n).ratio()
                else:
                    continue
                if score > best_score:
                    best, best_score = c["id"], score
    return best if best_score >= 0.72 else None


def _act(skill, **args):
    return {"actions": [{"skill": skill, "args": args}]}


def quick(command, contacts):
    """A plan for an exact walkie-talkie phrase, or None (then the LLM plans it)."""
    t = _clean(command)
    if not t:
        return None
    if GREETING.match(t):
        return _act("chat", text=persona.greeting())
    t = _LEAD.sub("", t)
    who = match_contact(t, contacts)
    if LAST_MSG.search(t):
        return _act("play_last", person=who) if who else None
    if NEW_MSGS.search(t):
        return _act("play_new")
    if TUNE.search(t):
        return _act("play_tune")
    if RECORD.search(t):
        if who:
            return _act("record_message", person=who)
        if re.search(r"\b(send|record|leave)\b.*\bmessage\b", t):
            return _act("chat", text=persona.who_line([c["name"] for c in contacts]))
    return None
