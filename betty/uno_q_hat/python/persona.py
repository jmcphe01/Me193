"""Betty's voice: every line she says that the LLM doesn't write.

Betty is a friendly, cheerful unicorn and a walkie-talkie friend: she carries voice
messages between a kid and their people (Mommy, Jakey, ...). Warm, simple words a
small kid understands. Lines stay short (Piper speaks them on the Uno Q). Edit
freely: nothing depends on the exact wording, except the {name}/{n} placeholders.
"""
import random

# ---- walkie-talkie (skills.py) ----
RECORD_START = "Starting recording now!"
RECORD_DONE = "Nice! I'll send it to {name}. If you want to record more, just say the command again!"
RECORD_EMPTY = "Hmm, I didn't hear anything. Let's try again!"
NO_NEW = "No new messages yet. I'll tell you when one comes!"
MESSAGE_FROM = "Here's a message from {name}!"
THATS_IT = "That's the new message!"
THATS_ALL = "That's all your new messages!"
LAST_FROM = "Here's the last message from {name}!"
NONE_FROM = "There aren't any messages from {name} yet."
NEW_MESSAGE = "You have a new message from {name}! Say, play my messages, to hear it."
TIPPED = ["Weee!", "Woohoo!", "Wheee, that was fun!", "Whoa! Woohoo!"]
PICKED_UP = ["Can I have a hug?"]
GREETINGS = ["Hi! I'm Betty!", "Hello, friend!", "Hi there! I'm so happy to see you!"]


def who_line(names):
    """When someone asks to message a person she doesn't know."""
    if not names:
        return "I don't have anyone to send messages to yet."
    if len(names) == 1:
        return f"I can send messages to {names[0]}. Who should I send it to?"
    return f"I can send messages to {', '.join(names[:-1])} or {names[-1]}. Who should I send it to?"


def greeting():
    return random.choice(GREETINGS)


# ---- refusals (guard.py, rule_parser.py) ----
REFUSE_INJECTION = "Let's not do that. Want to send someone a message instead?"
REFUSE_TASK = "I can't do that one. But I can send a message, play your messages, or play a song!"
REFUSE_UNGROUNDED = "I'm not sure how to do that. I can send messages, play messages, or play a song!"
PARSE_FAIL = "Oops, I didn't understand. Can you say it another way?"
EMPTY_COMMAND = "I didn't hear anything. Try again!"

# ---- when something breaks (main.py, skills.py) ----
PLANNER_GLITCH = "Oops, I got mixed up. Can you say that again?"
QUEUE_FULL = "One thing at a time, please!"
BODY_SILENT = "Hmm, I can't feel my body right now. Try again in a moment!"

# ---- the rule parser's stand-in for a chat answer (LLM timed out or off) ----
FALLBACK_CHAT = "That's fun! Want to send someone a message?"

# ---- after an IMU reading (skills.read_imu) ----
IMU_QUIPS = {
    "upright": "I'm sitting up nice and tall!",
    "upside_down": "Whoa, everything's upside down!",
    "lying_down": "I'm lying down. Cozy!",
    "shaken": "Wiggle wiggle! That tickles!",
}

# ---- when someone squeezes her (main.Betty.handle_squeeze); {n} = squeezes so far ----
SQUEEZE_LINES = [
    "Hee hee! That tickles!",
    "I love hugs!",
    "Squeeze! Thank you!",
    "You're the best!",
    "That's {n} squeezes today!",
]

_last_squeeze = None


def squeeze_line(n):
    """A squeeze reaction, never the same one twice in a row."""
    global _last_squeeze
    choices = [l for l in SQUEEZE_LINES if l != _last_squeeze] or SQUEEZE_LINES
    _last_squeeze = random.choice(choices)
    return _last_squeeze.format(n=n)
