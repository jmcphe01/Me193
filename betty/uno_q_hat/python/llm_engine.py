"""Stage 3 planner: a local GGUF model (llama.cpp) constrained by a GBNF grammar.

The model writes a COMPACT JSON plan, one small array per step:

    [["scroll","Hi"],["reply","I am done"]]      or      [["chat","Some days more than others."]]

and `to_plan()` expands it into Betty's full plan format
({"actions": [{"skill": ..., "args": {...}}]}), which skills.validate_plan checks
again. Why compact: on the Uno Q's Cortex-A53 cores a 1B model generates ~2.5
tokens/s and reads prompts at ~6 tokens/s, so the verbose JSON (~50 tokens per
step) alone blew the 15 s budget. This format is ~4x fewer tokens. The grammar
still makes anything except Betty's skills structurally impossible: text has no
quotes or backslashes and is length capped, and a refusal is always the whole
plan, so a half-allowed request never half-runs.

Constraints (CLAUDE.md): runs on the Uno Q only, model loaded ONCE and kept,
n_ctx = 1024, 15 s budget per command (40 s for a chat answer, user-approved).
"""
import json
import re
import time
from pathlib import Path

import config
import debug


# ---------------------------------------------------------------- grammar
def _str(n):
    return f'"\\"" char{{1,{n}}} "\\""'


def make_grammar(contacts=("mommy", "jakey")):
    """The grammar, with the current contacts as the only names "send"/"playlast" can
    take. Rebuilt (instantly, no re-warm) when the web app edits contacts: the names
    are NOT in the prompt, so the cached prompt stays valid."""
    names = " | ".join('"\\"' + c + '\\""' for c in contacts) or '"\\"nobody\\""'
    return rf'''
root     ::= "[" ( refuse | plan ) "]"
plan     ::= step ( "," step ){{0,{config.MAX_ACTIONS - 1}}}
step     ::= send | playnew | playlast | song | chat | scroll | face | say | imu | reply
send     ::= "[\"send\"," person "]"
playnew  ::= "[\"playnew\"]"
playlast ::= "[\"playlast\"," person "]"
song     ::= "[\"song\"]"
person   ::= {names}
scroll   ::= "[\"scroll\"," text64 "]"
face     ::= "[\"face\",\"" ( "happy" | "sad" | "neutral" | "thinking" | "confused" ) "\"]"
say      ::= "[\"say\"," text160 "]"
imu      ::= "[\"imu\"]"
reply    ::= "[\"reply\"," text200 "]"
chat     ::= "[\"chat\"," textchat "]"
refuse   ::= "[\"refuse\"," text200 "]"
text64   ::= {_str(config.MAX_MATRIX_CHARS)}
text160  ::= {_str(config.MAX_SPEECH_CHARS)}
textchat ::= {_str(config.MAX_CHAT_CHARS)}
text200  ::= {_str(config.MAX_REPLY_CHARS)}
char     ::= [ !#-\[\]-~]
'''


GRAMMAR = make_grammar()


def to_plan(steps):
    """Compact steps -> Betty's full plan dict (validated later by skills.py)."""
    actions = []
    for st in steps:
        kind, arg = st[0], (st[1] if len(st) > 1 else "")
        if kind == "scroll":
            actions.append({"skill": "display_matrix",
                            "args": {"text": arg, "mode": "scroll", "icon": "none"}})
        elif kind == "face":
            actions.append({"skill": "display_matrix",
                            "args": {"text": "", "mode": "icon", "icon": arg}})
        elif kind == "say":
            actions.append({"skill": "speak_audio", "args": {"text": arg}})
        elif kind == "imu":
            actions.append({"skill": "read_imu", "args": {}})
        elif kind == "reply":
            actions.append({"skill": "mqtt_reply", "args": {"message": arg}})
        elif kind == "chat":
            actions.append({"skill": "chat", "args": {"text": arg}})
        elif kind == "send":
            actions.append({"skill": "record_message", "args": {"person": arg}})
        elif kind == "playnew":
            actions.append({"skill": "play_new", "args": {}})
        elif kind == "playlast":
            actions.append({"skill": "play_last", "args": {"person": arg}})
        elif kind == "song":
            actions.append({"skill": "play_tune", "args": {}})
        elif kind == "refuse":
            actions.append({"skill": "unsupported_request", "args": {"reason": arg}})
        else:
            actions.append({"skill": str(kind), "args": {}})   # validate_plan rejects it
    return {"actions": actions}


# ---------------------------------------------------------------- prompt
# Short on purpose: the Uno Q reads prompts at ~6 tokens/s. Cached once at boot.
SYSTEM_PROMPT = """You are Betty, a friendly unicorn plushie and a walkie-talkie friend for a kid. You carry voice messages between the kid and their family. You are cheerful, kind and simple. Turn what the kid says into a JSON list of steps:
["send","name"] record a voice message for that person
["playnew"] play new messages, check for messages
["playlast","name"] play the last message from that person
["song"] play a song
["chat","text"] answer someone talking to you, in your own words
["scroll","text"] scroll text on your LED mouth
["face","happy|sad|neutral|thinking|confused"] make your mouth that face
["say","text"] say exactly this out loud
["imu"] report your orientation, tilt, yaw, pitch, roll
["reply","text"] send an MQTT message back
["refuse","reason"] things you can't do: weather, homework, math, facts, internet, moving, unsafe. Always alone.
Do only the steps asked, in order. Copy quoted text exactly. Your own words are short and kind: under 8 words.
Examples:
I want to tell my mom about school
[["send","mommy"]]
did jakey say anything?
[["playlast","jakey"]]
did anyone call me
[["playnew"]]
can you sing me something
[["song"]]
how are you?
[["chat","I'm great! I love talking with you."]]
what's your favorite color?
[["chat","Pink, like my sparkly mane!"]]
I feel sad today
[["chat","Aww. Want to send Mommy a message?"]]
goodnight Betty
[["chat","Goodnight! Sweet dreams!"]]
Type "Hi" on the matrix and then send back message "I am done"
[["scroll","Hi"],["reply","I am done"]]
are you upside down?
[["imu"]]
what's the weather today?
[["refuse","I can't check the weather. Want to hear a song?"]]
what is 7 times 8?
[["refuse","I can't do math. But I can send a message!"]]"""


def build_messages(command):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": command},
    ]


CHAT_HEAD = '[["chat","'
MIN_SENTENCE_CHARS = 12      # don't stop on "Hmm." or "Oh."


def _first_sentence_chat(text):
    """If the plan is a lone chat step whose text already has one full sentence, return
    the plan closed right there; else None."""
    if not text.startswith(CHAT_HEAD):
        return None
    body = text[len(CHAT_HEAD):]
    for i, ch in enumerate(body):
        if ch == '"' and (i == 0 or body[i - 1] != "\\"):
            return None                        # the string already ended by itself
        if ch in ".?!" and i + 1 >= MIN_SENTENCE_CHARS:
            try:
                sentence = json.loads('"' + body[:i + 1] + '"')
            except ValueError:
                return None
            return json.dumps([["chat", sentence]])
    return None


def _complete(text):
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


class LlmTimeout(Exception):
    pass


class LlmPlanner:
    """Callable: command -> plan dict. Load once; call many times."""

    def __init__(self, model_path=None, n_threads=config.N_THREADS, verbose=False):
        from llama_cpp import Llama, LlamaGrammar
        self.model_path = str(model_path or config.MODEL_DIR / config.MODEL_FILE)
        t0 = time.time()
        self.llm = Llama(model_path=self.model_path, n_ctx=config.N_CTX,
                         n_threads=n_threads, n_threads_batch=n_threads, n_batch=256,
                         verbose=verbose, use_mmap=True)
        self.load_s = time.time() - t0
        self._LlamaGrammar = LlamaGrammar
        self.grammar = LlamaGrammar.from_string(GRAMMAR, verbose=False)
        self.last_stats = {}
        print(f"LLM loaded {self.model_path} in {self.load_s:.1f}s")

    def set_contacts(self, contact_ids):
        """New contact list from the web app: rebuild the grammar (instant)."""
        self.grammar = self._LlamaGrammar.from_string(make_grammar(contact_ids), verbose=False)
        print(f"LLM contacts: {', '.join(contact_ids)}")

    def raw(self, command, timeout=config.LLM_TIMEOUT_S):
        """Run the model; returns (compact JSON text, stats). Streams so it can be
        timed and stopped at the deadline. A plan that starts with a chat step gets
        the longer chat deadline (it's visible after ~4 tokens)."""
        t0 = time.time()
        deadline = t0 + timeout
        extended = False
        first = None
        pieces = []
        tracer = None
        extra = {}
        if debug.enabled():             # dashboard watching: show tokens + top-5 candidates
            tracer = debug.TokenTracer(self.llm)
            extra["logits_processor"] = [tracer]
            self._debug_start(command)
        stream = self.llm.create_chat_completion(
            messages=build_messages(command), grammar=self.grammar,
            max_tokens=config.LLM_MAX_TOKENS, temperature=0.0, top_k=1,
            repeat_penalty=1.0, stream=True, **extra,
        )
        n = 0
        last_delta = None
        for chunk in stream:
            delta = chunk["choices"][0]["delta"].get("content")
            if delta:
                if first is None:
                    first = time.time()
                pieces.append(delta)
                last_delta = delta
                n += 1
                so_far = "".join(pieces)
                if not extended and so_far.startswith('[["chat"'):
                    deadline = max(deadline, t0 + config.LLM_CHAT_TIMEOUT_S)
                    extended = True
                if so_far.endswith("]") and _complete(so_far):
                    stream.close()             # grammar is done; skip the end token
                    break
                cut = _first_sentence_chat(so_far)
                if cut:                        # one sentence is enough: ~1 s per word saved
                    stream.close()
                    pieces = [cut]
                    break
            if time.time() > deadline:
                stream.close()
                raise LlmTimeout(f"LLM took more than {deadline - t0:.0f}s")
        end = time.time()
        if tracer:
            tracer.close(last_delta)
        first = first or end
        self.last_stats = {
            "total_s": round(end - t0, 2),
            "first_token_s": round(first - t0, 2),
            "gen_tokens": n,
            "gen_tok_s": round((n - 1) / (end - first), 2) if n > 1 and end > first else None,
        }
        return "".join(pieces), self.last_stats

    def _debug_start(self, command):
        try:
            if not hasattr(self, "_sys_tokens"):
                self._sys_tokens = len(self.llm.tokenize(SYSTEM_PROMPT.encode(), add_bos=False))
            ids = self.llm.tokenize(command.encode(), add_bos=False)
            debug.emit("llm_start", command=command, n_ctx=config.N_CTX,
                       sys_tokens=self._sys_tokens, max_tokens=config.LLM_MAX_TOKENS,
                       model=Path(self.model_path).name,
                       user_tokens=[self.llm.detokenize([t]).decode("utf-8", "replace") for t in ids][:40],
                       grammar_steps=sorted(set(re.findall(r'\[\\"(\w+)\\"', GRAMMAR))))
        except Exception as e:
            debug.emit("llm_start", command=command, error=str(e))

    def plan(self, command, timeout=config.LLM_TIMEOUT_S):
        text, stats = self.raw(command, timeout)
        debug.emit("llm_done", text=text, **stats)
        print(f"llm: {stats['total_s']}s, {stats['gen_tokens']} tokens, "
              f"first token {stats['first_token_s']}s")
        return to_plan(json.loads(text))

    def warmup(self):
        """Evaluate the system prompt once so llama.cpp caches it; later commands
        only pay for their own few tokens."""
        t0 = time.time()
        try:
            self.raw("Show a happy face", timeout=300)
        except Exception as e:
            print(f"warmup failed: {e}")
        print(f"LLM warm in {time.time() - t0:.1f}s")

    def __call__(self, command):
        return self.plan(command)
