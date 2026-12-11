#!/usr/bin/env python3
"""Betty: how the transformer inside her LLM works (~2 minutes, made for a live narration).

Same paper-cutout look as ../system_overview (it reuses that script's drawing helpers),
steady (no per-frame wobble), 10 fps piped into ffmpeg as 30 fps H.264 1920x1080.

    python3 make_transformer.py                # -> transformer.mp4 next to this file
    python3 make_transformer.py --still 40.0   # one PNG of the frame at 40.0 s

Model facts are from Qwen2.5-1.5B-Instruct's config.json / model card; Betty facts from
betty/README.md, CLAUDE.md, llm_engine.py and guard.py. Token splits and probability bars are
illustrative and are labelled that way on screen.
"""
import argparse
import math
import multiprocessing as mp
import os
import random
import subprocess
import sys
from functools import lru_cache

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "system_overview"))
import make_movie as mm  # noqa: E402
from make_movie import (  # noqa: E402
    BLUE, BLUSH, CREAM, FPS, GREEN, H, HOTPINK, INK, LAV, LEMON, MINT, PEACH, PINK, PURPLE, RED,
    SKY, SOFT, W, WHITE, YELLOW, ImageDraw, arrow, background, bubble, caption, card, chip,
    draw_text, emoji_unicorn, felt, header, kid, matrix_sprite, mouth_at, place, rbox, show,
    sprite, star, sticker, tlen, token, unicorn, heart,
)

mm.KINDS["big2"] = ("title", 104, HOTPINK, "center")
mm.KINDS["mt"] = ("mono", 21, INK, "")
GREY = (205, 200, 215)


# ---------------------------------------------------------------- new cut-outs
@lru_cache(None)
def vec(seed, n=20, cell=30, more=True):
    """A token's vector: a strip of coloured cells (pink = positive, blue = negative)."""
    r = random.Random(seed)
    extra = 210 if more else 0
    w, h = n * cell + 30 + extra, cell + 30
    img = sprite(w, h)
    d = ImageDraw.Draw(img)
    rbox(d, (3, 3, w - 4, h - 4), 10, random.Random(seed + 1), WHITE, INK, 3, 1.2)
    img = felt(img, 8)
    d = ImageDraw.Draw(img)
    for i in range(n):
        v = max(-1, min(1, r.gauss(0, 0.5)))
        base = (255, 126, 182) if v > 0 else (108, 170, 255)
        a = abs(v)
        col = tuple(int(255 * (1 - a) + c * a) for c in base)
        x = 15 + i * cell
        d.rounded_rectangle((x + 2, 17, x + cell - 2, 13 + cell), 5, fill=col, outline=(150, 140, 165))
    if more:
        draw_text(d, 15 + n * cell + 12, 18, "… 1,536", "bold", 24, SOFT)
    return img


@lru_cache(None)
def stack(lit=-1, w=520):
    """28 transformer layers as stacked paper slabs; `lit` highlights one."""
    n, gap, th, skew = 28, 19, 15, 70
    h = n * gap + skew + 80
    img = sprite(w + skew + 20, h)
    d = ImageDraw.Draw(img)
    for i in range(n):
        u = i / (n - 1)
        c0, c1, c2 = (255, 170, 205), (190, 160, 255), (150, 205, 255)
        col = tuple(int(c0[k] + (c1[k] - c0[k]) * u * 2) if u < 0.5 else int(c1[k] + (c2[k] - c1[k]) * (u - 0.5) * 2)
                    for k in range(3))
        if i == lit:
            col = (255, 230, 120)
        y = h - 40 - i * gap
        top = [(10, y - th), (10 + skew, y - th - skew * 0.5), (10 + skew + w, y - th - skew * 0.5), (10 + w, y - th)]
        front = [(10, y - th), (10 + w, y - th), (10 + w, y), (10, y)]
        side = [(10 + w, y - th), (10 + w + skew, y - th - skew * 0.5), (10 + w + skew, y - skew * 0.5), (10 + w, y)]
        d.polygon(top, fill=tuple(min(255, c + 20) for c in col), outline=INK)
        d.polygon(side, fill=tuple(int(c * 0.82) for c in col), outline=INK)
        d.polygon(front, fill=col, outline=INK)
        d.line(front + [front[0]], fill=INK, width=2)
    return felt(img, 10)


@lru_cache(None)
def emb_table():
    w, h = 470, 640
    img = sprite(w, h)
    d = ImageDraw.Draw(img)
    rbox(d, (4, 4, w - 5, h - 5), 20, random.Random(3), LEMON, INK, 4)
    img = felt(img, 12)
    d = ImageDraw.Draw(img)
    draw_text(d, w / 2, 18, "embedding table", "title", 34, INK, center=True)
    draw_text(d, w / 2, 66, "151,936 rows × 1,536 numbers", "body", 22, SOFT, center=True)
    r = random.Random(9)
    hl = {3: PINK, 6: PURPLE, 9: BLUE, 12: (90, 200, 160)}
    for row in range(15):
        y = 112 + row * 33
        for col in range(11):
            x = 32 + col * 37
            v = r.uniform(0.2, 0.9)
            c = hl.get(row)
            fill = c if c else (int(255 - 60 * v), int(250 - 50 * v), int(255 - 25 * v))
            d.rounded_rectangle((x, y, x + 31, y + 26), 5, fill=fill, outline=(160, 150, 170))
    draw_text(d, w / 2, 610 - 18, "⋮", "mono", 26, SOFT, center=True)
    return img


@lru_cache(None)
def bar_row(label, frac, allowed, masked, chosen=False, w=980):
    h = 74
    img = sprite(w, h)
    d = ImageDraw.Draw(img)
    blocked = masked and not allowed
    rbox(d, (4, 6, 240, h - 6), 12, random.Random(len(label)), (240, 236, 246) if blocked else LEMON, INK, 3, 1.2)
    maxw = w - 290 - 220
    bw = max(26, frac * maxw)
    col = GREY if blocked else (HOTPINK if chosen else PINK)
    rbox(d, (262, 16, 262 + bw, h - 16), 10, random.Random(int(frac * 100)), col, INK, 4 if chosen else 3, 1.2)
    img = felt(img, 8)
    d = ImageDraw.Draw(img)
    draw_text(d, 122, 16, label, "mono", 32, SOFT if blocked else INK, center=True)
    if blocked:
        d.line([(12, h / 2), (262 + bw + 8, h / 2)], fill=RED, width=5)
        draw_text(d, 262 + bw + 24, 20, "✗ blocked", "bold", 24, RED)
    elif masked:
        draw_text(d, 262 + bw + 24, 20, "✓ legal" + ("  ← picked" if chosen else ""), "bold", 24,
                  HOTPINK if chosen else GREEN)
    return img


def chart(c, f, t, rows, x, y0, key, t0, t_mask, t_pick):
    """rows: (label, frac, allowed). The top allowed row is picked at t_pick."""
    best = max((r for r in rows if r[2]), key=lambda r: r[1])[0]
    for i, (lab, fr, ok) in enumerate(rows):
        im = bar_row(lab, fr, ok, t >= t_mask, chosen=(t >= t_pick and lab == best))
        show(c, f, t, im, x, y0 + i * 84, f"{key}{i}", t0 + i * 0.2, anim="left")


def tape(c, f, t, toks, x0, y, key, t0, step, maxw=1780, col=LEMON):
    """Tokens appearing one by one; wraps to a second row."""
    x, yy = x0, y
    for i, tk in enumerate(toks):
        im = token(tk, col)
        if x + im.width > x0 + maxw:
            x, yy = x0, yy + 90
        show(c, f, t, im, x + im.width / 2, yy, f"{key}{i}", t0 + i * step)
        x += im.width + 10


@lru_cache(None)
def plus():
    img = sprite(76, 76)
    d = ImageDraw.Draw(img)
    rbox(d, (4, 4, 71, 71), 34, random.Random(2), WHITE, INK, 4)
    draw_text(d, 38, 6, "+", "title", 48, INK, center=True)
    return felt(img, 8)


def arc(d, a, b, height, width, f, key, color=PURPLE, progress=1.0):
    mid = ((a[0] + b[0]) / 2, min(a[1], b[1]) - height)
    arrow(d, [a, mid, b], f, key, color=color, width=width, progress=progress, heads=(False, False))


# ---------------------------------------------------------------- scenes
def s_title(c, d, f, t):
    r = random.Random(1)
    for i in range(14):
        x, y = r.uniform(80, 1840), r.uniform(70, 1010)
        if 1000 < x < 1800 and 140 < y < 960:
            continue
        im = star(r.choice([YELLOW, mm.TEAL, BLUE]), r.randint(22, 34)) if i % 2 else heart(r.choice([PINK, PURPLE]), 26)
        show(c, f, t, im, x, y, f"conf{i}", 0.1 + i * 0.1, rot=r.uniform(-30, 30))
    show(c, f, t, unicorn("thinking", 1.0), 560, 600, "uni", 0.0, rot=-3, anim="left")
    show(c, f, t, card(880, [("sub", "inside Betty's brain:"), ("big2", "the transformer")], seed=2, pad=20),
         1400, 290, "title", 0.5, rot=1.5)
    show(c, f, t, card(880, [
        ("h2", "Qwen2.5-1.5B-Instruct"),
        ("b", "a transformer language model running on the Arduino Uno Q, with llama.cpp"),
        ("b", "we follow two questions through it: \"how are you?\" and \"what's the weather?\""),
    ], bg=LEMON, seed=3), 1400, 690, "info", 1.6, rot=-1)


def s_numbers(c, d, f, t):
    show(c, f, t, stack(), 470, 560, "stack", 0.2, anim="drop")
    show(c, f, t, sticker("28 layers", "title", 34, bg=WHITE, seed=4), 470, 900, "sl", 0.8, rot=-2)
    show(c, f, t, card(860, [
        ("h", "Qwen2.5-1.5B-Instruct"),
        ("b", "1.54 billion learned numbers (parameters), set during training"),
        ("b", "28 transformer layers, stacked"),
        ("b", "every token is carried as a list of 1,536 numbers"),
        ("b", "it knows 151,936 different tokens"),
        ("b", "Q4_K_M: each number squeezed to about 5 bits; 1.29 GB peak RAM on the Uno Q"),
    ], bg=MINT, seed=5), 1380, 160, "facts", 1.0, rot=1, top=True)
    show(c, f, t, bubble("Its only job: look at the text so far and guess the next token.", 760, "left", seed=6, size=38),
         1380, 790, "job", 3.5, rot=-1)


PROMPT_LINES = [
    ("mt", "<|im_start|>system", SOFT),
    ("mt", "You are Betty, a friendly unicorn plushie and a walkie-talkie friend for a kid. ... Turn what the kid says into a JSON list of steps:"),
    ("mt", "[\"send\",\"name\"]  [\"playnew\"]  [\"song\"]  [\"chat\",\"text\"]  [\"face\",...]  ..."),
    ("mt", "[\"refuse\",\"reason\"] things you can't do: weather, homework, math, facts, internet, moving, unsafe. Always alone."),
    ("mt", "Examples:", SOFT),
    ("mt", "I want to tell my mom about school  →  [[\"send\",\"mommy\"]]"),
    ("mt", "how are you?  →  [[\"chat\",\"I'm great! I love talking with you.\"]]", (214, 50, 120)),
    ("mt", "what's the weather today?  →  [[\"refuse\",\"I can't check the weather. Want to hear a song?\"]]", (40, 110, 200)),
    ("mt", "... (12 examples in all)", SOFT),
    ("mt", "<|im_end|>", SOFT),
    ("mt", "<|im_start|>user", SOFT),
    ("mt", "how are you?", HOTPINK),
    ("mt", "<|im_end|>", SOFT),
    ("mt", "<|im_start|>assistant", SOFT),
    ("mt", "▌  ← the model writes from here", HOTPINK),
]


def s_prompt(c, d, f, t):
    show(c, f, t, card(1180, PROMPT_LINES, bg=WHITE, seed=7, pad=24), 650, 150, "scroll", 0.2, rot=0.4, top=True)
    show(c, f, t, sticker("system prompt: who she is, her skills, 12 examples", "bold", 25, bg=LAV, seed=8, w=520),
         1590, 300, "st1", 1.5, rot=2)
    show(c, f, t, sticker("read once at boot and cached (the Uno Q reads prompts at ~6 tokens/s)", "bold", 25,
                          bg=MINT, seed=9, w=520), 1590, 470, "st2", 3.0, rot=-1.5)
    show(c, f, t, sticker("the kid's words; listen.py already cut off \"Betty,\"", "bold", 25, bg=BLUSH, seed=10, w=520),
         1590, 650, "st3", 4.5, rot=1)


def s_tokens(c, d, f, t):
    show(c, f, t, card(700, [("qc", "how are you?")], bg=WHITE, seed=11, pad=22), 960, 240, "phrase", 0.2)
    toks = ["how", "␣are", "␣you", "?"]
    xs = [600, 840, 1080, 1320]
    for i, (tk, x) in enumerate(zip(toks, xs)):
        if t >= 1.2 + i * 0.4:
            arrow(d, [(960 + (x - 960) * 0.25, 300), (x, 440)], f, f"ta{i}", width=4, color=SOFT)
        show(c, f, t, token(tk, [PINK, LAV, SKY, LEMON][i]), x, 490, f"tk{i}", 1.4 + i * 0.4)
    show(c, f, t, sticker("␣ = the space travels with the next word  ·  splits are illustrative", "body", 23,
                          bg=WHITE, color=SOFT, seed=12), 960, 600, "sp", 3.0)
    show(c, f, t, card(1100, [
        ("b", "the tokenizer cuts text into common pieces: everyday words are one token, rare words get split up"),
        ("b", "each piece is just a row number in the 151,936-token vocabulary"),
        ("b", "from here on, the model only ever works with numbers"),
    ], bg=PEACH, seed=13), 960, 680, "tinfo", 3.8, rot=-0.6, top=True)


def s_vectors(c, d, f, t):
    show(c, f, t, emb_table(), 300, 560, "emb", 0.2, rot=-1.5, anim="left")
    toks = ["how", "␣are", "␣you", "?"]
    cols = [PINK, PURPLE, BLUE, (90, 200, 160)]
    for i, tk in enumerate(toks):
        y = 250 + i * 150
        t0 = 1.0 + i * 0.7
        show(c, f, t, token(tk, [PINK, LAV, SKY, LEMON][i]), 720, y, f"vt{i}", t0)
        if t >= t0 + 0.3:
            arrow(d, [(810, y), (900, y)], f, f"va{i}", width=5, color=cols[i])
        show(c, f, t, vec(i * 7 + 1), 1320, y, f"vv{i}", t0 + 0.4, anim="right")
    show(c, f, t, sticker("learned in training: words used alike end up with similar numbers", "bold", 25,
                          bg=LAV, seed=14, w=560), 1060, 875, "vs1", 4.6, rot=-1.5)
    show(c, f, t, sticker("position: RoPE rotates each vector by its place in the text", "bold", 25,
                          bg=MINT, seed=15, w=520), 1610, 875, "vs2", 5.8, rot=1.5)


def s_attention(c, d, f, t):
    xs = [330, 860, 1100, 1340, 1580]
    labels = [None, "how", "␣are", "␣you", "?"]
    show(c, f, t, card(420, [("pc", "system prompt + 12 examples"), ("sc", "(cached, hundreds of tokens)")],
                       bg=(245, 240, 250), seed=16, pad=16), xs[0], 410, "pc", 0.2)
    for i in range(1, 5):
        show(c, f, t, token(labels[i], [PINK, LAV, SKY, LEMON][i - 1]), xs[i], 410, f"at{i}", 0.3 + i * 0.15)
    # arcs from "?" back to earlier tokens (and itself); widths illustrative
    if t >= 1.4:
        p = (t - 1.4) / 1.2
        src = (xs[4], 362)
        arc(d, (xs[0] + 120, 350), src, 160, 14, f, "ar0", progress=p)
        arc(d, (xs[1], 362), src, 100, 6, f, "ar1", progress=p)
        arc(d, (xs[2], 362), src, 70, 3, f, "ar2", progress=p)
        arc(d, (xs[3], 362), src, 45, 10, f, "ar3", progress=p)
    show(c, f, t, sticker("\"?\" looks back at every earlier token", "hand", 26, bg=WHITE, seed=17), 1580, 500, "al", 2.4, rot=2)
    qkv = [("Query", "what am I looking for?", PINK), ("Key", "what do I have to offer?", SKY),
           ("Value", "what I pass along if picked", MINT)]
    for i, (a, b, col) in enumerate(qkv):
        show(c, f, t, card(500, [("hc", a), ("pc", b)], bg=col, seed=18 + i), 380 + i * 580, 560, f"q{i}",
             3.6 + i * 0.9, rot=(i - 1) * 1.2, top=True)
    show(c, f, t, sticker("score = Query · Key  →  softmax  →  weights  →  weighted mix of Values", "mono", 26,
                          bg=LEMON, seed=21), 960, 760, "form", 6.6, rot=-0.5)
    show(c, f, t, sticker("12 heads do this in parallel, each for different patterns; they share 2 key/value groups to save memory",
                          "bold", 24, bg=LAV, seed=22, w=820), 540, 875, "heads", 8.4, rot=1)
    show(c, f, t, sticker("a token only looks backwards, never at the future", "bold", 24, bg=BLUSH, seed=23, w=520),
         1480, 875, "back", 10.0, rot=-1.5)


def s_layer(c, d, f, t):
    x = 560
    show(c, f, t, sticker("token vectors in", "bold", 26, bg=WHITE, seed=24), x, 905, "lin", 0.2)
    show(c, f, t, chip("attention", "RMSNorm, then attention (12 heads)", SKY, w=420, h=130, seed=25), x, 760, "lat", 0.6)
    show(c, f, t, plus(), x, 640, "p1", 1.0)
    show(c, f, t, chip("feed-forward", "RMSNorm, then 1,536 → 8,960 → 1,536 numbers (SiLU gate)", MINT, w=420, h=150, seed=26),
         x, 505, "lff", 1.4)
    show(c, f, t, plus(), x, 375, "p2", 1.8)
    show(c, f, t, sticker("vectors out → next layer", "bold", 26, bg=WHITE, seed=27), x, 270, "lout", 2.1)
    if t >= 2.4:
        arrow(d, [(x - 270, 905), (x - 330, 780), (x - 50, 640)], f, "res1", color=HOTPINK, width=5, dashed=True)
        arrow(d, [(x - 260, 640), (x - 320, 510), (x - 50, 375)], f, "res2", color=HOTPINK, width=5, dashed=True)
    show(c, f, t, sticker("residual: each part adds its update to the vector", "hand", 25, bg=BLUSH, color=(176, 50, 110),
                          seed=28, w=300), 170, 520, "resl", 2.6, rot=-3)
    lit = -1
    if t >= 4.0:
        lit = min(27, int((t - 4.0) * 5))
    show(c, f, t, stack(lit), 1420, 520, "stk", 3.2, anim="right")
    show(c, f, t, sticker("× 28 layers", "title", 34, bg=LEMON, seed=29), 1420, 860, "x28", 3.6, rot=2)
    if t >= 4.0:
        arrow(d, [(860, 520), (1000, 520)], f, "toStack", width=6)


def s_pick(c, d, f, t):
    show(c, f, t, vec(77, n=12, cell=30), 345, 230, "fv", 0.2)
    show(c, f, t, sticker("last token's final vector", "bold", 23, bg=WHITE, seed=30), 345, 300, "fvl", 0.3)
    show(c, f, t, sticker("× all 151,936 vocabulary rows → a score each → probabilities", "bold", 25, bg=LAV, seed=31),
         1140, 230, "fvx", 0.8)
    rows = [('[["', 0.92, True), ("Hello", 0.55, False), ("I", 0.40, False), ("Sure", 0.25, False), ('{"', 0.18, False)]
    chart(c, f, t, rows, 910, 380, "c1", 1.4, 3.6, 5.2)
    show(c, f, t, sticker("first token after \"assistant\" (illustrative bars)", "body", 22, bg=WHITE, color=SOFT, seed=32),
         910, 790, "c1l", 1.6)
    show(c, f, t, card(400, [("h2", "GBNF grammar"), ("p", "only tokens that keep the JSON plan legal may come next")],
                       bg=MINT, seed=33), 1665, 400, "gb", 3.6, rot=1.5, top=True)
    show(c, f, t, card(400, [("h2", "temperature 0"), ("p", "always take the top legal token")],
                       bg=PEACH, seed=34), 1665, 620, "tp", 5.2, rot=-1.5, top=True)
    if t >= 6.4:
        show(c, f, t, matrix_sprite("thinking", 9), 210, 760, "mth", 6.4, rot=-3)
    toks = ['[["', "chat", '","', "I", "'m", "␣great", "!", "␣I", "␣love", "␣talking", "␣with", "␣you", ".", '"]]']
    tape(c, f, t, toks, 70, 880, "g", 6.6, 0.42)
    show(c, f, t, sticker("each new token is fed back in; earlier keys and values are cached, so only the new token is computed",
                          "bold", 23, bg=LEMON, seed=35, w=360), 215, 540, "loop", 7.4, rot=-1, )


def s_answer(c, d, f, t):
    show(c, f, t, card(1100, [("mc", "[[\"chat\",\"I'm great! I love talking with you.\"]]")], bg=WHITE, seed=36, pad=20),
         700, 230, "plan", 0.2)
    flow = [("grounding", "no command asked for, so the chat step is kept", SKY),
            ("chat skill", "Piper speaks it + publishes on jake", MINT)]
    for i, (a, b, col) in enumerate(flow):
        show(c, f, t, chip(a, b, col, w=330, h=150, seed=37 + i), 420 + i * 420, 450, f"fl{i}", 1.0 + i * 0.6)
    if t >= 1.6:
        arrow(d, [(590, 450), (660, 450)], f, "fa", width=5)
    if t >= 2.2:
        arrow(d, [(1010, 450), (1150, 520)], f, "fb", width=5)
    talking = 2.4 <= t < 5.6
    show(c, f, t, unicorn(mouth_at(f, talking), 0.55), 1480, 640, "uni", 0.4, rot=2)
    show(c, f, t, bubble("I'm great! I love talking with you.", 420, "down-right", seed=39, size=34), 1400, 330, "say", 2.4)
    show(c, f, t, card(860, [
        ("h2", "why this answer?"),
        ("p", "the prompt contains this exact example, so copying it is by far the likeliest continuation"),
    ], bg=LEMON, seed=40), 530, 640, "why", 3.6, rot=-1, top=True)


def s_weather(c, d, f, t):
    show(c, f, t, kid(0.8), 180, 420, "kid", 0.1, anim="left")
    show(c, f, t, bubble("Betty, what's the weather?", 380, "down-left", seed=41, size=32), 360, 175, "kb", 0.5)
    st = [("sanitize", "✓ plain ASCII", BLUSH), ("instant rule", "no exact phrase", LEMON),
          ("safety guard", "\"weather\" is on its can't-do list", (255, 190, 190)), ("LLM", "never runs", GREY)]
    xs = [700, 990, 1280, 1590]
    for i, (a, b, col) in enumerate(st):
        if i and t >= 1.0 + i * 0.5:
            arrow(d, [(xs[i - 1] + 128, 330), (xs[i] - 132, 330)], f, f"wa{i}", width=5,
                  color=SOFT if i == 3 else INK, dashed=(i == 3))
        show(c, f, t, chip(a, b, col, w=250, h=150, seed=42 + i), xs[i], 330, f"ws{i}", 0.8 + i * 0.5)
    if t >= 3.2:
        dd = 60
        d.line([(xs[3] - dd * 1.6, 330 - dd), (xs[3] - dd * 0.9, 330 - dd * 0.4)], fill=RED, width=7)
        d.line([(xs[3] + dd * 1.6, 330 - dd), (xs[3] + dd * 0.9, 330 - dd * 0.4)], fill=RED, width=7)
    show(c, f, t, sticker("STOP", "title", 40, bg=RED, color=WHITE, seed=46), 1280, 192, "stop", 2.6, rot=-6)
    show(c, f, t, card(860, [
        ("h2", "guard.py, before the transformer"),
        ("b", "a word list of tasks she can't do: homework, math, internet, news, weather, …"),
        ("b", "refused at once: no ~15 s of the Uno Q's CPU"),
    ], bg=MINT, seed=47), 620, 560, "gcard", 3.6, rot=-1, top=True)
    show(c, f, t, matrix_sprite("confused", 14), 1240, 760, "conf", 4.8, rot=-3)
    show(c, f, t, bubble("I can't do that one. But I can send a message, play your messages, or play a song!", 520, "left",
                         seed=48, size=30), 1640, 740, "ref", 5.2, rot=1)


def s_whatif(c, d, f, t):
    show(c, f, t, card(660, [
        ("h2", "what the model has"),
        ("b", "no internet, no clock, no weather sensor: only the prompt"),
        ("b", "small models rarely refuse on their own; in Betty's benchmark none did reliably"),
    ], bg=PEACH, seed=50), 370, 150, "has", 0.2, rot=-1, top=True)
    show(c, f, t, card(660, [("h2", "but the prompt says"),
                             ("mt", "[\"refuse\",\"reason\"] things you can't do: weather, ..."),
                             ("mt", "what's the weather today? → [[\"refuse\", ...]]")],
                       bg=LAV, seed=51), 370, 430, "says", 1.6, rot=1, top=True)
    show(c, f, t, sticker("next token after [[\" (illustrative bars)", "body", 22, bg=WHITE, color=SOFT, seed=52),
         1360, 170, "cl", 2.6)
    rows = [("refuse", 0.85, True), ("chat", 0.45, True), ("say", 0.30, True), ("sunny", 0.20, False), ("rain", 0.12, False)]
    chart(c, f, t, rows, 1360, 260, "c2", 2.8, 4.8, 6.2)
    toks = ['[["', "refuse", '","', "I", "␣can't", "␣check", "␣the", "␣weather", ".", "␣Want", "␣to", "␣hear", "␣a",
            "␣song", "?", '"]]']
    tape(c, f, t, toks, 60, 800, "w", 7.2, 0.3, col=SKY)
    show(c, f, t, sticker("a refusal is always the whole plan: the grammar allows refuse OR a plan, never both", "bold", 23,
                          bg=MINT, seed=53, w=640), 1520, 690, "alone", 10.8, rot=-1.5)


def s_outro(c, d, f, t):
    steps = [("text", BLUSH), ("tokens", LEMON), ("vectors", LAV), ("28 × attention + feed-forward", SKY),
             ("scores", PEACH), ("grammar", MINT), ("pick", (255, 205, 225)), ("repeat", WHITE)]
    x = 80
    y = 260
    for i, (s, col) in enumerate(steps):
        im = sticker(s, "title", 32, bg=col, seed=60 + i)
        if x + im.width > 1840:
            x, y = 80, y + 120
        show(c, f, t, im, x + im.width / 2, y, f"o{i}", 0.2 + i * 0.3, rot=(i % 3 - 1) * 2)
        if i < len(steps) - 1:
            draw_text(d, x + im.width + 6, y - 26, "→", "mono", 40, INK) if t >= 0.5 + i * 0.3 else None
        x += im.width + 60
    show(c, f, t, title_card(), 1260, 700, "end", 2.8, rot=-1.5)
    show(c, f, t, unicorn(mouth_at(f, False), 0.55), 430, 720, "uni", 2.6, rot=-2)


@lru_cache(None)
def title_card():
    im = card(880, [("big", "Betty     "), ("sc", "ME193 · the transformer, one token at a time, on the Uno Q")],
              bg=WHITE, seed=69, pad=14)
    e = emoji_unicorn(130)
    im.paste(e, (640, 40), e)
    return im


SCENES = [  # (seconds, function, header number, header title, caption, caption start)
    (6.0, s_title, None, None, "Same kind of model as the big chatbots, just small enough to fit inside a plushie.", 2.8),
    (9.0, s_numbers, 1, "The model in numbers",
     "Everything Betty says with the LLM comes from repeating that one guess, over and over.", 5.0),
    (11.0, s_prompt, 2, "What the model actually reads",
     "The model never hears the kid; it only sees this text. All it \"knows\" about being Betty is in here.", 6.5),
    (8.5, s_tokens, 3, "Text → tokens", None, 0),
    (10.0, s_vectors, 4, "Tokens → vectors", "Each token becomes a point in a 1,536-dimensional space of meaning.", 7.2),
    (15.0, s_attention, 5, "Attention: tokens look at each other",
     "Arc widths are illustrative; the real attention weights come from the 1.54 B learned numbers.", 11.6),
    (11.0, s_layer, 6, "One layer, then 27 more",
     "After 28 layers, the last token's vector holds the model's guess about what comes next.", 8.0),
    (14.0, s_pick, 7, "Picking the next token", None, 0),
    (9.0, s_answer, 8, "\"how are you?\" → Betty answers",
     "She doesn't feel great; the model predicts what a cheerful unicorn would say next.", 5.8),
    (10.0, s_weather, 9, "\"what's the weather?\"",
     "Some questions are answered by plain rules before the transformer even wakes up.", 7.0),
    (13.0, s_whatif, 10, "And if the LLM had to answer?",
     "Grammar + guard + examples keep a tiny model honest: it says what it can't do instead of making up a forecast.", 10.4),
    (7.0, s_outro, None, None, "About 1.5 tokens per second, 100% on the Arduino Uno Q. No cloud.", 3.6),
]
STARTS = []
_acc = 0
for _s in SCENES:
    STARTS.append(_acc)
    _acc += int(round(_s[0] * FPS))
TOTAL = _acc


def render(fi):
    si = max(i for i, s in enumerate(STARTS) if s <= fi)
    dur, fn, hn, ht, cap, cap_t0 = SCENES[si]
    t = (fi - STARTS[si]) / FPS
    c = background().copy()
    d = ImageDraw.Draw(c)
    fn(c, d, fi, t)
    if hn is not None:
        hd = header(hn, ht)
        show(c, fi, t, hd, 40 + hd.width / 2, 70, "hdr", 0.0, rot=-1, anim="none")
    if cap and t >= cap_t0:
        cp = caption(cap)
        show(c, fi, t, cp, W / 2, H - 22 - cp.height / 2, "cap", cap_t0, rot=0.3, anim="none")
    return c


def render_bytes(fi):
    return render(fi).tobytes()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "transformer.mp4"))
    ap.add_argument("--still", type=float, help="write one PNG of the frame at this time (s) and exit")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    if a.still is not None:
        fi = min(TOTAL - 1, int(round(a.still * FPS)))
        path = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"tf_still_{fi:04d}.png")
        render(fi).save(path)
        print(path)
        return
    print(f"{TOTAL} frames at {FPS} fps = {TOTAL / FPS:.1f} s -> {a.out}")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-vf", "fps=30", "-c:v", "libx264", "-preset", "slow", "-crf", "21",
           "-pix_fmt", "yuv420p", "-profile:v", "high", "-movflags", "+faststart", a.out]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with mp.Pool(a.jobs) as pool:
        for i, b in enumerate(pool.imap(render_bytes, range(TOTAL), chunksize=4)):
            ff.stdin.write(b)
            if i % 100 == 0:
                print(f"  frame {i}/{TOTAL}", flush=True)
    ff.stdin.close()
    sys.exit(ff.wait())


if __name__ == "__main__":
    main()
