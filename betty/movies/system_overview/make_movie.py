#!/usr/bin/env python3
"""Betty: system overview movie (~1 minute, no voice-over).

Paper-cutout stop-motion look, drawn entirely in code with Pillow: every piece is a
felt/paper sprite with a rough hand-cut edge, a drop shadow and a little per-frame
jitter, rendered at 10 fps and piped straight into ffmpeg (H.264, 1920x1080).

    python3 make_movie.py                 # -> system_overview.mp4 next to this file
    python3 make_movie.py --still 25.0    # one PNG of the frame at 25.0 s (for checking)

Needs Pillow, numpy, fontTools and ffmpeg. Fonts are the ones that ship with macOS.
"""
import argparse
import math
import multiprocessing as mp
import os
import random
import subprocess
import sys
import zlib
from functools import lru_cache

import numpy as np
from fontTools.ttLib import TTCollection, TTFont
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont

W, H, FPS = 1920, 1080, 10
HERE = os.path.dirname(os.path.abspath(__file__))
SHAKE = 0.0   # per-frame wobble of every cut-out (1.0 = the original jittery stop-motion look)

# ---------------------------------------------------------------- palette (from Betty's web app + dashboard)
INK = (59, 45, 74)
SOFT = (110, 94, 128)
PINK = (255, 126, 182)
HOTPINK = (255, 79, 147)
PURPLE = (167, 123, 255)
LAV = (233, 225, 255)
BLUSH = (255, 227, 241)
SKY = (223, 244, 255)
BLUE = (108, 184, 255)
TEAL = (79, 224, 192)
YELLOW = (255, 209, 102)
MINT = (205, 244, 220)
PEACH = (255, 222, 200)
LEMON = (255, 243, 196)
WHITE = (255, 255, 255)
CREAM = (255, 251, 244)
GREEN = (90, 200, 120)
RED = (255, 90, 110)
SHADOW = (88, 58, 112)

FONTS = {
    "title": ("/System/Library/Fonts/Supplemental/ChalkboardSE.ttc", 2),
    "hand": ("/System/Library/Fonts/Supplemental/ChalkboardSE.ttc", 1),
    "body": ("/System/Library/Fonts/Avenir Next.ttc", 5),
    "bold": ("/System/Library/Fonts/Avenir Next.ttc", 2),
    "mono": ("/System/Library/Fonts/Menlo.ttc", 1),
}
EMOJI = "/System/Library/Fonts/Apple Color Emoji.ttc"


# ---------------------------------------------------------------- text
@lru_cache(None)
def font(key, size):
    path, idx = FONTS[key]
    return ImageFont.truetype(path, size, index=idx)


@lru_cache(None)
def cmap(key):
    path, idx = FONTS[key]
    f = TTCollection(path).fonts[idx] if path.endswith(".ttc") else TTFont(path)
    return frozenset(f.getBestCmap())


def runs(s, key):
    """Split text into runs; glyphs the font lacks (arrows, notes) fall back to Menlo."""
    out, cm = [], cmap(key)
    for ch in s:
        k = key if (ord(ch) in cm or ch == " ") else "mono"
        if out and out[-1][0] == k:
            out[-1][1] += ch
        else:
            out.append([k, ch])
    return out


def tlen(s, key, size):
    return sum(font(k, size).getlength(t) for k, t in runs(s, key))


def draw_text(d, x, y, s, key, size, fill, center=False):
    """y is the top of the line box."""
    if center:
        x -= tlen(s, key, size) / 2
    base = y + font(key, size).getmetrics()[0]
    for k, t in runs(s, key):
        f = font(k, size)
        d.text((x, base), t, font=f, fill=fill, anchor="ls")
        x += f.getlength(t)


def wrap(s, key, size, maxw):
    if tlen(s, key, size) <= maxw:
        return [s]          # keeps leading spaces (code indentation)
    lines, cur = [], ""
    for word in s.split(" "):
        test = (cur + " " + word) if cur else word
        if tlen(test, key, size) <= maxw or not cur:
            cur = test
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


# ---------------------------------------------------------------- rough shapes
def rr_pts(x0, y0, x1, y1, r, rnd, noise=2.2, step=16):
    r = max(0.0, min(r, (x1 - x0) / 2, (y1 - y0) / 2))
    corners = [((x1 - r, y0 + r), -90), ((x1 - r, y1 - r), 0), ((x0 + r, y1 - r), 90), ((x0 + r, y0 + r), 180)]
    base = []
    for (cx, cy), a0 in corners:
        for a in range(a0, a0 + 91, 15):
            base.append((cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))))
    pts = []
    for i in range(len(base)):
        a, b = base[i], base[(i + 1) % len(base)]
        k = max(1, int(math.dist(a, b) / step))
        for j in range(k):
            t = j / k
            pts.append((a[0] + (b[0] - a[0]) * t + rnd.uniform(-noise, noise),
                        a[1] + (b[1] - a[1]) * t + rnd.uniform(-noise, noise)))
    return pts


def ell_pts(cx, cy, rx, ry, rnd, noise=2.0, n=80):
    return [(cx + (rx + rnd.uniform(-noise, noise)) * math.cos(2 * math.pi * i / n),
             cy + (ry + rnd.uniform(-noise, noise)) * math.sin(2 * math.pi * i / n)) for i in range(n)]


def blob(d, pts, fill=None, outline=INK, width=5):
    if fill is not None:
        d.polygon(pts, fill=fill)
    if outline is not None and width:
        d.line(pts + [pts[0]], fill=outline, width=width, joint="curve")


def rbox(d, box, r, rnd, fill, outline=INK, width=5, noise=2.0):
    blob(d, rr_pts(*box, r, rnd, noise), fill, outline, width)


def rell(d, cx, cy, rx, ry, rnd, fill, outline=INK, width=5, noise=1.6):
    blob(d, ell_pts(cx, cy, rx, ry, rnd, noise), fill, outline, width)


def felt(img, strength=16):
    """Multiply a paper/felt grain into the sprite's colors."""
    n = Image.effect_noise(img.size, 40).filter(ImageFilter.GaussianBlur(0.7))
    n = n.point(lambda v: int(max(0, min(255, 246 + (v - 128) * strength / 40))))
    r, g, b, a = img.split()
    rgb = ImageChops.multiply(Image.merge("RGB", (r, g, b)), Image.merge("RGB", (n, n, n)))
    return Image.merge("RGBA", (*rgb.split(), a))


def sprite(w, h):
    return Image.new("RGBA", (int(w), int(h)), (0, 0, 0, 0))


# ---------------------------------------------------------------- cards
KINDS = {  # kind: (font, size, color, mode)
    "big": ("title", 150, HOTPINK, "center"),
    "sub": ("title", 56, PURPLE, "center"),
    "h": ("title", 40, INK, ""),
    "h2": ("title", 36, INK, ""),
    "hc": ("title", 36, INK, "center"),
    "p": ("body", 28, INK, ""),
    "pc": ("body", 28, INK, "center"),
    "b": ("body", 26, INK, "bullet"),
    "s": ("body", 23, SOFT, ""),
    "sc": ("body", 23, SOFT, "center"),
    "q": ("hand", 30, HOTPINK, ""),
    "qc": ("hand", 34, INK, "center"),
    "m": ("mono", 24, INK, ""),
    "mc": ("mono", 30, INK, "center"),
    "n": ("body", 28, INK, "number"),
    "cap": ("bold", 30, INK, "center"),
}
LH = 1.32


def card(w, items, bg=WHITE, seed=0, pad=26, border=INK, radius=22, grain=14, min_h=0):
    """A paper card. items: (kind, text) or (kind, text, color); ('gap', px); ('wave', px)."""
    rnd = random.Random(seed)
    layout, y, num = [], pad, 0
    inner = w - 2 * pad
    for it in items:
        kind = it[0]
        if kind in ("gap", "wave"):
            layout.append((kind, y, it[1]))
            y += it[1]
            continue
        fk, size, color, mode = KINDS[kind]
        if len(it) > 2:
            color = it[2]
        indent = 30 if mode == "bullet" else 50 if mode == "number" else 0
        lines = wrap(it[1], fk, size, inner - indent)
        if mode == "number":
            num += 1
        layout.append((kind, y, (lines, fk, size, color, mode, indent, num)))
        y += len(lines) * size * LH + 7
    h = max(min_h, int(y + pad - 7))
    img = sprite(w, h)
    d = ImageDraw.Draw(img)
    rbox(d, (4, 4, w - 5, h - 5), radius, rnd, bg, border, 4)
    img = felt(img, grain)
    d = ImageDraw.Draw(img)
    img.gaps = []
    for kind, yy, data in layout:
        if kind == "gap":
            img.gaps.append(yy)
            continue
        if kind == "wave":
            r2 = random.Random(seed + 7)
            n = 46
            for i in range(n):
                x = pad + 10 + i * (inner - 20) / n
                env = math.sin(math.pi * i / n) ** 0.6 * (1 if i < n * 0.8 else 0.15)
                a = (6 + r2.uniform(0, 1) * data * 0.42) * env + 2
                d.rounded_rectangle((x, yy + data / 2 - a, x + 5, yy + data / 2 + a), 2, fill=PURPLE)
            continue
        lines, fk, size, color, mode, indent, num = data
        for i, line in enumerate(lines):
            ly = yy + i * size * LH
            if mode == "center":
                draw_text(d, w / 2, ly, line, fk, size, color, center=True)
            else:
                draw_text(d, pad + indent, ly, line, fk, size, color)
        if mode == "bullet":
            cy = yy + size * 0.72
            d.ellipse((pad + 4, cy - 7, pad + 18, cy + 7), fill=PINK, outline=INK, width=2)
        if mode == "number":
            cy = yy + size * 0.68
            d.ellipse((pad, cy - 19, pad + 38, cy + 19), fill=PURPLE, outline=INK, width=3)
            draw_text(d, pad + 19, cy - 17, str(num), "bold", 25, WHITE, center=True)
    return img


def bubble(text, w, tail="down", seed=0, size=32, color=INK, bg=WHITE, fk="hand"):
    """Speech bubble with a tail ('down', 'down-left', 'down-right', 'left', 'right')."""
    rnd = random.Random(seed)
    pad = 24
    lines = wrap(text, fk, size, w - 2 * pad)
    tw = max(tlen(l, fk, size) for l in lines)
    bw = int(min(w, tw + 2 * pad + 6))
    bh = int(len(lines) * size * LH + 2 * pad - 8)
    T = 44
    img = sprite(bw + 2 * T, bh + 2 * T)
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = T, T, T + bw, T + bh
    rbox(d, (x0, y0, x1, y1), 30, rnd, bg, INK, 4)
    tails = {
        "down": [(x0 + bw * 0.42, y1 - 3), (x0 + bw * 0.5, y1 + T - 4), (x0 + bw * 0.58, y1 - 3)],
        "down-left": [(x0 + bw * 0.16, y1 - 3), (x0 + 6, y1 + T - 4), (x0 + bw * 0.30, y1 - 3)],
        "down-right": [(x1 - bw * 0.30, y1 - 3), (x1 - 6, y1 + T - 4), (x1 - bw * 0.16, y1 - 3)],
        "left": [(x0 + 3, y0 + bh * 0.35), (x0 - T + 4, y0 + bh * 0.6), (x0 + 3, y0 + bh * 0.7)],
        "right": [(x1 - 3, y0 + bh * 0.35), (x1 + T - 4, y0 + bh * 0.6), (x1 - 3, y0 + bh * 0.7)],
    }
    tp = tails[tail]
    d.polygon(tp, fill=bg)
    d.line(tp, fill=INK, width=4, joint="curve")
    img = felt(img, 10)
    d = ImageDraw.Draw(img)
    for i, l in enumerate(lines):
        draw_text(d, x0 + bw / 2, y0 + pad - 6 + i * size * LH, l, fk, size, color, center=True)
    return img


def sticker(text, fk="bold", size=26, bg=LEMON, color=INK, seed=0, pad=16, w=None):
    lines = [text] if w is None else wrap(text, fk, size, w - 2 * pad)
    tw = max(tlen(l, fk, size) for l in lines)
    bw = int(tw + 2 * pad + 4) if w is None else w
    bh = int(len(lines) * size * LH + 2 * pad - 6)
    img = sprite(bw, bh)
    d = ImageDraw.Draw(img)
    rbox(d, (3, 3, bw - 4, bh - 4), 12, random.Random(seed), bg, INK, 3, 1.5)
    img = felt(img, 12)
    d = ImageDraw.Draw(img)
    for i, l in enumerate(lines):
        draw_text(d, bw / 2, pad - 4 + i * size * LH, l, fk, size, color, center=True)
    return img


# ---------------------------------------------------------------- Betty's LED mouth (bitmaps from sketch.ino)
MOUTHS = {
    "none": ["............."] * 8,
    "happy": ["X.....X.....X", ".X....X....X.", "..X...X...X..", "...XX.X.XX...",
              ".....XXX.....", ".............", ".............", "............."],
    "sad": ["......X......", "....XXXXX....", "..XX.....XX..", ".X.........X.",
            "X...........X", "X...........X", ".............", "............."],
    "thinking": ["......X......", "......X......", "......X......", "......X......",
                 "....XXXXX....", ".............", ".............", "............."],
    "confused": ["......X......", "......X......", "......X......", "...XX.X.XX...",
                 ".XX..X.X..XX.", ".............", ".............", "............."],
    "neutral": ["......X......", "......X......", "......X......", "......X......",
                ".XXXXXXXXXXX.", ".............", ".............", "............."],
    "talking": ["......X......", "...XXXXXXX...", "..X.......X..", ".X.........X.",
                "..X.......X..", "...XXXXXXX...", ".............", "............."],
    "talk_half": ["......X......", "......X......", "..XXXXXXXXX..", ".X.........X.",
                  "..XXXXXXXXX..", ".............", ".............", "............."],
}
TALK_FRAMES = ["talking", "talk_half", "neutral", "talk_half"]


def mouth_at(f, talking):
    return TALK_FRAMES[f % 4] if talking else "happy"


def draw_matrix(d, x0, y0, icon, cell, glow=True):
    rows = MOUTHS[icon]
    for r in range(8):
        for c in range(13):
            cx, cy = x0 + c * cell + cell / 2, y0 + r * cell + cell / 2
            on = rows[r][c] == "X"
            rad = cell * 0.36
            if on and glow:
                d.ellipse((cx - rad * 1.7, cy - rad * 1.7, cx + rad * 1.7, cy + rad * 1.7), fill=(120, 40, 90))
            d.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=(255, 95, 162) if on else (52, 46, 68))


@lru_cache(None)
def matrix_sprite(icon, cell=28):
    pad = 22
    w, h = 13 * cell + 2 * pad, 8 * cell + 2 * pad
    img = sprite(w, h)
    d = ImageDraw.Draw(img)
    rbox(d, (3, 3, w - 4, h - 4), 18, random.Random(5), (26, 22, 36), INK, 4)
    draw_matrix(d, pad, pad, icon, cell)
    return img


# ---------------------------------------------------------------- characters & props
@lru_cache(None)
def unicorn(icon="happy", s=1.0):
    img = sprite(780, 700)
    d = ImageDraw.Draw(img)
    rnd = random.Random(11)
    body = (255, 247, 252)
    OY = 60
    # tail
    for (cx, cy, r, c) in [(118, 300, 52, PINK), (86, 362, 46, PURPLE), (108, 420, 42, BLUE), (150, 456, 34, YELLOW)]:
        rell(d, cx, cy + OY, r, r, rnd, c, INK, 4)
    # legs
    for x in (190, 262, 402, 474):
        rbox(d, (x, 450 + OY, x + 64, 600 + OY), 26, rnd, body, INK, 5)
        rbox(d, (x, 566 + OY, x + 64, 604 + OY), 14, rnd, LAV, INK, 4)
    # body
    rell(d, 335, 400 + OY, 212, 138, rnd, body, INK, 6)
    # heart on the flank
    hx, hy = 290, 400 + OY
    d.polygon([(hx, hy + 30), (hx - 34, hy - 2), (hx - 26, hy - 22), (hx - 10, hy - 26), (hx, hy - 12),
               (hx + 10, hy - 26), (hx + 26, hy - 22), (hx + 34, hy - 2)], fill=PINK, outline=INK)
    # mane (behind head)
    for i, (cx, cy) in enumerate([(445, 120), (410, 175), (392, 238), (398, 300), (425, 352)]):
        rell(d, cx, cy + OY, 48, 46, rnd, [PINK, PURPLE, BLUE, PINK, PURPLE][i], INK, 4)
    # neck + head
    d.polygon([(420, 330 + OY), (470, 160 + OY), (610, 200 + OY), (570, 400 + OY)], fill=body)
    rell(d, 548, 205 + OY, 138, 130, rnd, body, INK, 6)
    # ear
    blob(d, [(470, 105 + OY), (492, 10 + OY), (545, 92 + OY)], body, INK, 5)
    blob(d, [(486, 92 + OY), (496, 42 + OY), (527, 88 + OY)], PINK, None, 0)
    # horn
    horn = [(560, 92 + OY), (626, 88 + OY), (620, -48 + OY)]
    blob(d, horn, YELLOW, INK, 5)
    for k in range(1, 4):
        y = 88 + OY - k * 34
        d.line([(568 + k * 13, y + 6), (624 - k * 2, y - 8)], fill=(230, 160, 60), width=5)
    # forelock
    rell(d, 520, 92 + OY, 40, 30, rnd, PURPLE, INK, 4)
    rell(d, 580, 82 + OY, 30, 24, rnd, PINK, INK, 4)
    # snout + LED mouth window
    rell(d, 612, 282 + OY, 112, 80, rnd, (255, 232, 243), INK, 5)
    cell = 9
    mx, my = 612 - 13 * cell / 2, 284 + OY - 8 * cell / 2 + 6
    rbox(d, (mx - 9, my - 9, mx + 13 * cell + 9, my + 8 * cell + 2), 12, rnd, (30, 24, 40), INK, 3)
    draw_matrix(d, mx, my, icon, cell, glow=False)
    # eye + cheek
    d.ellipse((520, 160 + OY, 546, 196 + OY), fill=INK)
    d.ellipse((527, 166 + OY, 536, 176 + OY), fill=WHITE)
    for k in range(3):
        a = math.radians(-150 + k * 30)
        d.line([(533 + 16 * math.cos(a), 168 + OY + 16 * math.sin(a)),
                (533 + 30 * math.cos(a), 168 + OY + 30 * math.sin(a))], fill=INK, width=4)
    d.ellipse((470, 226 + OY, 516, 254 + OY), fill=(255, 182, 210))
    img = felt(img, 12)
    if s != 1.0:
        img = img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)
    return img


def headers(d, x0, x1, y, rnd, n=None):
    """A row of header pins."""
    k = 0
    x = x0
    while x < x1:
        d.rectangle((x, y, x + 9, y + 14), fill=(30, 30, 36))
        x += 15
        k += 1


@lru_cache(None)
def unoq(s=1.0):
    w, h = 460, 290
    img = sprite(w, h)
    d = ImageDraw.Draw(img)
    rnd = random.Random(21)
    rbox(d, (6, 6, w - 7, h - 7), 20, rnd, (38, 150, 160), INK, 5)
    for (x, y) in [(30, 30), (w - 30, 30), (30, h - 30), (w - 30, h - 30)]:
        d.ellipse((x - 9, y - 9, x + 9, y + 9), fill=(250, 245, 230), outline=INK, width=2)
    headers(d, 70, w - 70, 16, rnd)
    headers(d, 110, w - 60, h - 32, rnd)
    rbox(d, (-4, 110, 34, 160), 8, rnd, (200, 205, 215), INK, 3)  # USB-C
    rbox(d, (54, 60, 184, 190), 10, rnd, (36, 36, 46), INK, 3)
    draw_text(d, 119, 98, "Linux", "bold", 26, WHITE, center=True)
    draw_text(d, 119, 130, "A53 · 4GB", "bold", 18, (190, 190, 210), center=True)
    rbox(d, (200, 72, 280, 152), 8, rnd, (36, 36, 46), INK, 3)
    draw_text(d, 240, 98, "STM32", "bold", 18, WHITE, center=True)
    rbox(d, (300, 60, 300 + 13 * 10 + 14, 60 + 8 * 10 + 14), 6, rnd, (26, 22, 36), INK, 3)
    draw_matrix(d, 307, 67, "happy", 10, glow=False)
    draw_text(d, 300, 168, "13×8 LEDs", "bold", 18, WHITE)
    draw_text(d, 56, 202, "Arduino Uno Q", "title", 34, WHITE)
    img = felt(img, 14)
    if s != 1.0:
        img = img.resize((int(w * s), int(h * s)), Image.LANCZOS)
    return img


@lru_cache(None)
def esp32(s=1.0):
    w, h = 420, 270
    img = sprite(w, h)
    d = ImageDraw.Draw(img)
    rnd = random.Random(31)
    rbox(d, (6, 6, w - 7, h - 7), 16, rnd, (52, 54, 70), INK, 5)
    headers(d, 40, w - 40, 16, rnd)
    headers(d, 40, w - 40, h - 32, rnd)
    rbox(d, (110, 50, 380, 200), 10, rnd, (196, 200, 212), INK, 4)
    for k in range(5):  # antenna zigzag
        x = 322 + k * 10
        d.line([(x, 64), (x, 110), (x + 5, 110), (x + 5, 64)], fill=(150, 120, 60), width=3)
    draw_text(d, 210, 116, "ESP32-S3", "bold", 30, INK, center=True)
    draw_text(d, 210, 156, "N16R8", "bold", 18, SOFT, center=True)
    rbox(d, (-4, 92, 34, 132), 7, rnd, (200, 205, 215), INK, 3)
    rbox(d, (-4, 150, 34, 190), 7, rnd, (200, 205, 215), INK, 3)
    for x in (52, 52):
        d.ellipse((x, 60, x + 30, 90), fill=(230, 230, 236), outline=INK, width=3)
    d.ellipse((52, 206, 82, 236), fill=(230, 230, 236), outline=INK, width=3)
    img = felt(img, 14)
    if s != 1.0:
        img = img.resize((int(w * s), int(h * s)), Image.LANCZOS)
    return img


@lru_cache(None)
def laptop(s=1.0, glow=False):
    w, h = 440, 320
    img = sprite(w, h)
    d = ImageDraw.Draw(img)
    rnd = random.Random(41)
    rbox(d, (50, 10, w - 50, 250), 18, rnd, (200, 196, 222), INK, 5)
    rbox(d, (70, 28, w - 70, 232), 10, rnd, (22, 25, 39), INK, 3)
    # dashboard-ish screen: waveform + pipeline blocks
    for i in range(40):
        x = 88 + i * 6.6
        a = 4 + 26 * abs(math.sin(i * 0.55)) * math.sin(math.pi * i / 40)
        d.line([(x, 90 - a), (x, 90 + a)], fill=(255, 126, 182), width=3)
    for i, c in enumerate([(110, 227, 143), (108, 184, 255), (177, 140, 255), (255, 209, 102)]):
        d.rounded_rectangle((90 + i * 66, 150, 140 + i * 66, 180), 6, fill=c)
    draw_text(d, 92, 196, "whisper.cpp", "mono", 18, (232, 234, 244))
    blob(d, rr_pts(10, 248, w - 10, 296, 16, rnd), (215, 210, 235), INK, 5)
    d.rounded_rectangle((w / 2 - 50, 262, w / 2 + 50, 276), 6, fill=(180, 174, 206))
    img = felt(img, 12)
    if s != 1.0:
        img = img.resize((int(w * s), int(h * s)), Image.LANCZOS)
    return img


@lru_cache(None)
def phone(badge=True, rec=False, toast="", s=1.0):
    w, h = 380, 740
    img = sprite(w, h)
    d = ImageDraw.Draw(img)
    rnd = random.Random(51)
    rbox(d, (6, 6, w - 7, h - 7), 50, rnd, (60, 52, 78), INK, 5)
    # screen gradient (from the app's CSS)
    scr = Image.new("RGB", (w - 44, h - 70))
    a = np.linspace(0, 1, scr.height)[:, None, None]
    c1, c2, c3 = np.array(BLUSH), np.array(LAV), np.array(SKY)
    grad = np.where(a < 0.45, c1 + (c2 - c1) * (a / 0.45), c2 + (c3 - c2) * ((a - 0.45) / 0.55))
    grad = np.repeat(grad, scr.width, axis=1).astype(np.uint8)
    mask = Image.new("L", scr.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, scr.width - 1, scr.height - 1), 34, fill=255)
    img.paste(Image.fromarray(grad), (22, 34), mask)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((w / 2 - 50, 44, w / 2 + 50, 56), 6, fill=(60, 52, 78))
    draw_text(d, w / 2, 76, "Betty", "title", 44, INK, center=True)
    draw_text(d, w / 2, 134, "who do you want to talk to?", "body", 19, SOFT, center=True)
    for i, (name, col) in enumerate([("Mommy", PINK), ("Jakey", PURPLE)]):
        x0 = 44 + i * 152
        rbox(d, (x0, 178, x0 + 140, 330), 22, rnd, col, INK, 3)
        rbox(d, (x0 + 14, 192, x0 + 64, 242), 14, rnd, (255, 255, 255, 110), None, 0)
        draw_text(d, x0 + 39, 196, name[0], "bold", 30, WHITE, center=True)
        draw_text(d, x0 + 16, 280, name, "bold", 26, WHITE)
        if name == "Jakey" and badge:
            rbox(d, (x0 + 74, 192, x0 + 132, 220), 12, rnd, WHITE, None, 0)
            draw_text(d, x0 + 103, 194, "NEW", "bold", 17, (224, 69, 123), center=True)
    # a message row
    rbox(d, (44, 360, w - 44, 420), 18, rnd, (255, 255, 255), None, 0)
    d.ellipse((58, 372, 94, 408), fill=PURPLE)
    d.polygon([(71, 381), (71, 399), (85, 390)], fill=WHITE)
    for i in range(20):
        a = 4 + 12 * abs(math.sin(i * 0.9))
        d.line([(108 + i * 9, 390 - a), (108 + i * 9, 390 + a)], fill=(200, 180, 230), width=4)
    # big record button
    cx, cy = w / 2, h - 150
    col = (255, 59, 59) if rec else (255, 79, 147)
    if rec:
        d.ellipse((cx - 92, cy - 92, cx + 92, cy + 92), fill=(255, 190, 190))
    d.ellipse((cx - 72, cy - 72, cx + 72, cy + 72), fill=col, outline=INK, width=4)
    d.ellipse((cx - 22, cy - 22, cx + 22, cy + 22), fill=WHITE)
    draw_text(d, cx, cy + 82, "tap to record" if not rec else "recording… tap to stop", "bold", 19, INK, center=True)
    if toast:
        rbox(d, (60, 470, w - 60, 524), 20, rnd, (76, 209, 122), INK, 3)
        draw_text(d, w / 2, 480, toast, "bold", 24, WHITE, center=True)
    img = felt(img, 10)
    if s != 1.0:
        img = img.resize((int(w * s), int(h * s)), Image.LANCZOS)
    return img


@lru_cache(None)
def kid(s=1.0):
    w, h = 300, 460
    img = sprite(w, h)
    d = ImageDraw.Draw(img)
    rnd = random.Random(61)
    skin = (255, 214, 186)
    # body
    blob(d, [(70, 440), (90, 250), (210, 250), (230, 440)], (130, 196, 255), INK, 5)
    d.polygon([(150, 300), (158, 322), (182, 322), (163, 336), (170, 360), (150, 345), (130, 360),
               (137, 336), (118, 322), (142, 322)], fill=YELLOW, outline=INK)
    rbox(d, (40, 262, 80, 400), 20, rnd, skin, INK, 4)
    rbox(d, (220, 262, 260, 400), 20, rnd, skin, INK, 4)
    # head
    rell(d, 150, 160, 88, 92, rnd, (120, 80, 60), INK, 5)  # hair back
    rell(d, 150, 176, 76, 78, rnd, skin, INK, 5)
    rell(d, 150, 106, 80, 34, rnd, (120, 80, 60), None, 0)
    d.ellipse((118, 168, 132, 184), fill=INK)
    d.ellipse((168, 168, 182, 184), fill=INK)
    d.ellipse((100, 196, 124, 210), fill=(255, 170, 190))
    d.ellipse((176, 196, 200, 210), fill=(255, 170, 190))
    d.ellipse((134, 204, 166, 228), fill=(180, 60, 90), outline=INK, width=3)  # talking mouth
    img = felt(img, 12)
    if s != 1.0:
        img = img.resize((int(w * s), int(h * s)), Image.LANCZOS)
    return img


@lru_cache(None)
def cloud():
    w, h = 380, 210
    img = sprite(w, h)
    d = ImageDraw.Draw(img)
    rnd = random.Random(71)
    parts = [(110, 120, 80, 62), (190, 88, 90, 72), (275, 118, 82, 62), (190, 140, 150, 52)]
    for cx, cy, rx, ry in parts:
        rell(d, cx, cy, rx, ry, rnd, WHITE, INK, 5)
    for cx, cy, rx, ry in parts:
        rell(d, cx, cy, rx - 6, ry - 6, rnd, WHITE, None, 0)
    draw_text(d, 190, 82, "MQTT broker", "title", 32, INK, center=True)
    draw_text(d, 190, 128, "test.mosquitto.org", "mono", 19, SOFT, center=True)
    return felt(img, 8)


@lru_cache(None)
def envelope():
    w, h = 130, 92
    img = sprite(w, h)
    d = ImageDraw.Draw(img)
    rnd = random.Random(81)
    rbox(d, (4, 4, w - 5, h - 5), 8, rnd, (255, 236, 246), INK, 4)
    d.line([(6, 8), (w / 2, h * 0.58), (w - 6, 8)], fill=INK, width=4, joint="curve")
    hx, hy = w / 2, h * 0.62
    d.polygon([(hx, hy + 14), (hx - 15, hy), (hx - 11, hy - 9), (hx - 4, hy - 10), (hx, hy - 5),
               (hx + 4, hy - 10), (hx + 11, hy - 9), (hx + 15, hy)], fill=HOTPINK)
    return felt(img, 10)


@lru_cache(None)
def star(color=YELLOW, r=34, seed=0):
    img = sprite(2 * r + 12, 2 * r + 12)
    d = ImageDraw.Draw(img)
    c = r + 6
    pts = []
    for i in range(10):
        rr = r if i % 2 == 0 else r * 0.45
        a = -math.pi / 2 + i * math.pi / 5
        pts.append((c + rr * math.cos(a), c + rr * math.sin(a)))
    blob(d, pts, color, INK, 3)
    return felt(img, 10)


@lru_cache(None)
def heart(color=PINK, r=30):
    img = sprite(2 * r + 12, 2 * r + 12)
    d = ImageDraw.Draw(img)
    c = r + 6
    pts = [(c + r * 16 * math.sin(t) ** 3 / 17, c - r * (13 * math.cos(t) - 5 * math.cos(2 * t)
            - 2 * math.cos(3 * t) - math.cos(4 * t)) / 17) for t in np.linspace(0, 2 * math.pi, 60)]
    blob(d, pts, color, INK, 3)
    return felt(img, 10)


@lru_cache(None)
def chip(title, sub, color, w=232, h=156, seed=0):
    img = sprite(w, h)
    d = ImageDraw.Draw(img)
    rbox(d, (4, 4, w - 5, h - 5), 22, random.Random(seed), color, INK, 4)
    img = felt(img, 12)
    d = ImageDraw.Draw(img)
    ts = 31
    while tlen(title, "title", ts) > w - 24:
        ts -= 1
    draw_text(d, w / 2, 16 + (31 - ts) / 2, title, "title", ts, INK, center=True)
    for i, l in enumerate(wrap(sub, "body", 21, w - 30)):
        draw_text(d, w / 2, 70 + i * 27, l, "body", 21, INK, center=True)
    return img


@lru_cache(None)
def token(t, color):
    f = font("mono", 40)
    w = int(f.getlength(t) + 34)
    img = sprite(w, 76)
    d = ImageDraw.Draw(img)
    rbox(d, (3, 3, w - 4, 72), 12, random.Random(len(t)), color, INK, 3)
    img = felt(img, 10)
    d = ImageDraw.Draw(img)
    draw_text(d, w / 2, 12, t, "mono", 40, INK, center=True)
    return img


@lru_cache(None)
def header(n, title):
    f = 44
    tw = tlen(title, "title", f)
    w, h = int(tw + 130), 86
    img = sprite(w, h)
    d = ImageDraw.Draw(img)
    rbox(d, (4, 4, w - 5, h - 5), 20, random.Random(n), WHITE, INK, 4)
    img = felt(img, 10)
    d = ImageDraw.Draw(img)
    d.ellipse((18, 15, 74, 71), fill=HOTPINK, outline=INK, width=3)
    draw_text(d, 46, 18, str(n), "title", 36, WHITE, center=True)
    draw_text(d, 92, 10, title, "title", f, INK)
    return img


@lru_cache(None)
def caption(text):
    return card(1780 if tlen(text, "bold", 30) > 1700 else int(tlen(text, "bold", 30) + 70),
                [("cap", text)], bg=CREAM, seed=len(text), pad=16, radius=16, grain=8)


@lru_cache(None)
def emoji_unicorn(size=110):
    try:
        f = ImageFont.truetype(EMOJI, 160)
        img = sprite(200, 200)
        ImageDraw.Draw(img).text((100, 100), "🦄", font=f, embedded_color=True, anchor="mm")
        img = img.crop(img.getbbox())
        return img.resize((size, int(size * img.height / img.width)), Image.LANCZOS)
    except Exception:
        return star(PURPLE, size // 2)


@lru_cache(None)
def plush_panel(w, h, label):
    img = sprite(w, h)
    d = ImageDraw.Draw(img)
    rnd = random.Random(91)
    rbox(d, (6, 6, w - 7, h - 7), 60, rnd, (255, 218, 234), INK, 5, noise=3)
    pts = rr_pts(30, 30, w - 31, h - 31, 44, rnd, 1.2, 14)
    for i in range(0, len(pts) - 1, 2):  # stitches
        d.line([pts[i], pts[i + 1]], fill=(214, 120, 170), width=4)
    img = felt(img, 22)
    d = ImageDraw.Draw(img)
    if label:
        draw_text(d, 62, 44, label, "hand", 32, (176, 70, 130))
    return img


# ---------------------------------------------------------------- background
@lru_cache(None)
def background():
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    t = (x / W) * 0.6 + (y / H) * 0.4
    c1, c2, c3 = [np.array(c, np.float32) for c in ((255, 232, 243), (238, 230, 255), (226, 244, 255))]
    t3 = t[..., None]
    img = np.where(t3 < 0.5, c1 + (c2 - c1) * (t3 / 0.5), c2 + (c3 - c2) * ((t3 - 0.5) / 0.5))
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 1, (H // 2, W // 2)).astype(np.float32)
    nimg = Image.fromarray(((noise * 30) + 128).clip(0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
    n = (np.asarray(nimg, np.float32) - 128) / 128
    img = img * (1 + n[..., None] * 0.035)
    # paper fibres
    bg = Image.fromarray(img.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(bg)
    r = random.Random(4)
    for _ in range(900):
        x0, y0 = r.uniform(0, W), r.uniform(0, H)
        a = r.uniform(0, math.pi)
        L = r.uniform(6, 22)
        c = r.choice([(255, 255, 255), (220, 205, 230)])
        d.line([(x0, y0), (x0 + L * math.cos(a), y0 + L * math.sin(a))], fill=c, width=1)
    # soft vignette
    vig = np.clip(1 - 0.10 * (((x - W / 2) / (W / 2)) ** 2 + ((y - H / 2) / (H / 2)) ** 2), 0, 1)
    out = np.asarray(bg, np.float32) * vig[..., None]
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


# ---------------------------------------------------------------- placing cut-outs
_shadow = {}


def shadow_of(im):
    k = id(im)
    if k in _shadow and _shadow[k][0] is im:
        return _shadow[k][1]
    pad = 18
    a = im.split()[3]
    sh = Image.new("L", (im.width + 2 * pad, im.height + 2 * pad), 0)
    sh.paste(a.point(lambda v: int(v * 0.30)), (pad, pad))
    sh = sh.filter(ImageFilter.GaussianBlur(7))
    _shadow[k] = (im, sh)
    return sh


def jitter(key, f, amp):
    amp *= SHAKE
    if not amp:
        return 0.0, 0.0, 0.0
    r = random.Random(zlib.crc32(key.encode()) * 1000003 + f)
    return r.uniform(-2.6, 2.6) * amp, r.uniform(-2.6, 2.6) * amp, r.uniform(-0.55, 0.55) * amp


def place(c, im, cx, cy, key, f, rot=0.0, scale=1.0, amp=1.0, shadow=True):
    dx, dy, dr = jitter(key, f, amp)
    if scale != 1.0:
        im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.BILINEAR)
    ang = rot + dr
    cx, cy = cx + dx, cy + dy
    if shadow:
        sh = shadow_of(im).rotate(ang, resample=Image.BICUBIC, expand=True)
        x, y = int(cx - sh.width / 2) + 8, int(cy - sh.height / 2) + 11
        c.paste(SHADOW, (x, y, x + sh.width, y + sh.height), sh)
    r = im.rotate(ang, resample=Image.BICUBIC, expand=True)
    x, y = int(cx - r.width / 2), int(cy - r.height / 2)
    c.paste(r, (x, y), r)


POP = [0.45, 0.8, 1.08, 0.97]


def ease(u):
    return 1 - (1 - u) ** 3


def show(c, f, t, im, x, y, key, t0=0.0, rot=0.0, anim="pop", amp=1.0, top=False, shadow=True):
    """Show a cut-out from scene time t0 on. y is the centre (or the top if top=True)."""
    if t < t0 - 1e-6:
        return False
    if top:
        y = y + im.height / 2
    k = int(round((t - t0) * FPS))
    scale = 1.0
    if anim == "pop" and k < len(POP):
        scale = POP[k]
    elif anim in ("left", "right", "drop") and k < 6:
        u = 1 - ease(k / 6)
        if anim == "left":
            x -= u * 1100
        elif anim == "right":
            x += u * 1100
        else:
            y -= u * 800
            rot += u * 12
    place(c, im, x, y, key, f, rot, scale, amp, shadow)
    return True


def bez(p0, p1, p2, n=40):
    return [((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0],
             (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1]) for t in np.linspace(0, 1, n)]


def arrow(d, pts, f, key, color=INK, width=6, progress=1.0, dashed=False, heads=(False, True)):
    """Hand-drawn arrow along a polyline (pass 3 points for a curve)."""
    if progress <= 0:
        return
    if len(pts) == 3:
        pts = bez(*pts)
    elif len(pts) == 2:
        pts = [(pts[0][0] + (pts[1][0] - pts[0][0]) * t, pts[0][1] + (pts[1][1] - pts[0][1]) * t)
               for t in np.linspace(0, 1, 30)]
    r = random.Random(zlib.crc32(key.encode()) + f)
    ox, oy = r.uniform(-2, 2) * SHAKE, r.uniform(-2, 2) * SHAKE
    pts = [(x + ox + r.uniform(-0.8, 0.8) * SHAKE, y + oy + r.uniform(-0.8, 0.8) * SHAKE) for x, y in pts]
    n = max(2, int(len(pts) * min(1.0, progress)))
    pts = pts[:n]
    if dashed:
        for i in range(0, n - 1, 2):
            d.line([pts[i], pts[i + 1]], fill=color, width=width)
    else:
        d.line(pts, fill=color, width=width, joint="curve")

    def head(tip, prev):
        a = math.atan2(tip[1] - prev[1], tip[0] - prev[0])
        L = 26
        d.polygon([tip, (tip[0] - L * math.cos(a - 0.45), tip[1] - L * math.sin(a - 0.45)),
                   (tip[0] - L * math.cos(a + 0.45), tip[1] - L * math.sin(a + 0.45))], fill=color)
    if progress >= 1.0:
        if heads[1]:
            head(pts[-1], pts[-4])
        if heads[0]:
            head(pts[0], pts[3])


def point_on(pts, u):
    if len(pts) == 3:
        pts = bez(*pts, n=60)
    i = min(len(pts) - 1, int(u * (len(pts) - 1)))
    return pts[i]


def wifi(d, x, y, f, key, color=PURPLE, facing=1):
    r = random.Random(zlib.crc32(key.encode()) + f)
    lit = (f // 3) % 4
    for k in range(3):
        rad = 30 + k * 26
        col = color if k < lit else (205, 190, 235)
        a0, a1 = (-50, 50) if facing > 0 else (130, 230)
        ox, oy = r.uniform(-1.5, 1.5) * SHAKE, r.uniform(-1.5, 1.5) * SHAKE
        d.arc((x - rad + ox, y - rad + oy, x + rad + ox, y + rad + oy), a0, a1, fill=col, width=9)


# ---------------------------------------------------------------- scenes
def scene_title(c, d, f, t):
    r = random.Random(1)
    for i in range(16):
        x, y = r.uniform(80, 1840), r.uniform(70, 1010)
        if 1000 < x < 1780 and 150 < y < 960:
            continue
        im = star(r.choice([YELLOW, TEAL, BLUE]), r.randint(22, 36)) if i % 2 else heart(r.choice([PINK, PURPLE]), r.randint(20, 30))
        show(c, f, t, im, x, y, f"conf{i}", 0.1 + i * 0.1, rot=r.uniform(-30, 30))
    show(c, f, t, unicorn(mouth_at(f, 1.2 < t < 2.4), 1.0), 560, 600, "uni", 0.0, rot=-3, anim="left")
    show(c, f, t, card(860, [("big", "Betty"), ("sub", "a walkie-talkie unicorn")], bg=WHITE, seed=2, pad=20),
         1390, 300, "title", 0.5, rot=2)
    show(c, f, t, card(860, [
        ("h2", "ME193 final project"),
        ("b", "A plushie friend for a kid: she carries voice messages to Mommy and Jakey and plays their replies."),
        ("b", "Her brain is a language model (Qwen2.5-1.5B) running entirely on the Arduino Uno Q sewn inside her. No cloud."),
    ], bg=LEMON, seed=3), 1390, 700, "info", 1.6, rot=-1.5)


def scene_hardware(c, d, f, t):
    show(c, f, t, plush_panel(1220, 800, ""), 650, 560, "panel", 0.0, amp=0.4, anim="none")
    show(c, f, t, unoq(0.92), 340, 315, "unoq", 0.2, rot=-2, anim="drop")
    show(c, f, t, card(520, [
        ("h", "Arduino Uno Q = brain"),
        ("s", "Linux side (Cortex-A53, 4 GB)"),
        ("b", "Python app + MQTT client"),
        ("b", "planner: instant rules + LLM (llama.cpp)"),
        ("b", "Piper text-to-speech"),
        ("b", "phone web app (HTTPS, port 7000)"),
        ("s", "STM32 side (talks over the Bridge)"),
        ("b", "13×8 LED matrix = her mouth"),
        ("b", "RGB status LEDs"),
    ], bg=MINT, seed=4), 340, 465, "unocard", 0.8, rot=1, top=True)
    show(c, f, t, esp32(0.92), 975, 315, "esp", 2.0, rot=2, anim="drop")
    show(c, f, t, card(500, [
        ("h", "ESP32-S3 = body"),
        ("s", "HTTP server on the same Wi-Fi"),
        ("b", "MAX98357A amp + 2\" speaker"),
        ("b", "INMP441 mic: records messages"),
        ("b", "MPU6050 IMU: tips & pickups"),
        ("b", "jingles; every clip auto-gained"),
    ], bg=SKY, seed=5), 975, 465, "espcard", 2.6, rot=-1, top=True)
    if t >= 3.6:
        wifi(d, 640, 300, f, "w1", facing=-1)
        wifi(d, 690, 300, f, "w2", facing=1)
    show(c, f, t, sticker("Wi-Fi · HTTP", bg=LAV, seed=6), 665, 400, "wifil", 3.6, rot=-4)
    show(c, f, t, sticker("inside the plushie", "hand", 30, bg=(255, 236, 246), color=(176, 70, 130), seed=70), 975, 830, "inl", 0.4, rot=-2)
    show(c, f, t, sticker("no wires between them!", "hand", 26, bg=WHITE, seed=7), 975, 895, "nowire", 4.0, rot=2)
    show(c, f, t, laptop(0.9), 1590, 300, "lap", 4.6, rot=-2, anim="right")
    show(c, f, t, card(540, [
        ("h", "Laptop helpers"),
        ("b", "listen.py: always-on mic, wake word \"Betty\""),
        ("b", "whisper.cpp speech-to-text (offline)"),
        ("b", "live debug dashboard (port 7077)"),
        ("b", "optional Kokoro voice"),
    ], bg=PEACH, seed=8), 1590, 465, "lapcard", 5.2, rot=1.5, top=True)


def scene_hear(c, d, f, t):
    show(c, f, t, kid(1.0), 210, 640, "kid", 0.1, anim="left")
    show(c, f, t, bubble("Betty, send Jakey a message!", 470, "down-left", seed=9, size=34), 380, 290, "kb", 0.6, rot=-2)
    if 1.0 <= t < 6.0:
        for k in range(3):
            if (f + k) % 3 != 0:
                rr = 40 + k * 32
                d.arc((300 - rr, 560 - rr, 300 + rr, 560 + rr), -40, 40, fill=PINK, width=8)
    show(c, f, t, laptop(0.85), 720, 450, "lap", 0.3, rot=1, anim="drop")
    show(c, f, t, card(660, [
        ("n", "the mic is always on: talking louder than the room starts a clip"),
        ("n", "whisper.cpp turns it into text, offline"),
        ("n", "wake word \"Betty\" found, then cut off"),
        ("n", "sends: \"send Jakey a message\""),
    ], bg=PEACH, seed=10), 720, 625, "steps", 1.2, rot=-1, top=True)
    show(c, f, t, unoq(0.85), 1610, 560, "unoq", 1.8, rot=2, anim="drop")
    show(c, f, t, sticker("inside Betty", "hand", 26, bg=WHITE, seed=11), 1610, 710, "inb", 2.0, rot=-3)
    show(c, f, t, cloud(), 1190, 240, "cloud", 2.4)
    direct = [(960, 520), (1180, 600), (1400, 560)]
    if t >= 2.6:
        arrow(d, direct, f, "a1", progress=(t - 2.6) / 0.8)
    show(c, f, t, sticker("direct: HTTPS POST /api/command (Wi-Fi)", "mono", 22, bg=LEMON, seed=12, w=370), 1230, 670, "dl", 3.0, rot=1)
    if t >= 3.0:
        arrow(d, [(920, 380), (960, 270), (1020, 250)], f, "a2", progress=(t - 3.0) / 0.5, dashed=True, color=SOFT)
        arrow(d, [(1360, 250), (1480, 300), (1550, 420)], f, "a3", progress=(t - 3.4) / 0.5, dashed=True, color=SOFT)
    show(c, f, t, sticker("backup: MQTT topic ME193/q/jake/cmd", "mono", 22, bg=LAV, seed=13), 1190, 410, "ml", 3.4, rot=-1)
    if 3.9 <= t < 5.0:
        x, y = point_on(direct, (t - 3.9) / 1.1)
        place(c, envelope(), x, y - 40, "env", f, rot=-8)
    if t >= 5.0:
        show(c, f, t, star(YELLOW, 40), 1500, 440, "ding", 5.0, rot=10)
        show(c, f, t, envelope(), 1720, 450, "env2", 5.0, rot=6)


STATIONS = [("sanitize", "ASCII only, max 300 chars", BLUSH), ("instant rule", "exact phrase? plan at once, no LLM", LEMON),
            ("safety guard", "refuses unsafe asks before the LLM", MINT), ("LLM", "Qwen2.5-1.5B on the Uno Q", LAV),
            ("grounding", "drops steps nobody asked for", SKY), ("validated plan", "checked again in Python", PEACH),
            ("skills", "run one by one", (255, 205, 225))]


def scene_plan(c, d, f, t):
    xs = [181 + i * 262 for i in range(7)]
    for i, (ti, sub, col) in enumerate(STATIONS):
        if i and t >= 0.2 + i * 0.25 + 0.3:
            arrow(d, [(xs[i - 1] + 118, 262), (xs[i] - 120, 262)], f, f"pa{i}", width=5)
    for i, (ti, sub, col) in enumerate(STATIONS):
        show(c, f, t, chip(ti, sub, col, seed=i), xs[i], 262, f"st{i}", 0.2 + i * 0.25, rot=(i % 3 - 1) * 1.5)
    if t >= 2.2:
        arrow(d, [(xs[1], 344), (967, 450), (xs[5], 344)], f, "bypass", color=HOTPINK, width=6,
              progress=(t - 2.2) / 0.6, dashed=True)
    show(c, f, t, sticker("\"send Jakey a message\" is exact: instant!", "bold", 24, bg=WHITE, color=HOTPINK, seed=14),
         967, 404, "byl", 2.6, rot=-1.5)
    panel = card(1070, [
        ("h2", "Any other wording: the LLM writes the plan"),
        ("m", "\"Betty, can you record something for Jakey?\""),
        ("s", "Qwen2.5-1.5B-Instruct · Q4_K_M · llama.cpp · 1024-token context · ~1.5 tokens/s"),
        ("gap", 104),
        ("b", "GBNF grammar: at every token, only legal JSON may come next"),
        ("b", "names can only be the current contacts: \"mommy\" | \"jakey\""),
    ], bg=WHITE, seed=15)
    py0 = 480
    if show(c, f, t, panel, 600, py0, "llm", 3.0, rot=0.5, top=True, amp=0.6):
        gy = py0 + panel.gaps[0] + 52
        toks = [('[["', LEMON), ("send", PINK), ('","', LEMON), ("jakey", (190, 160, 255)), ('"]]', LEMON)]
        x = 110
        for i, (tk, col) in enumerate(toks):
            im = token(tk, col)
            show(c, f, t, im, x + im.width / 2, gy, f"tok{i}", 3.9 + i * 0.6, rot=(i % 2 - 0.5) * 3)
            x += im.width + 14
        if t >= 3.9 and int(t * 4) % 2 == 0 and t < 6.9:
            draw_text(d, x + 10, gy - 30, "▌", "mono", 44, HOTPINK)
    show(c, f, t, matrix_sprite("thinking", 12), 1010, 690, "think", 3.2, rot=3)
    show(c, f, t, sticker("thinking…", "hand", 22, bg=LEMON, seed=16), 1010, 785, "thl", 3.3, rot=-3)
    show(c, f, t, card(700, [
        ("h2", "compact plan → full plan"),
        ("mc", "[[\"send\",\"jakey\"]]"),
        ("mc", "↓"),
        ("m", "{\"actions\": [{"),
        ("m", "    \"skill\": \"record_message\","),
        ("m", "    \"args\": {\"person\": \"jakey\"}"),
        ("m", "}]}"),
        ("s", "the compact form is ~4x fewer tokens than full JSON"),
    ], bg=MINT, seed=17), 1515, 480, "full", 6.6, rot=-1, top=True)


def scene_skills(c, d, f, t):
    talking = (0.5 <= t < 1.7) or (5.5 <= t < 7.6)
    cards = [
        [("h2", "Betty says"), ("q", "\"Starting recording now!\""), ("s", "Piper TTS → 16 kHz WAV → POST /play_wav → speaker")],
        [("h2", "♪ start jingle"), ("s", "POST /jingle?name=start on the ESP32")],
        [("h2", "she listens"), ("wave", 64), ("p", "records on her INMP441 mic"),
         ("s", "up to 30 s, stops after 3 s of quiet; the WAV goes back to the Uno Q")],
        [("h2", "♪ done jingle"), ("s", "POST /jingle?name=done")],
        [("h2", "Betty says"), ("q", "\"Nice! I'll send it to Jakey. If you want to record more, just say the command again!\"")],
    ]
    cols = [BLUSH, LEMON, SKY, LEMON, BLUSH]
    xs = [230 + i * 365 for i in range(5)]
    for i in range(1, 5):
        if t >= 0.3 + 1.25 * i:
            mx = (xs[i - 1] + xs[i]) / 2
            d.polygon([(mx - 10, 206), (mx + 13, 222), (mx - 10, 238)], fill=INK)
    for i, items in enumerate(cards):
        show(c, f, t, card(330, items, bg=cols[i], seed=20 + i), xs[i], 160, f"sk{i}", 0.3 + 1.25 * i,
             rot=(i % 2 - 0.5) * 2.5, top=True)
    icon = mouth_at(f, talking)
    show(c, f, t, matrix_sprite(icon, 30), 360, 745, "mx", 0.2, rot=-1.5)
    show(c, f, t, sticker("her mouth: the STM32's 13×8 LED matrix", "bold", 24, bg=WHITE, seed=26), 360, 915, "mxl", 0.4, rot=1)
    show(c, f, t, unicorn(icon, 0.5), 960, 790, "uni", 0.2, rot=2)
    if 3.0 <= t < 4.4:
        show(c, f, t, sticker(f"● REC  0:0{min(9, int((t - 3.0) * 5) + 1)}", "bold", 28, bg=WHITE, color=RED, seed=27),
             1140, 640, "rec", 3.0, rot=-3)
    show(c, f, t, card(560, [
        ("h2", "while she works"),
        ("b", "status LED: green = executing"),
        ("b", "mouth: happy at rest, a talking oval while she speaks"),
        ("b", "the message is saved in .betty_data/ on the Uno Q"),
    ], bg=MINT, seed=28), 1570, 790, "info", 1.0, rot=1.5)


def scene_phone(c, d, f, t):
    badge = t < 2.0
    rec = 3.1 <= t < 4.3
    toast = "Sent ✓" if 4.3 <= t < 5.6 else ""
    show(c, f, t, phone(badge, rec, toast), 390, 565, "phone", 0.1, rot=-3, anim="left")
    steps = [
        "Jakey opens https://<uno-q-ip>:7000. Betty serves the app herself, over HTTPS so the phone may use its mic.",
        "He taps his folder and hears the kid's new message.",
        "Big pink button: tap, talk, tap → Listen / Redo / Send.",
        "Betty plays a chime and says \"You have a new message from Jakey!\" (it waits until asked).",
        "Kid: \"Betty, play my messages\" → instant rule → play_new → \"Here's a message from Jakey!\" ▶",
    ]
    y = 160
    cols = [WHITE, BLUSH, LAV, LEMON, SKY]
    for i, s in enumerate(steps):
        im = numbered_card(1120, s, i + 1, cols[i], 30 + i)
        show(c, f, t, im, 1310, y, f"ps{i}", 0.5 + i * 1.3, rot=(i % 2 - 0.5) * 1.6, top=True)
        y += im.height + 16
    if 4.3 <= t < 5.4:
        x, yy = point_on([(560, 500), (700, 380), (840, 640)], (t - 4.3) / 1.1)
        place(c, envelope(), x, yy, "penv", f, rot=10)


@lru_cache(None)
def numbered_card(w, text, n, bg, seed):
    items = [("gap", 0)] * 0 + [("n", text)]
    im = card(w, items, bg=bg, seed=seed)
    if n == 1:
        return im
    # redraw the badge number
    d = ImageDraw.Draw(im)
    pad = 26
    cy = pad + 28 * 0.68
    d.ellipse((pad, cy - 19, pad + 38, cy + 19), fill=PURPLE, outline=INK, width=3)
    draw_text(d, pad + 19, cy - 17, str(n), "bold", 25, WHITE, center=True)
    return im


def scene_extras(c, d, f, t):
    xs = [330, 960, 1590]
    heads = [("IMU reactions", "fixed lines, no LLM, only while she's idle; the Uno Q polls the ESP32's /imu/events", LEMON),
             ("Chat", "spoken + published on MQTT topic jake; short (~12 words) to fit the time budget", BLUSH),
             ("Knows her limits", "tasks she can't do (weather, math, homework, internet…) are refused by guard.py before the LLM runs", SKY)]
    for i, (h, s, col) in enumerate(heads):
        show(c, f, t, card(590, [("h2", h), ("s", s)], bg=col, seed=40 + i, min_h=770), xs[i], 160, f"ex{i}",
             0.1 + i * 0.15, rot=(i - 1) * 1.2, top=True)
    # IMU
    show(c, f, t, unicorn("happy", 0.36), 250, 470, "tip", 0.5, rot=-80)
    show(c, f, t, bubble("Weee!", 200, "left", seed=41, size=40), 470, 440, "weee", 0.9, rot=-4)
    show(c, f, t, sticker("tipped over", "bold", 22, bg=WHITE, seed=42), 250, 600, "tipl", 0.7, rot=2)
    show(c, f, t, unicorn("happy", 0.32), 220, 760, "pick", 1.6, rot=6)
    show(c, f, t, bubble("Can I have a hug?", 250, "left", seed=43, size=32), 455, 730, "hug", 2.0, rot=3)
    show(c, f, t, sticker("picked up", "bold", 22, bg=WHITE, seed=44), 220, 880, "pickl", 1.8, rot=-2)
    if t >= 1.6:
        arrow(d, [(110, 860), (110, 740)], f, "up", width=6, color=HOTPINK)
    # chat
    show(c, f, t, bubble("Betty, how are you?", 420, "down-left", seed=45, size=32, fk="body"), 960, 430, "q1", 1.0)
    show(c, f, t, card(530, [("m", "[[\"chat\",\"I'm great! I love talking with you.\"]]")], bg=WHITE, seed=46, pad=18),
         960, 590, "j1", 1.6, rot=-1)
    show(c, f, t, bubble("I'm great! I love talking with you.", 460, "down-right", seed=47, size=32), 960, 770, "a1", 2.2, rot=1)
    # limits
    show(c, f, t, bubble("Betty, what's the weather?", 440, "down-left", seed=48, size=32, fk="body"), 1590, 430, "q2", 2.4)
    show(c, f, t, card(530, [("m", "guard.py: \"weather\" is on the can't-do list → refusal, the LLM never runs")],
                       bg=WHITE, seed=49, pad=18), 1590, 600, "j2", 3.0, rot=1)
    show(c, f, t, matrix_sprite("confused", 9), 1420, 800, "conf", 3.5, rot=-3)
    show(c, f, t, bubble("I can't do that one. But I can send a message, play your messages, or play a song!", 330,
                         "left", seed=50, size=24), 1680, 800,
         "a2", 3.7, rot=2)


def scene_outro(c, d, f, t):
    show(c, f, t, plush_panel(1110, 420, "inside Betty"), 1300, 545, "panel", 0.0, amp=0.4, anim="none")
    show(c, f, t, laptop(0.62), 290, 330, "lap", 0.1, anim="pop")
    show(c, f, t, sticker("laptop: ears (whisper.cpp) + debug dashboard", "bold", 21, bg=PEACH, seed=60, w=330),
         290, 480, "lapl", 0.3)
    show(c, f, t, cloud(), 760, 170, "cloud", 0.4)
    show(c, f, t, unoq(0.72), 1010, 540, "unoq", 0.5, rot=-1)
    show(c, f, t, sticker("Uno Q: rules + LLM, voice, mailbox, mouth", "bold", 21, bg=MINT, seed=61, w=330),
         1010, 685, "unol", 0.7, rot=1)
    show(c, f, t, esp32(0.72), 1590, 540, "esp", 0.8, rot=1)
    show(c, f, t, sticker("ESP32-S3: speaker, mic, IMU", "bold", 21, bg=SKY, seed=62), 1590, 685, "espl", 1.0, rot=-1)
    show(c, f, t, phone(False, False, "", 0.36), 290, 800, "ph", 1.1, rot=-4)
    show(c, f, t, sticker("phone web app", "bold", 21, bg=BLUSH, seed=63), 470, 935, "phl", 1.2, rot=2)
    if t >= 1.3:
        p = (t - 1.3) / 0.6
        arrow(d, [(450, 380), (640, 470), (835, 520)], f, "o1", progress=p, heads=(False, True))
        arrow(d, [(420, 260), (520, 180), (575, 175)], f, "o2", progress=p, dashed=True, color=SOFT)
        arrow(d, [(940, 190), (1020, 260), (1015, 420)], f, "o3", progress=p, dashed=True, color=SOFT)
        arrow(d, [(1185, 540), (1300, 520), (1415, 540)], f, "o4", progress=p, heads=(True, True))
        arrow(d, [(400, 790), (650, 760), (850, 615)], f, "o5", progress=p, heads=(True, True))
    show(c, f, t, sticker("HTTPS /api/command", "mono", 20, bg=WHITE, seed=64), 600, 520, "e1", 1.8, rot=-6)
    show(c, f, t, sticker("MQTT ME193/q/jake/cmd", "mono", 20, bg=WHITE, seed=65), 450, 160, "e2", 1.8, rot=3)
    show(c, f, t, sticker("Wi-Fi HTTP", "mono", 20, bg=WHITE, seed=66), 1300, 470, "e3", 1.9)
    show(c, f, t, sticker("/play_wav /record /jingle /imu/events", "mono", 17, bg=WHITE, seed=67), 1300, 410, "e3b", 2.0, rot=-1)
    show(c, f, t, sticker("HTTPS :7000", "mono", 20, bg=WHITE, seed=68), 640, 720, "e4", 1.9, rot=-8)
    if t >= 2.6:
        tc = title_card()
        show(c, f, t, tc, 1300, 900, "end", 2.6, rot=-1.5)


@lru_cache(None)
def title_card():
    im = card(900, [("big", "Betty     "), ("sc", "ME193 · a walkie-talkie unicorn · her LLM runs on the Uno Q, no cloud")],
              bg=WHITE, seed=69, pad=14)
    e = emoji_unicorn(130)
    tw = tlen("Betty     ", "title", 150)
    x = int(450 + tlen("Betty", "title", 150) / 2 - tw / 2 + 40 + tlen("Betty", "title", 150) / 2)
    im.paste(e, (min(x, 900 - e.width - 30), 40), e)
    return im


SCENES = [  # (seconds, function, header number, header title, caption, caption start)
    (6.0, scene_title, None, None, "Named after Betty Shannon, mathematician (and Claude Shannon's wife).", 2.6),
    (9.0, scene_hardware, 1, "What's inside",
     "Betty's plans and words always come from the Uno Q; the laptop only helps her hear (and shows a live debug view).", 6.2),
    (8.0, scene_hear, 2, "She hears you",
     "While Betty is busy talking or recording, the laptop goes deaf, so she never hears herself.", 5.2),
    (9.5, scene_plan, 3, "She makes a plan (on the Uno Q)",
     "At ~1.5 tokens/s the compact plan fits her 15 s LLM budget; if time runs out, the rule parser plans instead.", 7.2),
    (8.5, scene_skills, 4, "Skills run: record_message(jakey)",
     "Each skill is a small Python function on the Uno Q; the ESP32 body plays the sound and records, over Wi-Fi HTTP.", 6.0),
    (8.5, scene_phone, 5, "Jakey answers from his phone",
     "A same-Wi-Fi demo: phone, laptop and both boards share one network. People can be added or removed in the app.", 7.0),
    (7.0, scene_extras, 6, "Little extras",
     "The GBNF grammar only allows her few harmless skills, so even the public MQTT broker can't make her do anything else.", 4.4),
    (5.5, scene_outro, 7, "The whole system", None, 0),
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
        show(c, fi, t, hd, 40 + hd.width / 2, 70, "hdr", 0.0, rot=-1, anim="none", amp=0.5)
    if cap and t >= cap_t0:
        cp = caption(cap)
        show(c, fi, t, cp, W / 2, H - 22 - cp.height / 2, "cap", cap_t0, rot=0.3, anim="none", amp=0.4)
    # stop-motion light flicker
    r = random.Random(fi * 31 + 7)
    if SHAKE:
        c = ImageEnhance.Brightness(c).enhance(1 + r.uniform(-0.012, 0.012) * SHAKE)
    return c


def _set_shake(v):
    global SHAKE
    SHAKE = v


def render_bytes(fi):
    return render(fi).tobytes()


def main():
    global SHAKE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "system_overview.mp4"))
    ap.add_argument("--still", type=float, help="write one PNG of the frame at this time (s) and exit")
    ap.add_argument("--shake", type=float, default=SHAKE, help="cut-out wobble, 0 = steady (default), 1 = original")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    SHAKE = a.shake
    if a.still is not None:
        fi = min(TOTAL - 1, int(round(a.still * FPS)))
        path = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"betty_still_{fi:04d}.png")
        render(fi).save(path)
        print(path)
        return
    print(f"{TOTAL} frames at {FPS} fps = {TOTAL / FPS:.1f} s -> {a.out}")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-vf", "fps=30", "-c:v", "libx264", "-preset", "slow", "-crf", "21",
           "-pix_fmt", "yuv420p", "-profile:v", "high", "-movflags", "+faststart", a.out]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with mp.Pool(a.jobs, initializer=_set_shake, initargs=(SHAKE,)) as pool:
        for i, b in enumerate(pool.imap(render_bytes, range(TOTAL), chunksize=4)):
            ff.stdin.write(b)
            if i % 50 == 0:
                print(f"  frame {i}/{TOTAL}", flush=True)
    ff.stdin.close()
    sys.exit(ff.wait())


if __name__ == "__main__":
    main()
