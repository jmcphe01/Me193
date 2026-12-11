"""Render the "How the Finger Lock works" explainer video (silent, captions burned in).

    my_env/bin/python movie/make_movie.py [--preview]     # --preview: PNG per scene, no video

Output: movie/finger_lock_explained.mp4 and movie/SCRIPT.md (the captions with
timestamps, to read as the voice-over). Style: cream background, hand-drawn wobble that
re-draws a few times a second (stop-motion look), blue titles, caption at the bottom.

Real data is used where it can be: the images come from data/, and the feature maps and
probabilities come from the trained model in finger_model.npz.
"""
import argparse
import math
import random
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fingernet_np import NumpyFingerNet, _avgpool_to4, _conv, _maxpool2  # noqa: E402

W, H, S = 1280, 720, 2          # output size, supersampling factor
FPS = 12
JITTER_EVERY = 2                # re-draw the wobble every N frames (6 per second)
WORDS_PER_SEC = 3.0             # speaking pace (words per second) used to time each step
PAUSE_SECONDS = 0.5             # extra time after each step
BG, BLUE, ORANGE, GREEN = (250, 243, 228), (46, 125, 208), (232, 90, 50), (46, 160, 90)
INK, GRAY, PANEL, SKIN = (50, 50, 50), (150, 150, 150), (253, 252, 250), (236, 196, 160)
FONT = "/System/Library/Fonts/Supplemental/Comic Sans MS.ttf"
FONT_B = "/System/Library/Fonts/Supplemental/Comic Sans MS Bold.ttf"
CLASS_NAMES = ["none", "1", "2", "3", "4", "5"]


def clip01(x):
    return max(0.0, min(1.0, x))


def seg(q, a, b):
    """progress of q within [a, b], 0..1"""
    return clip01((q - a) / (b - a))


def ease(q):
    return q * q * (3 - 2 * q)


def lerp(a, b, t):
    return a + (b - a) * t


def mix(c1, c2, t):
    return tuple(int(lerp(a, b, t)) for a, b in zip(c1, c2))


# ----------------------------------------------------------------- canvas ----
class Canvas:
    def __init__(self, jitter_seed):
        self.img = Image.new("RGB", (W * S, H * S), BG)
        self.d = ImageDraw.Draw(self.img)
        self.rng = random.Random(jitter_seed)
        self._fonts = {}

    def j(self, amt=1.2):
        return self.rng.uniform(-amt, amt)

    def font(self, size, bold=False):
        k = (size, bold)
        if k not in self._fonts:
            self._fonts[k] = ImageFont.truetype(FONT_B if bold else FONT, int(size * S))
        return self._fonts[k]

    def line(self, pts, color=INK, width=3, wob=1.2):
        p = [((x + self.j(wob)) * S, (y + self.j(wob)) * S) for x, y in pts]
        self.d.line(p, fill=color, width=int(width * S), joint="curve")

    def rect(self, x, y, w, h, fill=None, outline=INK, width=3, wob=1.2, radius=0):
        x0, y0, x1, y1 = x + self.j(wob), y + self.j(wob), x + w + self.j(wob), y + h + self.j(wob)
        x1, y1 = max(x0, x1), max(y0, y1)
        box = [x0 * S, y0 * S, x1 * S, y1 * S]
        if radius:
            self.d.rounded_rectangle(box, radius * S, fill=fill, outline=outline, width=int(width * S))
        else:
            self.d.rectangle(box, fill=fill, outline=outline, width=int(width * S))

    def circle(self, cx, cy, r, fill=None, outline=INK, width=3, wob=1.0):
        cx, cy = cx + self.j(wob), cy + self.j(wob)
        self.d.ellipse([(cx - r) * S, (cy - r) * S, (cx + r) * S, (cy + r) * S],
                       fill=fill, outline=outline, width=int(width * S))

    def text(self, x, y, s, size=28, color=INK, anchor="mm", bold=False):
        self.d.text((x * S, y * S), s.replace("→", "->"), font=self.font(size, bold), fill=color, anchor=anchor)

    def arrow(self, x0, y0, x1, y1, color=INK, width=4, head=14):
        self.line([(x0, y0), (x1, y1)], color, width)
        a = math.atan2(y1 - y0, x1 - x0)
        for da in (2.6, -2.6):
            self.line([(x1, y1), (x1 + head * math.cos(a + da), y1 + head * math.sin(a + da))], color, width)

    def paste(self, arr, x, y, w, h, outline=INK):
        """arr: HxW (gray) or HxWx3 uint8, nearest-neighbour scaled to w x h at (x, y)."""
        im = Image.fromarray(arr).convert("RGB").resize((int(w * S), int(h * S)), Image.NEAREST)
        self.img.paste(im, (int(x * S), int(y * S)))
        if outline:
            self.rect(x, y, w, h, outline=outline, width=2, wob=0.6)

    def panel(self, x, y, w, h, label=None):
        self.rect(x, y, w, h, fill=PANEL, outline=(190, 190, 190), width=3, wob=0.8)
        if label:
            self.text(x + w / 2, y - 24, label, 26)

    def hand(self, cx, cy, n, scale=1.0, alpha=1.0):
        """Simple hand with n fingers up (1: index ... 4: all four, 5: + thumb)."""
        col = mix((20, 20, 24), SKIN, alpha)
        s = scale
        self.rect(cx - 55 * s, cy - 10 * s, 110 * s, 95 * s, fill=col, outline=INK, width=3, radius=int(30 * s))
        heights = [95, 115, 105, 80]
        xs = [-48, -17, 14, 45]
        for i in range(4):
            x = cx + xs[i] * s - 13 * s
            if i < min(n, 4):
                self.rect(x, cy - 10 * s - heights[i] * s, 26 * s, heights[i] * s + 20 * s, fill=col, outline=INK,
                          width=3, radius=int(13 * s))
        if n >= 5:
            self.line([(cx - 55 * s, cy + 30 * s), (cx - 100 * s, cy - 20 * s)], INK, 3)
            self.rect(cx - 112 * s, cy - 50 * s, 26 * s, 70 * s, fill=col, outline=INK, width=3, radius=int(13 * s))

    def padlock(self, cx, cy, is_open, color=INK):
        self.rect(cx - 40, cy - 5, 80, 65, fill=(240, 200, 90), outline=color, width=4, radius=8)
        off = -28 if is_open else 0
        self.line([(cx - 24, cy - 5), (cx - 24, cy - 35 + off), (cx - 8, cy - 55 + off), (cx + 8, cy - 55 + off),
                   (cx + 24, cy - 35 + off), (cx + 24, cy - 5 if not is_open else cy - 22)], color, 5)

    def grid(self, x, y, vals, cell, fmt="{}", fills=None, size=None, outline=INK):
        r, c = len(vals), len(vals[0])
        for i in range(r):
            for k in range(c):
                f = fills[i][k] if fills else PANEL
                self.rect(x + k * cell, y + i * cell, cell, cell, fill=f, outline=outline, width=2, wob=0.5)
                if vals[i][k] is not None:
                    self.text(x + k * cell + cell / 2, y + i * cell + cell / 2, fmt.format(vals[i][k]),
                              size or int(cell * 0.45))


# -------------------------------------------------------------- real data ----
def load_context():
    ctx = {}
    net = NumpyFingerNet(ROOT / "finger_model.npz")
    ctx["net"] = net

    def pick(cls):
        files = sorted((ROOT / "data" / cls).glob("*.png"))
        return files[len(files) // 2]

    def img64(path):
        g = cv2.imread(str(path), 0)
        return g, cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA)

    ctx["gray128"], ctx["gray64"] = img64(pick("3"))
    ctx["samples"] = {c: img64(pick(c))[0] for c in CLASS_NAMES}
    x = ctx["gray64"].astype(np.float32)[None] / 255.0
    xs = (x - x.mean()) / (x.std(ddof=1) + 1e-4)
    p = net.p
    a1 = np.maximum(_conv(xs, p["w1"], p["b1"], 2), 0)
    ctx["maps1"] = _maxpool2(a1)                   # (8, 32, 32), what block 1 hands on
    ctx["probs"] = net.forward(ctx["gray64"].astype(np.float32) / 255.0)
    # 8x8 patch with the most contrast, for the "pixels are numbers" step
    best, pos = -1, (0, 0)
    for i in range(0, 56, 4):
        for k in range(0, 56, 4):
            s = ctx["gray64"][i:i + 8, k:k + 8].std()
            if s > best:
                best, pos = s, (i, k)
    ctx["patch_pos"] = pos
    return ctx


# ----------------------------------------------------------------- scenes ----
def digit_boxes(c, x, y, digits, shown, size=70):
    for i in range(3):
        c.rect(x + i * (size + 20), y, size, size, fill=PANEL, radius=10)
        if i < shown:
            c.text(x + i * (size + 20) + size / 2, y + size / 2, str(digits[i]), 44, BLUE, bold=True)


def scene_goal(c, step, q, ctx):
    if step == 0:
        # camera over a black plate with a hand
        c.rect(540, 150, 200, 50, fill=(200, 200, 200), radius=10)
        c.circle(640, 205, 22, fill=(90, 90, 90))
        c.text(640, 130, "camera", 26)
        for dx in (-70, 0, 70):
            c.line([(640 + dx * 0.3, 230), (640 + dx, 470)], (230, 200, 90), 2)
        c.rect(440, 470, 400, 110, fill=(25, 25, 28), radius=12)
        c.text(640, 610, "black plate", 26)
        c.hand(640, 520, 3, 0.85, ease(seg(q, 0, 0.4)))
    else:
        c.panel(100, 250, 220, 220)
        c.hand(210, 380, 3, 0.8)
        c.text(210, 225, "camera image", 24)
        if step == 1:
            c.arrow(330, 360, 450, 360)
            c.rect(460, 280, 260, 160, fill=(224, 236, 250), outline=BLUE, radius=14)
            c.text(590, 360, "neural network", 30, BLUE)
            t = ease(seg(q, 0.2, 0.7))
            if t > 0:
                c.arrow(730, 360, 830, 360)
                for i, nm in enumerate(["none", "1", "2", "3", "4", "5"]):
                    on = nm == "3"
                    c.rect(850, 195 + i * 56, 170, 46, fill=(255, 225, 210) if (on and t > 0.8) else PANEL,
                           outline=ORANGE if (on and t > 0.8) else INK, radius=8)
                    c.text(935, 218 + i * 56, nm, 28, ORANGE if (on and t > 0.8) else INK)
                c.text(935, 160, "6 possible answers", 24)
        else:
            c.arrow(330, 360, 400, 360)
            c.text(480, 360, "3 times", 30, BLUE, bold=True)
            c.text(740, 215, "code", 28)
            shown = int(seg(q, 0.0, 0.6) * 3.99)
            digit_boxes(c, 570, 250, [2, 5, 3], shown)
            c.arrow(840, 285, 940, 285) if q > 0.6 else None
            if q > 0.6:
                c.padlock(1040, 300, q > 0.8)
                c.text(1040, 400, "servo moves\nthe latch" if q > 0.8 else "", 24)


def scene_input(c, step, q, ctx):
    g128 = ctx["gray128"]
    if step == 0:
        c.panel(200, 170, 480, 360, "camera frame (640×480)")
        c.rect(300, 185, 280, 330, fill=(95, 95, 100), outline=GRAY, radius=6)   # inside of the box
        c.rect(330, 250, 220, 220, fill=(25, 25, 28), outline=INK, radius=6)       # black plate
        t = ease(seg(q, 0.2, 0.7))
        if t > 0:
            c.rect(318, 238, 244, 244, outline=GREEN, width=5)
            c.arrow(700, 360, 800, 360)
            c.text(960, 250, "crop to the plate", 26, GREEN)
            c.paste(g128, 840, 280, 200, 200)
    elif step == 1:
        col = np.stack([g128 * 1.0, g128 * 0.82, g128 * 0.7], axis=-1).clip(0, 255).astype(np.uint8)
        gray3 = np.stack([g128] * 3, axis=-1)
        t = ease(seg(q, 0.2, 0.8))
        mixed = (col * (1 - t) + gray3 * t).astype(np.uint8)
        c.paste(mixed, 480, 150, 320, 320)
        c.text(640, 520, "color  to  grayscale", 30, BLUE)
        c.text(640, 565, "one number per pixel instead of three", 24, GRAY)
    else:
        c.paste(ctx["gray64"], 90, 170, 320, 320)
        c.text(250, 520, "64 × 64 pixels", 28, BLUE)
        pi, pk = ctx["patch_pos"]
        cell = 320 / 64
        c.rect(90 + pk * cell, 170 + pi * cell, 8 * cell, 8 * cell, outline=ORANGE, width=3)
        t = ease(seg(q, 0.15, 0.6))
        if t > 0:
            c.arrow(440, 330, 540, 330, ORANGE)
            patch = ctx["gray64"][pi:pi + 8, pk:pk + 8]
            vis = int(t * 8.99)
            vals = [[int(patch[i, k]) if i < vis else None for k in range(8)] for i in range(8)]
            fills = [[(int(patch[i, k]),) * 3 if i < vis else PANEL for k in range(8)] for i in range(8)]
            fills = [[tuple(int(v) for v in f) for f in row] for row in fills]
            c.grid(560, 190, vals, 52, size=18, fills=fills)
            for i in range(vis):
                for k in range(8):
                    if patch[i, k] < 130:
                        c.text(560 + k * 52 + 26, 190 + i * 52 + 26, str(int(patch[i, k])), 18, (255, 255, 255))
            c.text(770, 160, "each pixel is a number, 0 (black) to 255 (white)", 22, ORANGE)


CONV_IN = [[0, 0, 9, 9, 9], [0, 1, 9, 9, 8], [1, 0, 9, 8, 9], [0, 0, 9, 9, 9], [0, 1, 8, 9, 9]]
CONV_F = [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]]


def conv_out(i, k):
    return sum(CONV_F[a][b] * CONV_IN[i + a][k + b] for a in range(3) for b in range(3))


def scene_conv(c, step, q, ctx):
    cell = 62
    ix, iy = 90, 200
    c.text(ix + 2.5 * cell, iy - 40, "input (5×5)", 26)
    fills = [[mix(PANEL, (90, 90, 100), v / 9) for v in row] for row in CONV_IN]
    textc = None
    c.grid(ix, iy, CONV_IN, cell, fills=fills, size=26)
    # re-draw numbers readable on dark cells
    for i in range(5):
        for k in range(5):
            if CONV_IN[i][k] > 5:
                c.text(ix + k * cell + cell / 2, iy + i * cell + cell / 2, str(CONV_IN[i][k]), 26, (255, 255, 255))
    fx, fy = 520, 200
    c.text(fx + 1.5 * cell, fy - 40, "filter (3×3 weights)", 26, BLUE)
    c.grid(fx, fy, CONV_F, cell, fills=[[(224, 236, 250)] * 3] * 3, size=28)
    ox, oy = 820, 200
    c.text(ox + 1.5 * cell, oy - 40, "output (3×3)", 26, ORANGE)

    # which output positions are done / current
    if step == 0:
        pos, done = None, 0
    elif step == 1:
        pos, done = (0, 0), 0 if q < 0.6 else 1
    elif step == 2:
        n = int(seg(q, 0, 0.95) * 9) + 1
        n = min(n, 9)
        pos, done = ((n - 1) // 3, (n - 1) % 3), n
    else:
        pos, done = None, 9
    for i in range(3):
        for k in range(3):
            idx = i * 3 + k
            has = idx < done
            v = conv_out(i, k)
            f = PANEL
            if has:
                f = mix(PANEL, (255, 190, 150), clip01(abs(v) / 27)) if v > 0 else (240, 240, 240)
            c.rect(ox + k * cell, oy + i * cell, cell, cell, fill=f, width=2, wob=0.5)
            if has:
                c.text(ox + k * cell + cell / 2, oy + i * cell + cell / 2, str(v), 26)
    if pos:
        pi, pk = pos
        c.rect(ix + pk * cell, iy + pi * cell, 3 * cell, 3 * cell, outline=ORANGE, width=5)
        terms = [f"({CONV_F[a][b]}×{CONV_IN[pi + a][pk + b]})" for a in range(3) for b in range(3)]
        c.text(640, 530, " + ".join(terms[:5]), 22)
        c.text(640, 562, " + ".join(terms[5:]) + f"  =  {conv_out(pi, pk)}", 22, ORANGE)
        c.arrow(ix + 5 * cell + 10, iy + 1.5 * cell, fx - 15, fy + 1.5 * cell, GRAY, 3)
        c.arrow(fx + 3 * cell + 10, fy + 1.5 * cell, ox - 15, oy + 1.5 * cell, GRAY, 3)
    if step == 3:
        c.text(ox + 1.5 * cell, oy + 3 * cell + 40, "large where the image\nhas a dark-to-bright edge", 24, ORANGE)
    if step == 4:
        c.rect(60, 120, 1160, 480, fill=BG, outline=BG, width=1, wob=0)
        t = ease(seg(q, 0, 0.8))
        n = int(t * 8.99) + 1
        for i in range(8):
            if i < n:
                c.rect(120, 130 + i * 58, 90, 48, fill=(224, 236, 250), outline=BLUE, width=2, radius=5)
                c.text(165, 154 + i * 58, f"filter {i + 1}", 20, BLUE)
                c.arrow(225, 154 + i * 58, 300, 154 + i * 58, GRAY, 2, 8)
                m = ctx["maps1"][i]
                m = (np.clip(m / (m.max() + 1e-6), 0, 1) * 255).astype(np.uint8)
                c.paste(m, 320, 130 + i * 58, 48, 48)
        c.text(780, 250, "8 filters  give  8 output maps", 34, BLUE)
        c.text(780, 320, "each filter has its own weights", 26)
        c.text(780, 365, "the same weights are used at every position", 26)
        c.text(780, 440, "(maps shown: real output from my trained network)", 20, GRAY)


def scene_relu(c, step, q, ctx):
    vals = [-27, -6, 12, 30, -18, 9, -3, 21]
    if step == 0:
        t = ease(seg(q, 0.25, 0.7))
        c.text(640, 175, "values from a convolution", 26)
        for i, v in enumerate(vals):
            c.rect(150 + i * 120, 200, 100, 70, fill=PANEL, radius=8)
            c.text(200 + i * 120, 235, str(v), 30, ORANGE if v < 0 else INK)
        c.arrow(640, 285, 640, 345, BLUE)
        c.text(640, 375, "ReLU:  max(0, value)", 30, BLUE)
        c.text(640, 430, "after ReLU", 26)
        for i, v in enumerate(vals):
            out = max(0, v)
            show = (v >= 0) or t > 0
            c.rect(150 + i * 120, 460, 100, 70, fill=PANEL if v >= 0 or t < 1 else (240, 240, 240), radius=8)
            c.text(200 + i * 120, 495, str(out if show else v), 30, ORANGE if (v < 0 and t >= 1) else INK)
    else:
        c.text(640, 200, "without ReLU:", 34, ORANGE, bold=True)
        c.text(640, 275, "layer 2( layer 1( x ) )  =  W2 · ( W1 · x )", 32)
        t = ease(seg(q, 0.2, 0.6))
        if t > 0:
            c.text(640, 345, "=  ( W2 · W1 ) · x", 32)
            c.text(640, 405, "one linear layer, however many layers are stacked", 28, ORANGE)
        t2 = ease(seg(q, 0.55, 0.9))
        if t2 > 0:
            c.text(640, 500, "ReLU between the layers prevents this reduction", 30, BLUE)


def scene_pool(c, step, q, ctx):
    if step == 0:
        grid = [[1, 3, 2, 0], [4, 6, 1, 1], [0, 2, 8, 5], [3, 1, 4, 7]]
        cell = 80
        gx, gy = 220, 190
        cols = [(255, 214, 190), (200, 225, 250), (205, 235, 205), (255, 240, 180)]
        fills = [[cols[(i // 2) * 2 + k // 2] for k in range(4)] for i in range(4)]
        c.grid(gx, gy, grid, cell, fills=fills, size=34)
        c.text(gx + 2 * cell, gy - 35, "4×4 input", 26)
        n = int(seg(q, 0.1, 0.9) * 4.99)
        c.arrow(gx + 4 * cell + 30, gy + 2 * cell, 780, gy + 2 * cell, BLUE)
        c.text(660, gy + 2 * cell - 30, "max of each 2×2", 22, BLUE)
        ox, oy = 810, gy + 80
        for b in range(4):
            bi, bk = b // 2, b % 2
            has = b < n
            c.rect(ox + bk * cell, oy + bi * cell, cell, cell, fill=cols[b] if has else PANEL, width=2)
            if has:
                m = max(grid[bi * 2 + a][bk * 2 + e] for a in range(2) for e in range(2))
                c.text(ox + bk * cell + cell / 2, oy + bi * cell + cell / 2, str(m), 34, ORANGE, bold=True)
        c.text(ox + cell, oy - 35, "2×2 output", 26)
    else:
        t = ease(seg(q, 0.1, 0.6))
        c.paste(ctx["gray64"], 200, 190, 256, 256)
        c.text(328, 160, "64 × 64", 28)
        c.arrow(480, 318, 600, 318, BLUE)
        c.text(540, 285, "pool", 24, BLUE)
        s = lerp(256, 128, t)
        c.paste(cv2.resize(ctx["gray64"], (32, 32), interpolation=cv2.INTER_AREA), 640, 190 + (256 - s) / 2, s, s)
        c.text(640 + s / 2, 160, "32 × 32" if t > 0.9 else "", 28)
        if q > 0.55:
            c.text(640, 520, "less computation, and a small shift\nin the hand changes the output less", 26, ORANGE)


def scene_network(c, step, q, ctx):
    # stage boxes: (x, label above, label below)
    stages = [(80, "input", "1 × 64 × 64", 150),
              (330, "block 1", "8 × 32 × 32", 120),
              (560, "block 2", "16 × 16 × 16", 95),
              (780, "block 3", "32 × 8 × 8", 70)]
    n_show = 4 if step >= 1 else int(1 + seg(q, 0, 0.9) * 3.99)
    for i, (x, top, bot, size) in enumerate(stages):
        if i >= n_show:
            break
        y = 330 - size / 2
        if i == 0:
            c.paste(ctx["gray64"], x, y, size, size)
        else:
            c.rect(x, y, size, size, fill=(224, 236, 250), outline=BLUE, radius=6)
        c.rect(x + 10, y - 10, size, size, fill=None, outline=BLUE if i else INK, width=2, radius=6) if i else None
        c.text(x + size / 2, y - 40, top, 24)
        c.text(x + size / 2, 330 + size / 2 + 35, bot, 20, GRAY)
        if i:
            c.arrow(stages[i - 1][0] + stages[i - 1][3] + 18, 330, x - 12, 330, GRAY, 3, 10)
    if step == 0:
        c.text(640, 560, "each block:  convolution,  then ReLU,  then max pooling", 28, BLUE)
    if step == 1:
        t = ease(seg(q, 0.1, 0.5))
        if t > 0:
            c.text(330 + 60, 545, "8", 40, ORANGE, bold=True)
            c.text(560 + 47, 545, "16", 40, ORANGE, bold=True)
            c.text(780 + 35, 545, "32", 40, ORANGE, bold=True)
            c.text(560, 610, "width = number of channels per layer", 26, ORANGE)
        t = ease(seg(q, 0.5, 0.95))
        if t > 0:
            c.line([(330, 175), (780 + 70, 175)], BLUE, 3)
            c.text(560, 140, "3 convolution layers + 1 linear layer  =  depth 4", 26, BLUE)
    if step == 2:
        c.rect(40, 90, 1200, 560, fill=BG, outline=BG, width=1, wob=0)
        c.paste(ctx["gray64"], 70, 250, 160, 160)
        c.text(150, 225, "input", 24)
        c.arrow(245, 330, 330, 330, GRAY, 3, 10)
        n = int(seg(q, 0.1, 0.9) * 8.99) + 1
        for i in range(8):
            if i < n:
                m = ctx["maps1"][i]
                m = (np.clip(m / (m.max() + 1e-6), 0, 1) * 255).astype(np.uint8)
                c.paste(m, 350 + (i % 4) * 150, 200 + (i // 4) * 160, 130, 130)
        c.text(640, 585, "block 1 output on this image: each map responds to different edges", 26, BLUE)
        c.text(640, 620, "(real output from my trained network)", 20, GRAY)
    if step == 3:
        c.text(560, 500, "", 20)
        t = ease(seg(q, 0.1, 0.7))
        if t > 0:
            for i, (x, _, _, size) in enumerate(stages[1:]):
                c.arrow(x + size / 2, 330 + size / 2 + 60, 560 + (i - 1) * 90, 515, ORANGE, 3, 10)
            c.rect(330, 525, 460, 55, fill=(255, 235, 220), outline=ORANGE, radius=8)
            c.text(560, 552, "each map averaged to 4×4:  896 numbers", 24, ORANGE)
    if step == 4:
        c.rect(40, 90, 1200, 560, fill=BG, outline=BG, width=1, wob=0)
        c.rect(70, 300, 330, 60, fill=(255, 235, 220), outline=ORANGE, radius=8)
        c.text(235, 330, "896 numbers", 28, ORANGE)
        c.arrow(410, 330, 520, 330)
        c.text(465, 295, "linear", 22, BLUE)
        t = ease(seg(q, 0.1, 0.5))
        c.text(640, 160, "6 scores", 26)
        t2 = ease(seg(q, 0.45, 0.95))
        probs = ctx["probs"]
        for i, nm in enumerate(CLASS_NAMES):
            y = 190 + i * 62
            c.rect(540, y, 140, 48, fill=PANEL, radius=8)
            c.text(610, y + 24, nm, 26)
            if t2 > 0:
                c.arrow(690, y + 24, 760, y + 24, GRAY, 2, 8)
                c.rect(770, y + 8, 3 + 380 * probs[i] * t2, 32, fill=ORANGE if i == int(probs.argmax()) else (190, 190, 190),
                       outline=INK, width=2, wob=0.5)
                c.text(780 + 380 * probs[i] * t2 + 25, y + 24, f"{probs[i] * t2:.2f}", 20, anchor="lm")
        if t2 > 0:
            c.text(960, 590, "softmax: scores → probabilities that add to 1", 24, BLUE)


def bars(c, x, y, w, h, probs, highlight=3, label=None):
    c.panel(x, y, w, h, label)
    bw = (w - 40) / 6
    for i, p in enumerate(probs):
        bh = (h - 90) * p
        c.rect(x + 20 + i * bw + 6, y + h - 50 - bh, bw - 12, bh, fill=ORANGE if i == highlight else (190, 190, 190),
               width=2, wob=0.5)
        c.text(x + 20 + i * bw + bw / 2, y + h - 25, CLASS_NAMES[i], 22)
        c.text(x + 20 + i * bw + bw / 2, y + h - 62 - bh, f"{p:.2f}", 18)


def scene_loss(c, step, q, ctx):
    p_after = float(ctx["probs"][3])
    before = [1 / 6] * 6
    after = list(ctx["probs"])
    if step in (0, 2):
        bars(c, 100, 170, 480, 320, before, label="before training")
        bars(c, 700, 170, 480, 320, after, label="after training")
        c.text(640, 525, "correct answer: 3", 26, ORANGE)
        if step == 2:
            t = ease(seg(q, 0.1, 0.5))
            if t > 0:
                c.text(340, 575, f"loss = -ln(0.17) = {-math.log(1 / 6):.2f}", 30, INK)
                c.text(940, 575, f"loss = -ln({p_after:.2f}) = {-math.log(max(p_after, 1e-9)):.2f}", 30, INK)
    else:
        c.text(640, 150, "loss = −ln( probability of the correct class )", 32, BLUE)
        ax, ay, aw, ah = 300, 190, 680, 300
        c.line([(ax, ay), (ax, ay + ah), (ax + aw, ay + ah)], INK, 3)
        c.text(ax + aw / 2, ay + ah + 36, "probability given to the correct class", 24)
        c.text(ax - 20, ay + ah / 2, "loss", 24, anchor="rm")
        pts = []
        t = seg(q, 0.05, 0.7)
        for k in range(1, 101):
            p = k / 100
            if p > 0.04 + t * 0.96:
                break
            pts.append((ax + p * aw, ay + ah - min(-math.log(p), 3.2) / 3.2 * ah))
        if len(pts) > 1:
            c.line(pts, ORANGE, 5)
        c.text(ax + aw + 10, ay + ah + 8, "1", 20, anchor="lm")
        if q > 0.75:
            c.text(640, 580, "close to 1: loss near 0.   close to 0: loss grows quickly", 26, ORANGE)


def scene_train(c, step, q, ctx):
    if step in (0, 1):
        labels = ["input", "layer 1", "layer 2", "layer 3", "linear", "loss"]
        for i, nm in enumerate(labels):
            x = 70 + i * 195
            last = i == len(labels) - 1
            c.rect(x, 300, 140, 80, fill=(255, 235, 220) if last else (224, 236, 250),
                   outline=ORANGE if last else BLUE, radius=10)
            c.text(x + 70, 340, nm, 26)
            if not last:
                c.arrow(x + 148, 340, x + 188, 340, BLUE if step == 0 else GRAY, 4, 12)
        if step == 0:
            c.text(640, 200, "forward: the input goes through the layers to give the loss", 28, BLUE)
            c.text(640, 480, "question: if a weight in layer 1 changes slightly, how much does the loss change?", 24, INK)
        else:
            n = int(seg(q, 0.05, 0.9) * 5.99) + 1
            c.text(640, 200, "backward: pass the slope back, layer by layer", 28, ORANGE)
            for i in range(5, 0, -1):
                if (6 - i) <= n:
                    x = 70 + i * 195
                    c.arrow(x - 8, 410, x - 48, 410, ORANGE, 5, 12)
            c.text(640, 480, "chain rule: slope of the loss =  product of the slopes of each step", 26, ORANGE)
            c.text(640, 530, "this is backpropagation", 26, BLUE)
    elif step == 2:
        c.text(640, 250, "gradient descent", 40, BLUE, bold=True)
        c.text(640, 340, "new weight  =  old weight  −  learning rate × gradient", 34)
        c.text(640, 420, "gradient > 0: the loss rises as the weight rises, so the weight decreases", 24, ORANGE)
        c.text(640, 460, "gradient < 0: the weight increases", 24, ORANGE)
    elif step == 3:
        ax, ay, aw, ah = 280, 150, 720, 340
        c.line([(ax, ay), (ax, ay + ah), (ax + aw, ay + ah)], INK, 3)
        c.text(ax + aw / 2, ay + ah + 36, "weight w", 24)
        c.text(ax - 15, ay + 40, "loss", 24, anchor="rm")
        pts = []
        for k in range(0, 101):
            w = -1 + k * 0.06
            L = (w - 2) ** 2 + 0.3
            pts.append((ax + (w + 1) / 6 * aw, ay + ah - L / 10 * ah))
        c.line(pts, GRAY, 4)
        lr, w = 0.25, -0.5
        ws = [w]
        for _ in range(8):
            w = w - lr * 2 * (w - 2)
            ws.append(w)
        pos = seg(q, 0.05, 0.95) * 8
        k = int(pos)
        f = pos - k
        k2 = min(k + 1, 8)
        cw = lerp(ws[k], ws[k2], ease(f))
        for j in range(k + 1):
            L = (ws[j] - 2) ** 2 + 0.3
            c.circle(ax + (ws[j] + 1) / 6 * aw, ay + ah - L / 10 * ah, 6, fill=BLUE, width=2)
        L = (cw - 2) ** 2 + 0.3
        c.circle(ax + (cw + 1) / 6 * aw, ay + ah - L / 10 * ah, 14, fill=ORANGE)
        c.text(640, 585, f"w = {cw:.2f}    loss = {L:.2f}    gradient = {2 * (cw - 2):.2f}", 28)
    else:
        c.text(640, 200, "I used AdamW", 36, BLUE, bold=True)
        c.text(640, 275, "a form of gradient descent that sets the step size per weight", 26)
        ax, ay, aw, ah = 340, 330, 600, 200
        c.line([(ax, ay), (ax, ay + ah), (ax + aw, ay + ah)], INK, 3)
        c.text(ax + aw / 2, ay + ah + 32, "training steps", 22)
        c.text(ax - 15, ay + 20, "learning rate", 22, anchor="rm")
        pts = []
        n = int(seg(q, 0, 0.9) * 100)
        for k in range(n + 1):
            t = k / 100
            v = (t / 0.3) if t < 0.3 else 0.5 * (1 + math.cos(math.pi * (t - 0.3) / 0.7))
            pts.append((ax + t * aw, ay + ah - v * (ah - 20)))
        if len(pts) > 1:
            c.line(pts, ORANGE, 5)
        c.text(640, 592, "the learning rate rises, then falls, over 40 epochs", 24, ORANGE)


def augment_img(g, rng):
    ang = rng.uniform(-20, 20)
    zoom = 1 + rng.uniform(-0.15, 0.15)
    M = cv2.getRotationMatrix2D((64, 64), ang, zoom)
    M[:, 2] += [rng.uniform(-19, 19), rng.uniform(-19, 19)]
    out = cv2.warpAffine(g, M, (128, 128), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.5:
        out = out[:, ::-1]
    out = out.astype(np.float32) * rng.uniform(0.75, 1.25) + rng.uniform(-20, 20)
    return np.clip(out, 0, 255).astype(np.uint8)


def scene_aug(c, step, q, ctx):
    if step < 2:
        rng = random.Random(5)
        g = ctx["gray128"]
        c.paste(g, 70, 270, 170, 170)
        c.text(155, 240, "recorded image", 22)
        c.arrow(250, 355, 310, 355, BLUE)
        total = 14
        shown = total if step == 1 else int(seg(q, 0.05, 0.95) * total)
        if step == 1:
            shown = total
        for i in range(total):
            im = augment_img(g, rng)
            if i < shown:
                c.paste(im, 330 + (i % 7) * 132, 200 + (i // 7) * 150, 120, 120)
        c.text(780, 150, "random rotation, shift, zoom, mirror, brightness", 24, BLUE)
        if step == 1 and q > 0.4:
            c.text(780, 540, "many variations of each hand position", 28, ORANGE)
    else:
        c.text(640, 170, "recordings (bursts)", 26)
        t = ease(seg(q, 0.05, 0.6))
        for i in range(10):
            val = i in (3, 8)
            col = (255, 190, 150) if (val and t > 0.5) else (200, 225, 250)
            c.rect(100 + i * 110, 230, 96, 80, fill=col, outline=ORANGE if (val and t > 0.5) else BLUE, radius=8)
        if t > 0.5:
            c.text(640, 360, "about 20% held out: never used for training", 28, ORANGE)
            c.text(640, 420, "accuracy on held-out recordings = accuracy on unseen images", 26)
            c.text(640, 500, "split by recording, not by image: frames in one recording are near-copies", 24, GRAY)


def cells_row(c, x, y, labels, shown, colors):
    for i, lb in enumerate(labels):
        on = i < shown
        c.rect(x + i * 62, y, 54, 54, fill=colors if on else PANEL, width=2, wob=0.5, radius=6)
        if on:
            c.text(x + i * 62 + 27, y + 27, lb, 26 if len(lb) == 1 else 17)


def scene_lock(c, step, q, ctx):
    if step == 0:
        c.hand(170, 400, 2, 0.9)
        c.text(640, 160, "the network answers on every frame", 28)
        n = int(seg(q, 0.05, 0.85) * 8.99)
        cells_row(c, 330, 230, ["2"] * 8, n, (200, 235, 205))
        c.text(640, 330, f"same answer, 80% or more: {min(n, 8)} of 8 frames", 28, GREEN if n >= 8 else INK)
        if n >= 8:
            c.text(640, 420, "number accepted", 34, GREEN, bold=True)
            digit_boxes(c, 570, 460, [2, 5, 3], 1)
    elif step == 1:
        c.text(640, 160, "next: the hand has to leave the plate", 28)
        n = int(seg(q, 0.05, 0.7) * 4.99)
        cells_row(c, 410, 240, ["none"] * 4, n, (225, 225, 225))
        c.text(640, 350, "'none' on 4 frames in a row", 28)
        c.text(640, 410, "holding one pose cannot enter the same number three times", 24, GRAY)
        digit_boxes(c, 570, 470, [2, 5, 3], 2 if q > 0.8 else 1)
    elif step == 2:
        digit_boxes(c, 220, 330, [2, 5, 3], 3, 90)
        c.text(400, 290, "entered: 2 5 3", 30)
        c.text(400, 470, "code: 2 5 3  =  match", 30, GREEN)
        c.arrow(620, 375, 760, 375)
        c.padlock(880, 360, q > 0.5)
        c.text(880, 470, "servo unlatches the door" if q > 0.5 else "servo", 24)
    else:
        c.rect(80, 250, 330, 170, fill=(224, 236, 250), outline=BLUE, radius=12)
        c.text(245, 285, "laptop", 28, BLUE, bold=True)
        c.text(245, 340, "collect images\ntrain with PyTorch", 24)
        c.arrow(420, 335, 520, 335)
        c.rect(530, 285, 220, 100, fill=PANEL, radius=8)
        c.text(640, 335, "trained weights", 24)
        c.arrow(760, 335, 860, 335)
        c.rect(870, 250, 330, 170, fill=(255, 235, 220), outline=ORANGE, radius=12)
        c.text(1035, 285, "UnoQ", 28, ORANGE, bold=True)
        c.text(1035, 340, "same camera, model,\nthen servo", 24)
        c.text(640, 520, "no training on the UnoQ", 28)


def scene_end(c, step, q, ctx):
    c.text(640, 300, "Finger Lock", 80, BLUE, bold=True)
    c.text(640, 400, "ME 193", 36, GRAY)


# Each step: (caption shown on screen = the general idea,
#             narration = the more technical text to say aloud,
#             optional minimum seconds, for steps whose animation needs more time)
def build_scenes(ctx):
    p_after = float(ctx['probs'][3])
    l_after = -math.log(max(p_after, 1e-9))
    return [
        ('1. The goal', scene_goal, [
            ('Show a number of fingers to a camera. The right three numbers open the lock.',
             'This is a lock that opens when you hold up the right three finger counts under a camera. A servo moves the latch when the code matches.'),
            ('A neural network looks at each frame and picks one of six answers: no hand, 1, 2, 3, 4, or 5.',
             'Each frame goes into a neural network that classifies it into six classes: no hand, or one through five fingers. The highest probability is the answer.'),
            ('The code is three numbers. If all three match, the servo moves the latch.',
             "The code is three numbers from one to five. The lock reads them one at a time from the network's answers and compares them to the stored code."),
        ]),
        ('2. The input', scene_input, [
            ('The camera is fixed, so each frame is cropped to the plate.',
             'The camera is fixed, so I crop a fixed square from the 640 by 480 frame. The hand then appears at the same scale every time.'),
            ('The crop is converted to grayscale, so skin color matters less.',
             'I convert to grayscale, which replaces three color values per pixel with one brightness value. The network sees hand shape against the dark plate, not skin color.'),
            ('Then it is resized to 64 by 64 pixels. Each pixel is a number from 0 to 255.',
             'Then I resize to 64 by 64, a grid of 4,096 numbers from 0 to 255. Inside the model, each image is standardized: subtract the mean, divide by the standard deviation.'),
        ]),
        ('3. Convolution', scene_conv, [
            ('A convolution layer uses a small grid of weights called a filter.',
             'Convolution uses filters, which are small grids of weights. This example is three by three; the first layer of the real network uses five by five.'),
            ('Place the filter on the image, multiply by the pixels under it, and add.',
             'Place the filter over a patch, multiply each weight by the pixel under it, and sum the nine products. That is a dot product.'),
            ('Slide the filter one pixel and repeat to fill the output.',
             'Slide the filter one pixel and repeat. Each output value says how strongly the pattern appears at that position. Five by five input, three by three filter, three by three output.'),
            ("The output is large where the image matches the filter's pattern.",
             'These weights are negative on the left and positive on the right, so the filter responds to a dark-to-bright edge. The output is large where that edge appears.'),
            ('Each filter has its own weights, so 8 filters give 8 output maps.',
             'Each filter has its own weights and makes its own map. The first layer has eight filters. The weights are learned, and shared across every position.'),
        ]),
        ('4. ReLU', scene_relu, [
            ('ReLU sets every negative value to zero and keeps the positive values.',
             'ReLU outputs the maximum of zero and the input. Negatives become zero, positives pass through. Its slope is one for positive inputs and zero for negative.'),
            ('Without ReLU, stacked layers collapse into one linear layer.',
             'A convolution is linear, and a linear function of a linear function is still linear. Without ReLU between layers, many layers would equal one.'),
        ]),
        ('5. Pooling', scene_pool, [
            ('Max pooling keeps the largest value in each 2 by 2 block.',
             'Max pooling splits each map into non-overlapping two by two blocks and keeps the largest value in each. Height and width are halved.'),
            ('This shrinks the maps and makes the output less sensitive to small shifts.',
             '64 by 64 becomes 32 by 32, a quarter of the values, so later layers need less computation. A feature that shifts a pixel often keeps the same maximum.'),
        ]),
        ('6. The network', scene_network, [
            ('Three blocks: convolution, then ReLU, then max pooling.',
             'The network has three blocks: convolution, batch normalization, ReLU, then max pooling. Batch normalization rescales each channel during training for stability.'),
            ('Widths of 8, 16 and 32 channels. With the final linear layer, the depth is four.',
             'Width is channels per layer: 8, 16, 32. Depth is layers with learned weights: three convolution layers plus one linear layer, so four. Total: 11,510 trainable values.'),
            ('First-block output on one of my images. Each map responds to different edges.',
             'This is the real output of the first block on one of my images. Each map highlights different edges and orientations.'),
            ("The three blocks' outputs are averaged to 4 by 4 and joined into 896 numbers.",
             "Each block's output is averaged to four by four per channel and concatenated: 128, 256 and 512 values, 896 total. Fine detail and overall shape reach the classifier together."),
            ('A linear layer gives six scores, and softmax turns them into probabilities.',
             'A linear layer turns the 896 numbers into six scores. Softmax exponentiates each score and divides by the sum, so the outputs are positive and add to one.'),
        ]),
        ('7. The loss', scene_loss, [
            ('Training needs one number for how wrong the network is: the loss.',
             'Training needs one number for how wrong the network is. For classification I use cross-entropy loss, and training adjusts the weights to minimize it.'),
            ('Cross-entropy is the negative log of the probability given to the correct class.',
             'Cross-entropy is the negative natural log of the probability given to the correct class: near zero when that probability is near one, and growing fast as it approaches zero.'),
            (f"Before training the loss is 1.79. After training, on this image, it is {l_after:.2f}.",
             f"Untrained, each class gets one sixth, so the loss is the negative log of one sixth: 1.79. After training, this image's correct class gets {p_after:.2f}, so the loss is {l_after:.2f}."),
        ]),
        ('8. Learning', scene_train, [
            ('To improve the weights, we need to know how the loss changes with each weight.',
             'To lower the loss I need the gradient: how the loss changes when each weight changes. With 11,510 weights, that is 11,510 partial derivatives.'),
            ('Backpropagation finds this by working backward from the loss through each layer.',
             "Backpropagation gets all of them with the chain rule, working backward from the loss and reusing each layer's result. PyTorch does this with loss dot backward."),
            ('Gradient descent moves each weight a small step downhill.',
             'Gradient descent updates each weight: new equals old minus learning rate times gradient. A positive gradient lowers the weight; a negative one raises it.'),
            ('Repeating this moves the weights toward values with low loss.',
             'On this loss curve, each step is proportional to the slope, so steps shrink near the minimum. The real network repeats this for 40 epochs of batches of 64.'),
            ('I used AdamW, which sets the step size for each weight.',
             "I used AdamW. It scales each weight's step using running averages of its gradient and squared gradient, and adds weight decay. The learning rate rises, then decays."),
        ]),
        ('9. More data', scene_aug, [
            ('Training images are rotated, shifted, zoomed and mirrored at random.',
             'Each time an image is used, it is randomly rotated up to 20 degrees, shifted and zoomed up to 15 percent, mirrored, and given random brightness, contrast and noise.'),
            ('This gives the network many variations of each hand position.',
             'Every epoch shows each image four times, differently transformed. The network cannot memorize single frames and handles hands that are shifted or rotated.'),
            ('20% of recordings are held out to test on images the network has not seen.',
             'About 20 percent of recordings are held out and never trained on, so accuracy estimates performance on new images. I split by recording because frames within one are nearly identical.'),
        ]),
        ('10. The lock', scene_lock, [
            ('A number counts when the network gives the same answer for 8 frames in a row.',
             'The network runs on every frame. A number is accepted when one class has at least 80 percent probability for eight consecutive frames, which filters out single-frame errors.'),
            ('Then the hand has to leave the plate before the next number counts.',
             'After a number is accepted, the lock waits for four frames of the no-hand class. Otherwise one held pose would enter the same number three times.'),
            ('If the three numbers match the code, the servo unlatches the door.',
             'After three numbers, the lock compares them to the code. On a match, the microcontroller moves the servo on pin 2 to unlatch the door for eight seconds.'),
            ('The model is trained on a laptop. The UnoQ runs it with the same camera.',
             'I trained on a laptop and exported the weights. For the UnoQ, I fold batch normalization into the convolution weights and run the forward pass in NumPy, matching PyTorch within a millionth.'),
        ]),
        (None, scene_end, [
            ("", ""),
        ]),
    ]


def step_seconds(step):
    narration = step[1]
    minimum = step[2] if len(step) > 2 else 0
    if not narration:
        return 2.5
    return max(minimum, len(narration.split()) / WORDS_PER_SEC + PAUSE_SECONDS)


def draw_frame(scene, step, q, caption, ctx, frame_idx):
    title, fn, _ = scene
    c = Canvas(frame_idx // JITTER_EVERY)
    if title:
        c.text(85, 62, title, 56, BLUE, anchor="lm")
    fn(c, step, q, ctx)
    if caption:
        # wrap long captions onto two lines
        words, lines, cur = caption.split(), [], ""
        for w in words:
            if len(cur) + len(w) > 78:
                lines.append(cur)
                cur = w
            else:
                cur = (cur + " " + w).strip()
        lines.append(cur)
        y0 = 676 - 18 * (len(lines) - 1)
        for i, ln in enumerate(lines):
            c.text(640, y0 + i * 38, ln, 28, INK)
    return c.img.resize((W, H), Image.LANCZOS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true", help="write one PNG per step instead of a video")
    args = ap.parse_args()
    out = Path(__file__).resolve().parent
    ctx = load_context()
    scenes = build_scenes(ctx)

    if args.preview:
        pdir = out / "preview"
        pdir.mkdir(exist_ok=True)
        for si, sc in enumerate(scenes):
            for step, st in enumerate(sc[2]):
                im = draw_frame(sc, step, 0.9, st[0], ctx, 0)
                im.save(pdir / f"s{si + 1:02d}_{step + 1}.png")
        print("wrote", pdir)
        return

    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
         str(out / "finger_lock_explained.mp4")], stdin=subprocess.PIPE)
    script, t, frame = [], 0.0, 0
    for si, sc in enumerate(scenes):
        if sc[0]:
            script.append(f"\n## {sc[0]}\n")
        for step, st in enumerate(sc[2]):
            cap, narration = st[0], st[1]
            dur = step_seconds(st)
            n = max(2, int(round(dur * FPS)))
            if narration:
                stamp = f"{int(t // 60)}:{t % 60:04.1f}"
                script.append(f"**{stamp}** ({n / FPS:.0f} s)  \n**Say:** {narration}  \n*Caption on screen:* {cap}\n")
            for i in range(n):
                im = draw_frame(sc, step, i / (n - 1), cap, ctx, frame)
                ff.stdin.write(im.tobytes())
                frame += 1
            t += n / FPS
    ff.stdin.close()
    ff.wait()
    header = ("# Voice-over script\n\nThe video is silent. The captions on screen give the general idea; the **Say** "
              "line under each timestamp is the more technical version to read aloud. Each step is timed for "
              f"about {WORDS_PER_SEC:g} words per second plus a {PAUSE_SECONDS:g} second pause, so it assumes a fast "
              "speaker. If you read slower, slow the video in your editor instead of cutting lines.\n")
    (out / "SCRIPT.md").write_text(header + "\n".join(script) + f"\n\nTotal length: {int(t // 60)}:{t % 60:04.1f}\n")
    print(f"wrote finger_lock_explained.mp4 ({t:.0f} s) and SCRIPT.md")


if __name__ == "__main__":
    main()
