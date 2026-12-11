"""Render the short, professional-style explainer ("Finger Lock") -- about 1:45.

    my_env/bin/python movie/make_pro.py [--preview]

Output: movie/finger_lock_pro.mp4 and movie/SCRIPT_PRO.md (voice-over, timed for 160 words/minute).
Dark theme, thin lines, smooth animation. Uses real data: images from data/, the crop from
config.json, feature maps and probabilities from finger_model.npz.
"""
import argparse
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from make_movie import augment_img, load_context  # noqa: E402
from fingernet_np import _conv, _maxpool2  # noqa: E402
import random  # noqa: E402

W, H, S, FPS = 1280, 720, 2, 24
WPS = 160 / 60                    # words per second at 160 wpm
PAUSE = 0.2                       # pause after each narrated beat

BG_TOP, BG_BOT = (12, 17, 28), (21, 29, 45)
BG = (17, 23, 36)
CARD, BORDER = (27, 37, 56), (58, 72, 100)
TEXT, MUTED, DIM = (236, 241, 249), (140, 155, 182), (86, 99, 124)
CYAN, AMBER, GREEN, RED, BLUE = (70, 200, 255), (255, 178, 64), (86, 214, 154), (255, 98, 112), (86, 130, 235)
FONTS = {
    "reg": ("/System/Library/Fonts/HelveticaNeue.ttc", 0), "bold": ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
    "med": ("/System/Library/Fonts/HelveticaNeue.ttc", 10), "light": ("/System/Library/Fonts/HelveticaNeue.ttc", 7),
    "mono": ("/System/Library/Fonts/Menlo.ttc", 0),
}
CLASS_NAMES = ["none", "1", "2", "3", "4", "5"]


def clip01(x):
    return max(0.0, min(1.0, x))


def smooth(x):
    x = clip01(x)
    return x * x * (3 - 2 * x)


def lerp(a, b, t):
    return a + (b - a) * t


def mix(c1, c2, t):
    return tuple(int(round(lerp(a, b, t))) for a, b in zip(c1, c2))


_bg_cache = {}


def background():
    if "bg" not in _bg_cache:
        col = np.linspace(BG_TOP, BG_BOT, H * S)[:, None, :].repeat(W * S, axis=1).astype(np.uint8)
        _bg_cache["bg"] = Image.fromarray(col)
    return _bg_cache["bg"].copy()


import json  # noqa: E402


def load_config():
    """Same crop settings as common.py (copied so this script does not import PyTorch)."""
    cfg = {"camera_index": 0, "roi_cx": 0.5, "roi_cy": 0.5, "roi_size": 0.8}
    path = HERE.parent / "config.json"
    if path.exists():
        cfg.update(json.loads(path.read_text()))
    return cfg


def roi_box(frame_shape, cfg):
    h, w = frame_shape[:2]
    side = int(cfg["roi_size"] * min(h, w))
    cx, cy = int(cfg["roi_cx"] * w), int(cfg["roi_cy"] * h)
    x0 = int(np.clip(cx - side // 2, 0, w - side))
    y0 = int(np.clip(cy - side // 2, 0, h - side))
    return x0, y0, x0 + side, y0 + side


# ------------------------------------------------------------------ canvas ----
class Canvas:
    def __init__(self, ga=1.0):
        self.img = background()
        self.d = ImageDraw.Draw(self.img)
        self.ga = ga                      # global fade (scene in/out)
        self._f = {}

    def col(self, color, a=1.0):
        return mix(BG, color, clip01(a) * self.ga)

    def font(self, size, kind="reg"):
        k = (round(size * S), kind)
        if k not in self._f:
            path, idx = FONTS[kind]
            self._f[k] = ImageFont.truetype(path, k[0], index=idx)
        return self._f[k]

    def vis(self, a):
        return a * self.ga >= 0.02

    def text(self, x, y, s, size=24, color=TEXT, a=1.0, anchor="mm", kind="reg", spacing=0):
        if not self.vis(a):
            return
        f = self.font(size, kind)
        if spacing:   # letter-spaced, left-anchored only
            cx = x * S
            for ch in s:
                self.d.text((cx, y * S), ch, font=f, fill=self.col(color, a), anchor="lm")
                cx += f.getlength(ch) + spacing * S
            return
        self.d.text((x * S, y * S), s, font=f, fill=self.col(color, a), anchor=anchor)

    def rrect(self, x, y, w, h, fill=CARD, outline=BORDER, r=14, a=1.0, width=1.5):
        if not self.vis(a):
            return
        self.d.rounded_rectangle([x * S, y * S, (x + w) * S, (y + h) * S], r * S,
                                 fill=self.col(fill, a) if fill else None,
                                 outline=self.col(outline, a) if outline else None, width=max(1, int(width * S)))

    def line(self, pts, color=BORDER, a=1.0, width=2.0):
        if not self.vis(a):
            return
        self.d.line([(x * S, y * S) for x, y in pts], fill=self.col(color, a), width=max(1, int(width * S)), joint="curve")

    def arrow(self, x0, y0, x1, y1, color=MUTED, a=1.0, width=2.0, head=9):
        if not self.vis(a):
            return
        self.line([(x0, y0), (x1, y1)], color, a, width)
        ang = math.atan2(y1 - y0, x1 - x0)
        pts = [(x1, y1)] + [(x1 - head * math.cos(ang + s), y1 - head * math.sin(ang + s)) for s in (0.45, -0.45)]
        self.d.polygon([(px * S, py * S) for px, py in pts], fill=self.col(color, a))

    def circle(self, cx, cy, r, fill=CYAN, a=1.0, outline=None, width=1.5):
        if not self.vis(a):
            return
        self.d.ellipse([(cx - r) * S, (cy - r) * S, (cx + r) * S, (cy + r) * S],
                       fill=self.col(fill, a) if fill else None,
                       outline=self.col(outline, a) if outline else None, width=max(1, int(width * S)))

    def rect(self, x, y, w, h, fill=None, outline=None, a=1.0, width=1.5):
        if not self.vis(a):
            return
        self.d.rectangle([x * S, y * S, (x + w) * S, (y + h) * S], fill=self.col(fill, a) if fill else None,
                         outline=self.col(outline, a) if outline else None, width=max(1, int(width * S)))

    def image(self, arr, x, y, w, h, a=1.0, border=True, smooth_scale=False):
        if not self.vis(a):
            return
        im = Image.fromarray(arr).convert("RGB").resize((int(w * S), int(h * S)),
                                                        Image.BICUBIC if smooth_scale else Image.NEAREST)
        box = (int(x * S), int(y * S))
        region = self.img.crop((box[0], box[1], box[0] + im.width, box[1] + im.height))
        self.img.paste(Image.blend(region, im, clip01(a) * self.ga), box)
        if border:
            self.rect(x, y, w, h, outline=BORDER, a=a)

    def card(self, x, y, w, h, title=None, a=1.0):
        self.rrect(x, y, w, h, a=a)
        if title:
            self.text(x + 22, y + 26, title.upper(), 15, MUTED, a, anchor="lm", kind="med", spacing=1.5)

    def padlock(self, cx, cy, open_t, a=1.0, color=AMBER):
        if not self.vis(a):
            return
        self.rrect(cx - 26, cy - 4, 52, 40, fill=color, outline=None, r=8, a=a)
        lift = 14 * open_t
        self.line([(cx - 14, cy - 4), (cx - 14, cy - 22 - lift), (cx + 14, cy - 22 - lift),
                   (cx + 14, cy - 4 - (lift if open_t > 0.5 else 0) * 0.0)], color, a, 4)


# ------------------------------------------------------------- scene timing ----
class T:
    """Time helper handed to scene functions: t seconds into the scene, beat start times."""

    def __init__(self, t, starts, dur):
        self.t, self.starts, self.dur = t, starts, dur

    def beat_len(self, i):
        end = self.starts[i + 1] if i + 1 < len(self.starts) else self.dur
        return end - self.starts[i]

    def appear(self, i, delay=0.0, fade=0.5):
        """0 -> 1 after beat i starts (stays 1)."""
        return smooth((self.t - self.starts[i] - delay) / fade)

    def only(self, i, fade=0.4):
        """Visible only during beat i."""
        a = self.appear(i, 0, fade)
        if i + 1 < len(self.starts):
            a *= 1 - smooth((self.t - self.starts[i + 1] + fade * 0.5) / fade)
        return a

    def prog(self, i, delay=0.0, length=None):
        """Linear progress through beat i (0..1)."""
        length = length or (self.beat_len(i) - delay)
        return clip01((self.t - self.starts[i] - delay) / max(length, 1e-6))


# ------------------------------------------------------------- real data ----
def pro_context():
    ctx = load_context()
    net = ctx["net"]
    p = net.p
    x = ctx["gray64"].astype(np.float32)[None] / 255.0
    xs = (x - x.mean()) / (x.std(ddof=1) + 1e-4)
    pre = _conv(xs, p["w1"], p["b1"], 2)                       # (8, 64, 64), BN already folded in
    post = np.maximum(pre, 0)
    k = int(np.argmax([post[i].std() for i in range(8)]))
    ctx["pre"], ctx["post"], ctx["pooled"] = pre[k], post[k], _maxpool2(post)[k]
    ctx["cfg"] = load_config()
    return ctx


def diverging(m):
    v = m / (np.abs(m).max() + 1e-6)
    out = np.zeros(m.shape + (3,), np.float32)
    pos, neg = np.clip(v, 0, 1)[..., None], np.clip(-v, 0, 1)[..., None]
    base = np.array(mix(BG, (14, 20, 32), 1), np.float32)
    out[:] = base
    out += pos * (np.array(AMBER, np.float32) - base) + neg * (np.array(BLUE, np.float32) - base)
    return out.clip(0, 255).astype(np.uint8)


def sequential(m, vmax):
    v = np.clip(m / (vmax + 1e-6), 0, 1)[..., None]
    base = np.array((14, 20, 32), np.float32)
    return (base + v * (np.array(CYAN, np.float32) - base)).clip(0, 255).astype(np.uint8)


# ---------------------------------------------------------------- scenes ----
def s_overview(c, t, ctx):
    b0 = t.only(0, 0.5)
    move = smooth(t.prog(1, 0, 0.8))
    tx, ty = 640, lerp(300, 150, move)
    c.text(tx, ty, "Finger Lock", lerp(88, 50, move), TEXT, 1.0, kind="med")
    c.text(640, 372, "Finger-count classifier for a camera-based safe", 26, MUTED, b0, kind="light")
    cards = [("Camera", "640 × 480 frame"), ("Preprocess", "crop · gray · 64×64"),
             ("CNN", "11,510 weights"), ("Lock logic", "3-digit code"), ("Servo", "latch on pin D2")]
    w, gap, x0, y0, h = 196, 40, 70, 250, 190
    for i, (name, sub) in enumerate(cards):
        a = t.appear(1, 0.5 + i * 0.4, 0.5)
        x = x0 + i * (w + gap)
        c.card(x, y0 + (1 - a) * 18, w, h, a=a)
        c.text(x + 22, y0 + 32 + (1 - a) * 18, f"0{i + 1}", 16, CYAN, a, anchor="lm", kind="med")
        c.text(x + 22, y0 + 62 + (1 - a) * 18, name, 26, TEXT, a, anchor="lm", kind="med")
        c.text(x + 22, y0 + 92 + (1 - a) * 18, sub, 14, MUTED, a, anchor="lm")
        cy = y0 + 118 + (1 - a) * 18
        if i == 1:
            c.image(ctx["gray64"], x + 22, cy, 56, 56, a, smooth_scale=True)
        if i == 2:
            for k, pr in enumerate(ctx["probs"]):
                c.rect(x + 22 + k * 26, cy + 56 - 56 * pr, 18, max(2, 56 * pr), fill=CYAN if k == int(ctx["probs"].argmax()) else DIM, a=a)
        if i == 3:
            for k, d in enumerate("253"):
                c.rrect(x + 22 + k * 48, cy + 8, 40, 44, fill=None, outline=CYAN, r=8, a=a)
                c.text(x + 42 + k * 48, cy + 31, d, 24, TEXT, a, kind="med")
        if i == 4:
            c.padlock(x + 50, cy + 18, 0.0, a)
        if i < 4:
            ax = x + w + 6
            c.arrow(ax, y0 + h / 2, ax + gap - 12, y0 + h / 2, DIM, a, 2)
            pulse = (t.t * 0.9 - i * 0.18) % 1.0
            if t.appear(1, 2.8, 0.3) > 0:
                c.circle(ax + pulse * (gap - 12), y0 + h / 2, 3.5, CYAN, a * (1 - abs(pulse - 0.5) * 0.6))


def s_input(c, t, ctx):
    cfg = ctx["cfg"]
    # beat 0: fixed frame and crop
    a0 = t.only(0)
    fx, fy, sc = 150, 190, 0.62
    c.rect(fx, fy, 640 * sc, 480 * sc, fill=(20, 28, 44), outline=MUTED, a=a0)
    x0, y0, x1, y1 = roi_box((480, 640), cfg)
    c.rect(fx + x0 * sc, fy + y0 * sc, (x1 - x0) * sc, (y1 - y0) * sc, outline=CYAN, a=a0, width=2.5)
    c.text(fx + 640 * sc / 2, fy + 480 * sc + 28, "camera frame · 640 × 480 px", 17, MUTED, a0)
    c.text(fx + (x0 + (x1 - x0) / 2) * sc, fy + (y0 + 14) * sc + 8, f"crop · {x1 - x0} × {y1 - y0} px", 16, CYAN, a0)
    c.arrow(fx + 640 * sc + 24, fy + 480 * sc / 2, fx + 640 * sc + 90, fy + 480 * sc / 2, DIM, a0)
    c.image(ctx["gray128"], 780, 190, 298, 298, a0, smooth_scale=True)
    c.text(929, 520, "fixed region of interest", 17, MUTED, a0)
    # beat 1: grayscale
    a1 = t.only(1)
    g = ctx["gray128"]
    col = np.stack([g * 1.0, g * 0.80, g * 0.66], -1).clip(0, 255).astype(np.uint8)
    gray3 = np.stack([g] * 3, -1)
    mixp = smooth(t.prog(1, 0.6, 2.0))
    c.image((col * (1 - mixp) + gray3 * mixp).astype(np.uint8), 470, 170, 340, 340, a1, smooth_scale=True)
    c.text(640, 545, "gray = 0.299 R + 0.587 G + 0.114 B", 22, TEXT, a1, kind="mono")
    c.text(640, 580, "3 channels  to  1 channel", 17, MUTED, a1)
    # beat 2: 64x64 and standardization
    a2 = t.appear(2)
    c.image(ctx["gray64"], 90, 170, 330, 330, a2)
    c.text(255, 530, "64 × 64 = 4,096 values", 17, MUTED, a2)
    pi, pk = ctx["patch_pos"]
    cell = 330 / 64
    c.rect(90 + pk * cell, 170 + pi * cell, 8 * cell, 8 * cell, outline=AMBER, a=a2, width=2)
    patch = ctx["gray64"][pi:pi + 8, pk:pk + 8]
    gx, gy, gs = 520, 190, 44
    ga = t.appear(2, 0.5)
    for i in range(8):
        for k in range(8):
            v = int(patch[i, k])
            c.rect(gx + k * gs, gy + i * gs, gs, gs, fill=mix((14, 20, 32), (214, 224, 240), v / 255), outline=BG, a=ga, width=1)
            c.text(gx + k * gs + gs / 2, gy + i * gs + gs / 2, str(v), 13, TEXT if v < 140 else (20, 26, 40), ga, kind="mono")
    c.text(gx + 4 * gs, gy + 8 * gs + 34, "x' = (x − μ) / (σ + 10⁻⁴)", 22, AMBER, t.appear(2, 1.4), kind="mono")
    c.text(gx + 4 * gs, gy + 8 * gs + 66, "standardized per image inside the model", 16, MUTED, t.appear(2, 1.4))


def s_conv(c, t, ctx):
    px, py, ps, gap = 70, 175, 230, 55
    xs = [px + i * (ps + gap) for i in range(4)]
    titles = ["Input", "Convolution 5×5", "ReLU", "Max pool 2×2"]
    shapes = ["1 × 64 × 64", "64 × 64", "64 × 64", "32 × 32"]
    for i, tt in enumerate(titles):
        a = 1.0 if i < 2 else t.appear(i - 1, 0.0, 0.6)
        c.text(xs[i] + ps / 2, py - 26, tt, 18, TEXT, a, kind="med")
        c.text(xs[i] + ps / 2, py + ps + 22, shapes[i], 14, MUTED, a, kind="mono")
        if i:
            c.arrow(xs[i] - gap + 8, py + ps / 2, xs[i] - 10, py + ps / 2, DIM, a, 2)
    c.image(ctx["gray64"], xs[0], py, ps, ps, 1.0, smooth_scale=True)
    # conv map is revealed row by row while a 5x5 window scans the input
    p = smooth(t.prog(0, 0.4, max(t.beat_len(0) - 1.0, 1)))
    rows = int(p * 64)
    pre = diverging(ctx["pre"])
    shown = np.zeros_like(pre)
    shown[:] = (14, 20, 32)
    shown[:rows] = pre[:rows]
    c.image(shown, xs[1], py, ps, ps, 1.0, smooth_scale=False)
    if p < 1.0:
        n = p * 64 * 64
        r, k = int(n // 64), int(n % 64)
        cs = ps / 64
        c.rect(xs[0] + (k - 2) * cs, py + (r - 2) * cs, 5 * cs, 5 * cs, outline=AMBER, width=2)
        c.rect(xs[1] + k * cs, py + r * cs, cs * 2, cs * 2, fill=AMBER)
    c.image(sequential(ctx["post"], ctx["post"].max()), xs[2], py, ps, ps, t.appear(1, 0.0, 0.7))
    c.image(sequential(ctx["pooled"], ctx["post"].max()), xs[3], py, ps, ps, t.appear(2, 0.0, 0.7))
    # formulas
    fy = py + ps + 90
    for i, (s, col) in enumerate([("y[i,j] = Σ w[a,b] · x[i+a, j+b] + b", AMBER), ("ReLU(x) = max(0, x)", CYAN),
                                  ("pool = max over each 2×2 block", CYAN)]):
        c.text(640, fy + 0, s, 24, col, t.only(i, 0.4), kind="mono")
    c.text(640, fy + 36, "negative (blue)  ·  positive (amber)", 15, MUTED, t.only(0, 0.4))
    c.text(640, fy + 36, "negative values set to zero", 15, MUTED, t.only(1, 0.4))
    c.text(640, fy + 36, "half the height and width, a quarter of the values", 15, MUTED, t.only(2, 0.4))


def slab(c, x, cy, size, depth, a, color=CYAN):
    for d in range(depth, -1, -1):
        c.rect(x + d * 7, cy - size / 2 - d * 7, size, size, fill=mix(CARD, color, 0.10 + 0.05 * (depth - d)), outline=color, a=a, width=1.5)


def s_arch(c, t, ctx):
    spec = [("Input", "1 × 64 × 64", "", 120, 0), ("Block 1", "8 × 32 × 32", "conv 5×5 · BN · ReLU · pool", 96, 2),
            ("Block 2", "16 × 16 × 16", "conv 3×3 · BN · ReLU · pool", 74, 3), ("Block 3", "32 × 8 × 8", "conv 3×3 · BN · ReLU · pool", 54, 4)]
    xs = [90, 350, 610, 870]
    for i, (name, shp, op, size, depth) in enumerate(spec):
        a = t.appear(0, i * 0.7, 0.6)
        cy = 235
        if i == 0:
            c.image(ctx["gray64"], xs[i], cy - size / 2, size, size, a, smooth_scale=True)
        else:
            slab(c, xs[i], cy, size, depth, a)
        c.text(xs[i] + size / 2 + depth * 3, 130, name, 20, TEXT, a, kind="med")
        c.text(xs[i] + size / 2 + depth * 3, 330, shp, 14, MUTED, a, kind="mono")
        if op:
            c.text(xs[i] + size / 2 + depth * 3, 354, op, 12, DIM, a, kind="mono")
        if i:
            c.arrow(xs[i - 1] + spec[i - 1][3] + spec[i - 1][4] * 7 + 14, cy, xs[i] - 12, cy, DIM, a)
    # concat
    a1 = t.appear(1, 0, 0.7)
    bx, by, bw, bh = 90, 440, 560, 54
    segs = [(128, "128"), (256, "256"), (512, "512")]
    tot = 896
    x = bx
    for (n, lab), colr in zip(segs, (BLUE, CYAN, GREEN)):
        w = bw * n / tot
        c.rect(x, by, w - 2, bh, fill=mix(CARD, colr, 0.45), outline=colr, a=a1)
        c.text(x + w / 2, by + bh / 2, lab, 18, TEXT, a1, kind="mono")
        x += w
    c.text(bx + bw / 2, by + bh + 28, "4×4 average pool per channel, concatenated: 896 features", 16, MUTED, a1)
    for i, xc in enumerate([xs[1] + 60, xs[2] + 50, xs[3] + 40]):
        tx = bx + bw * (sum([0, 128, 256][i:i + 1]) + [64, 128, 256][i]) / tot
        c.line([(xc, 370 if i == 0 else 370), (xc, 405), (tx, 405), (tx, by - 2)], DIM, a1 * 0.9, 1.5)
    # head
    a2 = t.appear(2, 0, 0.7)
    c.arrow(bx + bw + 14, by + bh / 2, 740, by + bh / 2, DIM, a2)
    c.card(748, 410, 190, 110, a=a2)
    c.text(843, 442, "Linear 896 to 6", 18, TEXT, a2, kind="med")
    c.text(843, 472, "softmax", 16, MUTED, a2)
    c.text(843, 498, "11,510 parameters", 13, CYAN, a2, kind="mono")
    c.arrow(944, by + bh / 2, 988, by + bh / 2, DIM, a2)
    pr = ctx["probs"]
    for k in range(6):
        y = 396 + k * 25
        c.text(1000, y + 8, CLASS_NAMES[k], 13, MUTED, a2, anchor="rm", kind="mono")
        c.rect(1010, y, 190, 16, fill=(24, 32, 50), a=a2)
        c.rect(1010, y, max(2, 190 * pr[k] * smooth(t.prog(2, 0.3, 1.2))), 16, fill=CYAN if k == int(pr.argmax()) else DIM, a=a2)


def s_train(c, t, ctx):
    p_after = float(ctx["probs"][3])
    l_before, l_after = -math.log(1 / 6), -math.log(max(p_after, 1e-9))
    cw, cx0, cy0, ch = 360, 60, 150, 430
    xs = [cx0, cx0 + cw + 50, cx0 + 2 * (cw + 50)]
    # card 1: loss
    a = t.appear(0, 0, 0.6)
    c.card(xs[0], cy0, cw, ch, "1  Loss", a)
    c.text(xs[0] + cw / 2, cy0 + 88, "L = −ln p(correct class)", 22, AMBER, a, kind="mono")
    gx, gy, gw, gh = xs[0] + 50, cy0 + 130, cw - 90, 230
    c.line([(gx, gy), (gx, gy + gh), (gx + gw, gy + gh)], DIM, a, 1.5)
    pts = [(gx + (k / 100) * gw, gy + gh - min(-math.log(k / 100), 3.0) / 3.0 * gh) for k in range(3, 101)]
    c.line(pts, MUTED, a, 2.5)
    for pv, lv, lab, col in [(1 / 6, l_before, "before", RED), (p_after, l_after, "after", GREEN)]:
        mp = smooth(t.prog(0, 1.0 if lab == "before" else 3.0, 0.8))
        px_, py_ = gx + pv * gw, gy + gh - min(lv, 3.0) / 3.0 * gh
        c.circle(px_, py_, 6, col, a * mp)
        c.text(px_ + (14 if lab == "before" else -10), py_ - (18 if lab == "before" else 34), f"{lab}: {lv:.2f}", 15, col, a * mp,
               anchor="lm" if lab == "before" else "rm", kind="mono")
    c.text(gx + gw / 2, gy + gh + 26, "probability of correct class", 13, MUTED, a)
    # card 2: backprop
    a = t.appear(1, 0, 0.6)
    c.card(xs[1], cy0, cw, ch, "2  Backpropagation", a)
    labels = ["input", "block 1", "block 2", "block 3", "linear", "loss"]
    for i, lb in enumerate(labels):
        y = cy0 + 70 + i * 52
        c.rrect(xs[1] + 40, y, 130, 38, fill=(32, 44, 66) if i < 5 else (60, 40, 46), outline=BORDER if i < 5 else RED, r=8, a=a)
        c.text(xs[1] + 105, y + 19, lb, 15, TEXT, a, kind="med")
        if i < 5:
            c.arrow(xs[1] + 60, y + 40, xs[1] + 60, y + 50, DIM, a, 1.5, 6)
    prog = smooth(t.prog(1, 0.5, 1.8))
    for i in range(5):
        y = cy0 + 70 + (4 - i) * 52 + 42
        ta = clip01(prog * 5 - i)
        c.arrow(xs[1] + 150, y + 8, xs[1] + 150, y - 10, AMBER, a * ta, 2.2, 7)
    c.text(xs[1] + 258, cy0 + 130, "chain rule", 15, AMBER, a * prog, kind="med")
    c.text(xs[1] + 258, cy0 + 162, "∂L/∂w =", 15, AMBER, a * prog, kind="mono")
    c.text(xs[1] + 258, cy0 + 184, "∂L/∂z · ∂z/∂w", 14, AMBER, a * prog, kind="mono")
    c.text(xs[1] + 258, cy0 + 236, "gradient for", 13, MUTED, a * prog)
    c.text(xs[1] + 258, cy0 + 254, "every weight", 13, MUTED, a * prog)
    # card 3: update
    a = t.appear(2, 0, 0.6)
    c.card(xs[2], cy0, cw, ch, "3  Update", a)
    c.text(xs[2] + cw / 2, cy0 + 88, "w ← w − η · ∂L/∂w", 22, AMBER, a, kind="mono")
    c.text(xs[2] + cw / 2, cy0 + 124, "AdamW: per-weight step size, weight decay 1e-3", 13, MUTED, a)
    gx, gy, gw, gh = xs[2] + 50, cy0 + 160, cw - 90, 170
    c.line([(gx, gy), (gx, gy + gh), (gx + gw, gy + gh)], DIM, a, 1.5)
    curve = []
    for k in range(101):
        u = k / 100
        v = u / 0.3 if u < 0.3 else 0.5 * (1 + math.cos(math.pi * (u - 0.3) / 0.7))
        curve.append((gx + u * gw, gy + gh - v * (gh - 10)))
    c.line(curve, MUTED, a, 2.5)
    pr = smooth(t.prog(2, 0.4, max(t.beat_len(2) - 0.6, 1)))
    k = int(pr * 100)
    c.line(curve[:k + 1], CYAN, a, 3)
    c.circle(curve[k][0], curve[k][1], 6, CYAN, a)
    c.text(gx + gw / 2, gy + gh + 26, "learning rate over 40 epochs", 13, MUTED, a)
    c.text(xs[2] + cw / 2, cy0 + ch - 36, "batches of 64 images", 14, MUTED, a, kind="mono")


def s_data(c, t, ctx):
    rng = random.Random(7)
    g = ctx["gray128"]
    a0 = t.appear(0, 0, 0.6)
    size, gap, x0, y0 = 128, 20, 70, 145
    c.image(g, x0, y0, size, size, a0, smooth_scale=True)
    c.text(x0 + size / 2, y0 - 18, "original", 14, MUTED, a0)
    for i in range(7):
        a = t.appear(0, 0.6 + i * 0.35, 0.5)
        c.image(augment_img(g, rng), x0 + (i + 1) * (size + gap) - (i + 1) * 0 + 0, y0, size, size, a, smooth_scale=True)
        c.text(x0 + (i + 1) * (size + gap) + size / 2, y0 - 18, "augmented", 14, MUTED, a)
    chips = ["rotation ±20°", "shift ±15%", "zoom ±15%", "mirror", "brightness ±15%", "contrast ±30%", "noise σ 0.02"]
    cx = 70
    for i, ch_ in enumerate(chips):
        a = t.appear(0, 2.2 + i * 0.2, 0.4)
        w = 20 + len(ch_) * 8.4
        c.rrect(cx, 320, w, 34, fill=None, outline=CYAN, r=17, a=a)
        c.text(cx + w / 2, 337, ch_, 14, CYAN, a, kind="mono")
        cx += w + 14
    a1 = t.appear(1, 0, 0.6)
    c.text(70, 430, "RECORDINGS (EACH START–STOP = ONE BURST)", 14, MUTED, a1, anchor="lm", kind="med", spacing=1.5)
    for i in range(10):
        held = i in (3, 8)
        hp = smooth(t.prog(1, 0.8, 0.6))
        colr = AMBER if (held and hp > 0.5) else BLUE
        c.rrect(70 + i * 116, 455, 100, 56, fill=mix(CARD, colr, 0.35), outline=colr, r=10, a=a1)
        c.text(70 + i * 116 + 50, 483, "val" if (held and hp > 0.5) else "train", 15, TEXT, a1, kind="mono")
    c.text(70, 548, "~20% of chunks held out, never trained on", 18, TEXT, t.appear(1, 1.4), anchor="lm")
    c.text(70, 578, "split by 4-second chunk: neighboring frames are near-duplicates", 15, MUTED, t.appear(1, 1.4), anchor="lm")


SEQ = [("none", .93)] * 4 + [("2", .55)] + [("2", .96)] * 8 + [("none", .9)] * 4 + [("5", .6)] + [("5", .97)] * 8 + \
      [("none", .92)] * 4 + [("3", .5)] + [("3", .95)] * 8
SEQ_COL = {"none": DIM, "2": CYAN, "5": GREEN, "3": AMBER}


def s_lock(c, t, ctx):
    n = len(SEQ)
    cw, x0, base, hmax = 26, 130, 330, 170
    # playhead position: beat 0 -> cells 0..13, beat 1 -> 13..26, beat 2 -> 26..n
    bounds = [0, 13, 26, n]
    pos = 0.0
    for i in range(3):
        if t.t >= t.starts[i]:
            pos = bounds[i] + (bounds[i + 1] - bounds[i]) * t.prog(i, 0, max(t.beat_len(i) - 0.3, 0.5))
    pos = min(pos, n)
    c.text(70, 106, "PER-FRAME PREDICTION (EXAMPLE SEQUENCE)", 14, MUTED, anchor="lm", kind="med", spacing=1.5)
    thr_y = base - hmax * 0.8
    c.line([(x0 - 10, thr_y), (x0 + n * cw + 6, thr_y)], RED, 0.8, 1.2)
    c.text(x0 + n * cw + 14, thr_y, "80%", 13, RED, anchor="lm", kind="mono")
    c.line([(x0 - 10, base), (x0 + n * cw + 6, base)], DIM, 1, 1.5)
    accepted = []
    run, last = 0, None
    for i, (lab, conf) in enumerate(SEQ):
        if i >= pos:
            break
        h = hmax * conf
        c.rect(x0 + i * cw + 2, base - h, cw - 4, h, fill=mix(CARD, SEQ_COL[lab], 0.8), outline=None)
        if conf >= .8 and lab == last:
            run += 1
        else:
            run = 1 if conf >= .8 else 0
        last = lab if conf >= .8 else None
        if lab != "none" and run == 8:
            accepted.append((lab, i))
    for lab, i in accepted:
        c.circle(x0 + i * cw + cw / 2, base - hmax - 26, 11, SEQ_COL[lab])
        c.text(x0 + i * cw + cw / 2, base - hmax - 26, lab, 14, (14, 20, 32), kind="bold")
    # segment labels
    seg_defs = [(0, 4, "no hand"), (4, 13, "2"), (13, 17, "no hand"), (17, 26, "5"), (26, 30, "no hand"), (30, 39, "3")]
    for s0, s1, lab in seg_defs:
        if pos > s0:
            c.text(x0 + (s0 + s1) / 2 * cw, base + 24, lab, 15, MUTED, clip01((pos - s0) / 2), kind="mono")
    # annotations
    c.text(640, base + 70, "3 seconds at 80% or higher: digit accepted", 18, CYAN, t.only(0, 0.4), kind="med")
    c.text(640, base + 70, "no hand for 4 frames before the next digit counts", 18, TEXT, t.only(1, 0.4), kind="med")
    # digit chips and lock
    ex = 380
    for k, d in enumerate("253"):
        got = sum(1 for lab, _ in accepted if lab == d) > 0
        c.rrect(ex + k * 84, 520, 70, 70, fill=None, outline=CYAN if got else BORDER, r=12, a=1.0)
        if got:
            c.text(ex + k * 84 + 35, 555, d, 34, TEXT, kind="med")
    unlocked = pos >= n - 0.2
    ua = t.appear(2, max(t.beat_len(2) - 1.5, 0.5), 0.5)
    c.arrow(ex + 262, 555, ex + 330, 555, DIM, 0.6 + 0.4 * ua)
    c.padlock(ex + 380, 548, smooth(ua), 1.0, GREEN if unlocked else AMBER)
    c.text(ex + 380, 604, "servo unlatches" if unlocked else "latched", 15, GREEN if unlocked else MUTED, 1.0)


def s_deploy(c, t, ctx):
    cards = [(70, "LAPTOP", ["PyTorch", "AdamW · 40 epochs", "held-out validation"], BLUE),
             (470, "EXPORT", ["finger_model.npz", "BatchNorm folded into conv", "max |Δp| vs PyTorch ≈ 2×10⁻⁷"], CYAN),
             (870, "UNO Q", ["USB camera + NumPy CNN", "Bridge to servo on D2", "debug page on port 7000"], GREEN)]
    for i, (x, title, lines, colr) in enumerate(cards):
        a = t.appear(0, i * 0.9, 0.6) if i < 2 else t.appear(0, 2.2, 0.6)
        a *= 1 - 0.0 * t.appear(2)
        a *= 1 - smooth(t.prog(2, 0, 0.5))
        c.card(x, 220, 340, 230, a=a)
        c.rect(x, 220, 5, 230, fill=colr, a=a)
        c.text(x + 28, 252, title, 15, colr, a, anchor="lm", kind="med", spacing=2)
        for k, ln in enumerate(lines):
            c.text(x + 28, 300 + k * 38, ln, 17 if k else 22, TEXT if k == 0 else MUTED, a, anchor="lm", kind="med" if k == 0 else "reg")
        if i < 2:
            c.arrow(x + 352, 335, x + 388, 335, DIM, a, 2)
    ea = smooth(t.prog(2, 0.2, 0.8))
    c.text(640, 320, "Finger Lock", 80, TEXT, ea, kind="med")
    c.text(640, 392, "PyTorch CNN · NumPy inference on the Arduino UNO Q", 24, MUTED, ea, kind="light")


# (section label, draw fn, beats: (caption, narration, min seconds))
SCENES = [
    ("OVERVIEW", s_overview, [
        ("A safe that opens for a finger code", "Finger Lock is a safe that opens for a three-number finger code.", 0),
        ("Camera, network, lock logic, servo",
         "Each camera frame is preprocessed, classified by a convolutional neural network, and passed to lock logic that drives a servo.", 0),
    ]),
    ("INPUT", s_input, [
        ("Fixed camera, fixed crop", "The camera and crop are fixed, so scale stays constant.", 0),
        ("Grayscale removes skin color", "Grayscale removes skin color, leaving hand shape against the black plate.", 0),
        ("64 × 64, standardized", "Images are resized to 64 by 64, then standardized by mean and standard deviation.", 0),
    ]),
    ("CONVOLUTION BLOCK", s_conv, [
        ("Convolution: a filter slides over the image", "Each block starts with a convolution. A filter is a small five-by-five grid of numbers. At every position on the image, each number is multiplied by the pixel under it, and the products are added into one value. Sliding the filter across the image makes a new image that is bright where the patch matches the filter, such as an edge.", 7),
        ("ReLU adds nonlinearity", "ReLU sets every negative value to zero. Without it, stacked layers would collapse into one simple calculation.", 0),
        ("Pooling shrinks the map", "Max pooling keeps the largest value in each two-by-two block, so the image becomes half as wide and half as tall. A hand shifted by a pixel gives nearly the same result.", 0),
    ]),
    ("ARCHITECTURE", s_arch, [
        ("The block repeats three times", "The network repeats this block three times, with eight, sixteen, then thirty-two filters. Early blocks find small details such as edges. Later blocks combine them into larger shapes such as a whole finger.", 0),
        ("Details and overall shape, combined", "The outputs of all three blocks are averaged down to four by four and joined into one list of 896 numbers, so the final decision sees both details and overall shape.", 0),
        ("One probability per class", "A last layer turns that list into one score per class, and softmax converts the six scores into probabilities that add up to one. The network has 11,510 learned numbers in total.", 0),
    ]),
    ("TRAINING", s_train, [
        ("Cross-entropy measures the error",
         "Training minimizes cross-entropy, the negative log probability of the correct class: 1.79 before, 0.01 after, on this image.", 0),
        ("Backpropagation gives the gradients",
         "Backpropagation applies the chain rule from the loss backward to get every weight's gradient.", 0),
        ("Gradient descent updates the weights", "AdamW updates each weight against its gradient with a per-weight step size.", 0),
    ]),
    ("DATA", s_data, [
        ("Augmentation multiplies the data", "Random rotations, shifts, zooms and brightness changes create many variations of each pose.", 0),
        ("Validate on unseen recordings", "Validation uses four-second chunks of each recording that the network never trains on, since neighboring frames are nearly identical.", 0),
    ]),
    ("LOCK LOGIC", s_lock, [
        ("A digit needs a steady answer", "A digit counts when one class holds at least 80 percent for three seconds.", 0),
        ("The hand must leave between digits", "The no-hand class must appear before the next digit.", 0),
        ("Match the code, unlatch the servo", "Three digits matching the code unlatch the servo.", 4.5),
    ]),
    ("DEPLOYMENT", s_deploy, [
        ("Trained on the laptop, run on the UnoQ",
         "On the UnoQ, batch normalization is folded into the convolutions and inference runs in NumPy, matching PyTorch within a millionth.", 0),
        ("Same camera, same crop", "The same camera and crop feed it on the board.", 0),
        ("", "", 2.0),
    ]),
]


def beat_seconds(beat):
    cap, narration, minimum = beat
    if not narration:
        return max(minimum, 2.0)
    return max(minimum, len(narration.split()) / WPS + PAUSE)


def draw_scene_frame(si, t_in, total_t, total_dur, ctx):
    label, fn, beats = SCENES[si]
    durs = [beat_seconds(b) for b in beats]
    starts = [sum(durs[:i]) for i in range(len(durs))]
    dur = sum(durs)
    ga = smooth(t_in / 0.35) * (1 - smooth((t_in - (dur - 0.3)) / 0.3)) if si < len(SCENES) - 1 else smooth(t_in / 0.35)
    c = Canvas(ga)
    fn(c, T(t_in, starts, dur), ctx)
    # chrome: section tag, caption, progress
    c.text(60, 46, f"{si + 1:02d}", 18, CYAN, anchor="lm", kind="med")
    c.text(96, 46, label, 14, MUTED, anchor="lm", kind="med", spacing=2)
    c.line([(60, 72), (1220, 72)], BORDER, 0.8, 1)
    bi = max(i for i in range(len(starts)) if t_in >= starts[i] - 1e-9)
    cap = beats[bi][0]
    if cap:
        c.text(640, 676, cap, 24, TEXT, 0.92, kind="light")
    c.rect(60, 706, 1160, 3, fill=(36, 46, 68), a=1.0)
    c.rect(60, 706, 1160 * clip01(total_t / total_dur), 3, fill=CYAN, a=1.0)
    return c.img.resize((W, H), Image.LANCZOS), dur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()
    ctx = pro_context()
    scene_durs = [sum(beat_seconds(b) for b in sc[2]) for sc in SCENES]
    total = sum(scene_durs)
    words = sum(len(b[1].split()) for sc in SCENES for b in sc[2])
    print(f"{words} words, {total:.1f} s ({int(total // 60)}:{total % 60:04.1f}), {words / (total / 60):.0f} wpm incl. pauses")

    if args.preview:
        pdir = HERE / "preview_pro"
        pdir.mkdir(exist_ok=True)
        t0 = 0.0
        for si, sc in enumerate(SCENES):
            starts = [sum(beat_seconds(b) for b in sc[2][:i]) for i in range(len(sc[2]))]
            for bi, b in enumerate(sc[2]):
                tt = starts[bi] + beat_seconds(b) * 0.85
                im, _ = draw_scene_frame(si, tt, t0 + tt, total, ctx)
                im.save(pdir / f"s{si + 1:02d}_{bi + 1}.png")
            t0 += scene_durs[si]
        print("wrote", pdir)
        return

    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17",
                           str(HERE / "finger_lock_pro.mp4")], stdin=subprocess.PIPE)
    script, t0 = [], 0.0
    for si, sc in enumerate(SCENES):
        starts = [sum(beat_seconds(b) for b in sc[2][:i]) for i in range(len(sc[2]))]
        script.append(f"\n## {si + 1}. {sc[0].title()}\n")
        for bi, b in enumerate(sc[2]):
            if b[1]:
                ts = t0 + starts[bi]
                script.append(f"**{int(ts // 60)}:{ts % 60:04.1f}**  {b[1]}  \n*On screen:* {b[0]}\n")
        for f in range(int(round(scene_durs[si] * FPS))):
            tt = f / FPS
            im, _ = draw_scene_frame(si, tt, t0 + tt, total, ctx)
            ff.stdin.write(im.tobytes())
        t0 += scene_durs[si]
    ff.stdin.close()
    ff.wait()
    header = (f"# Voice-over script (professional cut)\n\n{words} words, {int(total // 60)}:{total % 60:04.1f} total. "
              "Timed at 160 words per minute plus a short pause after each line. Each timestamp is when that "
              "line should start.\n")
    (HERE / "SCRIPT_PRO.md").write_text(header + "\n".join(script) + "\n")
    print("wrote finger_lock_pro.mp4 and SCRIPT_PRO.md")


if __name__ == "__main__":
    main()
