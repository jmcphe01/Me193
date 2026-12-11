"""Shared pieces for the finger lock: camera, crop region, preprocessing, model.

Everything the camera sees goes through `preprocess()` -- collection, training and
the lock all use the same function, so the model never sees a mismatch.

Classes: 0 = empty plate (no hand), 1..5 = number of fingers held up.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
MODEL_PATH = HERE / "finger_model.pt"
CONFIG_PATH = HERE / "config.json"

CLASS_NAMES = ["none", "1", "2", "3", "4", "5"]
NUM_CLASSES = len(CLASS_NAMES)
IMG_SIZE = 64          # what the network sees (64x64 grayscale)
SAVE_SIZE = 128        # what collect.py stores on disk (room to downsample / augment)

DEFAULT_CONFIG = {
    "camera_index": 0,
    # Square crop of the camera frame, as fractions of frame height/width.
    "roi_cx": 0.5, "roi_cy": 0.5, "roi_size": 0.8,
}


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        cfg.update(json.loads(CONFIG_PATH.read_text()))
    return cfg


def save_config(cfg):
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2))


# ---------------------------------------------------------------- camera ----
def open_camera(index):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera {index}. Check macOS camera permission for your "
            "terminal/VS Code, or change camera_index in config.json.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    # Fixed lighting is the whole point of the box -- ask the camera not to "help".
    # (Ignored by webcams/drivers that don't support it.)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    return cap


def roi_box(frame_shape, cfg):
    """Pixel box (x0, y0, x1, y1) of the square region of interest."""
    h, w = frame_shape[:2]
    side = int(cfg["roi_size"] * min(h, w))
    cx, cy = int(cfg["roi_cx"] * w), int(cfg["roi_cy"] * h)
    x0 = int(np.clip(cx - side // 2, 0, w - side))
    y0 = int(np.clip(cy - side // 2, 0, h - side))
    return x0, y0, x0 + side, y0 + side


def crop_gray(frame, cfg, size):
    """Crop the ROI from a BGR frame, convert to grayscale, resize to size x size."""
    x0, y0, x1, y1 = roi_box(frame.shape, cfg)
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)


def preprocess(frame, cfg):
    """BGR camera frame -> float tensor (1, 1, 64, 64) with values in [0, 1]."""
    g = crop_gray(frame, cfg, IMG_SIZE)
    return torch.from_numpy(g).float().div(255.0)[None, None]


# ----------------------------------------------------------------- model ----
class FingerNet(nn.Module):
    """Three conv blocks of increasing width, pooling after each.

    Every block's pooled output is squeezed to a 4x4 map and all three are
    concatenated, so the final linear layer sees fine detail (block 1), mid-level
    shapes (block 2) and the overall hand layout (block 3) at the same time.

        input 1x64x64
        conv(1->8, 5x5)   + ReLU + maxpool -> 8x32x32   --> adaptive pool -> 8*16
        conv(8->16, 3x3)  + ReLU + maxpool -> 16x16x16  --> adaptive pool -> 16*16
        conv(16->32, 3x3) + ReLU + maxpool -> 32x8x8    --> adaptive pool -> 32*16
        concat (896) -> dropout -> linear -> 6 class scores (cross-entropy loss)
    """

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.c1 = nn.Conv2d(1, 8, 5, padding=2)
        self.c2 = nn.Conv2d(8, 16, 3, padding=1)
        self.c3 = nn.Conv2d(16, 32, 3, padding=1)
        self.bn1, self.bn2, self.bn3 = nn.BatchNorm2d(8), nn.BatchNorm2d(16), nn.BatchNorm2d(32)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear((8 + 16 + 32) * 16, num_classes)

    def forward(self, x):
        # Per-image standardisation: removes overall brightness / contrast / skin-tone
        # offsets before the network sees anything.
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        s = x.std(dim=(1, 2, 3), keepdim=True) + 1e-4
        x = (x - m) / s

        x1 = F.max_pool2d(F.relu(self.bn1(self.c1(x))), 2)
        x2 = F.max_pool2d(F.relu(self.bn2(self.c2(x1))), 2)
        x3 = F.max_pool2d(F.relu(self.bn3(self.c3(x2))), 2)
        feats = [F.adaptive_avg_pool2d(t, 4).flatten(1) for t in (x1, x2, x3)]
        return self.fc(self.drop(torch.cat(feats, dim=1)))


def load_model(path=MODEL_PATH):
    model = FingerNet()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()
