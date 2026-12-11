"""FingerNet inference in plain NumPy (no PyTorch needed on the UnoQ).

`export_for_unoq.py` turns the trained PyTorch weights into finger_model.npz
(BatchNorm folded into the conv layers) and `forward()` below reproduces
common.FingerNet in eval mode. Input: 64x64 float image in [0, 1].
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _conv(x, w, b, pad):
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    win = sliding_window_view(xp, w.shape[2:], axis=(1, 2))        # (C, H, W, k, k)
    out = np.tensordot(w, win, axes=([1, 2, 3], [0, 3, 4]))        # (O, H, W)
    return out + b[:, None, None]


def _maxpool2(x):
    c, h, w = x.shape
    return x.reshape(c, h // 2, 2, w // 2, 2).max(axis=(2, 4))


def _avgpool_to4(x):
    c, h, w = x.shape
    return x.reshape(c, 4, h // 4, 4, w // 4).mean(axis=(2, 4))


class NumpyFingerNet:
    def __init__(self, npz_path):
        self.p = dict(np.load(npz_path))

    def forward(self, img):
        """img: (64, 64) float32 in [0, 1] -> class probabilities (6,)."""
        p = self.p
        x = img[None].astype(np.float32)
        x = (x - x.mean()) / (x.std(ddof=1) + 1e-4)    # per-image standardisation (torch .std is unbiased)
        x1 = _maxpool2(np.maximum(_conv(x, p["w1"], p["b1"], 2), 0))
        x2 = _maxpool2(np.maximum(_conv(x1, p["w2"], p["b2"], 1), 0))
        x3 = _maxpool2(np.maximum(_conv(x2, p["w3"], p["b3"], 1), 0))
        feats = np.concatenate([_avgpool_to4(t).ravel() for t in (x1, x2, x3)])
        logits = p["fc_w"] @ feats + p["fc_b"]
        e = np.exp(logits - logits.max())
        return e / e.sum()
