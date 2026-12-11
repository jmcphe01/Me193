"""Package the trained model for the UnoQ app and check it against PyTorch.

    my_env/bin/python export_for_unoq.py [--app ~/ArduinoApps/finger-lock]

Writes finger_model.npz (BatchNorm folded in), and copies it together with
fingernet_np.py and config.json into <app>/python/. Re-run after every retrain
or crop change, then deploy the app.
"""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch

from common import CLASS_NAMES, CONFIG_PATH, DATA_DIR, HERE, IMG_SIZE, MODEL_PATH, load_model
from fingernet_np import NumpyFingerNet


def fold(conv, bn):
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = conv.weight * s[:, None, None, None]
    b = (conv.bias - bn.running_mean) * s + bn.bias
    return w.detach().numpy().astype(np.float32), b.detach().numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", default="~/ArduinoApps/finger-lock")
    args = ap.parse_args()
    out_dir = Path(args.app).expanduser() / "python"
    out_dir.mkdir(parents=True, exist_ok=True)

    m = load_model(MODEL_PATH)
    w1, b1 = fold(m.c1, m.bn1)
    w2, b2 = fold(m.c2, m.bn2)
    w3, b3 = fold(m.c3, m.bn3)
    npz = HERE / "finger_model.npz"
    np.savez(npz, w1=w1, b1=b1, w2=w2, b2=b2, w3=w3, b3=b3,
             fc_w=m.fc.weight.detach().numpy(), fc_b=m.fc.bias.detach().numpy())

    # Compare against PyTorch on real training images.
    net = NumpyFingerNet(npz)
    files = sorted(DATA_DIR.glob("*/*.png"))[::7]
    agree, worst = 0, 0.0
    for f in files:
        img = cv2.resize(cv2.imread(str(f), 0), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(img).float().div(255)
        with torch.no_grad():
            pt = torch.softmax(m(x[None, None]), 1)[0].numpy()
        npp = net.forward(x.numpy())
        agree += pt.argmax() == npp.argmax()
        worst = max(worst, float(np.abs(pt - npp).max()))
    print(f"numpy vs torch on {len(files)} images: {agree} same answer, max prob diff {worst:.2e}")
    if agree != len(files) or worst > 1e-3:
        raise SystemExit("MISMATCH - not copying.")

    for src in (npz, HERE / "fingernet_np.py", CONFIG_PATH):
        shutil.copy(src, out_dir / src.name)
    print("copied finger_model.npz, fingernet_np.py, config.json to", out_dir)
    print("classes:", CLASS_NAMES)


if __name__ == "__main__":
    main()
