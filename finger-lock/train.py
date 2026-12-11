"""Train FingerNet on the images in data/.

    python train.py [--epochs 40]

Outputs: finger_model.pt (weights for lock.py / the UnoQ), training_curves.png,
confusion_matrix.png, augmentation_preview.png.

Validation is split by *burst* (one START..STOP recording), not by image: frames in a
burst are near-duplicates, so a random split would leak and overstate accuracy.
"""
import argparse
import math
import random

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (CLASS_NAMES, DATA_DIR, HERE, IMG_SIZE, MODEL_PATH, NUM_CLASSES, FingerNet)

AUG_REPEAT = 4   # each epoch shows every training image this many times, each differently augmented


def load_dataset():
    X, y, bursts = [], [], []
    for label, name in enumerate(CLASS_NAMES):
        for p in sorted((DATA_DIR / name).glob("*.png")):
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            X.append(img)
            y.append(label)
            # Split group = one burst cut into 30-frame (~4 s) chunks. Whole recordings are too few
            # and too long to hold out (a class could end up with no validation images at all).
            burst, frame = p.stem.split("_")
            bursts.append(int(burst[1:]) * 100 + int(frame) // 30)
    if not X:
        raise SystemExit("No images found in data/. Run collect.py first.")
    X = torch.from_numpy(np.stack(X)).float().div(255.0)[:, None]
    return X, torch.tensor(y), np.array(bursts)


def split_by_burst(y, bursts, val_frac=0.2, seed=0):
    rng = random.Random(seed)
    val = np.zeros(len(y), dtype=bool)
    for c in range(NUM_CLASSES):
        ids = sorted(set(bursts[y.numpy() == c]))
        rng.shuffle(ids)
        n_val = int(round(len(ids) * val_frac)) if len(ids) >= 3 else 0
        val |= np.isin(bursts, ids[:n_val]) & (y.numpy() == c)
    if val.sum() == 0:
        print("WARNING: fewer than 3 bursts per class -- falling back to a random split "
              "(accuracy will look optimistic). Record more, shorter bursts.")
        idx = np.random.RandomState(seed).permutation(len(y))
        val[idx[: len(y) // 5]] = True
    return torch.from_numpy(~val), torch.from_numpy(val)


def augment(x):
    """Random rotation, shift, zoom, mirror, brightness/contrast and noise (batch, on-the-fly)."""
    b = x.shape[0]
    ang = (torch.rand(b) * 2 - 1) * math.radians(20)
    zoom = 1 + (torch.rand(b) * 2 - 1) * 0.15
    flip = (torch.rand(b) < 0.5).float() * 2 - 1           # -1 = mirror horizontally
    shift = (torch.rand(b, 2) * 2 - 1) * 0.15
    cos, sin = torch.cos(ang) / zoom, torch.sin(ang) / zoom
    theta = torch.stack([
        torch.stack([cos * flip, -sin, shift[:, 0]], 1),
        torch.stack([sin * flip, cos, shift[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    contrast = 1 + (torch.rand(b, 1, 1, 1) * 2 - 1) * 0.3
    bright = (torch.rand(b, 1, 1, 1) * 2 - 1) * 0.15
    x = (x - 0.5) * contrast + 0.5 + bright
    x = x + torch.randn_like(x) * 0.02
    return x.clamp(0, 1)


def save_augmentation_preview(X, y):
    fig, axes = plt.subplots(3, 8, figsize=(12, 5))
    for r in range(3):
        i = random.randrange(len(X))
        axes[r, 0].imshow(X[i, 0], cmap="gray", vmin=0, vmax=1)
        axes[r, 0].set_title(f"original ({CLASS_NAMES[y[i]]})", fontsize=8)
        aug = augment(X[i:i + 1].repeat(7, 1, 1, 1))
        for c in range(7):
            axes[r, c + 1].imshow(aug[c, 0], cmap="gray", vmin=0, vmax=1)
            axes[r, c + 1].set_title("augmented", fontsize=8)
    for a in axes.ravel():
        a.axis("off")
    fig.tight_layout()
    fig.savefig(HERE / "augmentation_preview.png", dpi=120)
    plt.close(fig)


@torch.no_grad()
def evaluate(model, X, y, device):
    model.eval()
    logits = torch.cat([model(X[i:i + 256].to(device)).cpu() for i in range(0, len(X), 256)])
    loss = F.cross_entropy(logits, y).item()
    pred = logits.argmax(1)
    return loss, (pred == y).float().mean().item(), pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    args = ap.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    X, y, bursts = load_dataset()
    counts = torch.bincount(y, minlength=NUM_CLASSES).tolist()
    print("images per class:", dict(zip(CLASS_NAMES, counts)))
    if min(counts) == 0:
        print("WARNING: some classes have no images:", [n for n, c in zip(CLASS_NAMES, counts) if c == 0])

    tr, va = split_by_burst(y, bursts)
    Xtr, ytr, Xva, yva = X[tr], y[tr], X[va], y[va]
    print(f"train {len(Xtr)}  val {len(Xva)}")
    save_augmentation_preview(Xtr, ytr)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = FingerNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    steps = args.epochs * math.ceil(len(Xtr) * AUG_REPEAT / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)

    hist = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_acc, best_state = -1, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(Xtr)).repeat(AUG_REPEAT)
        total = 0.0
        for i in range(0, len(order), args.batch):
            idx = order[i:i + args.batch]
            xb, yb = augment(Xtr[idx]).to(device), ytr[idx].to(device)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        vloss, vacc, _ = evaluate(model, Xva, yva, device)
        hist["train_loss"].append(total / len(order))
        hist["val_loss"].append(vloss)
        hist["val_acc"].append(vacc)
        print(f"epoch {epoch:3d}  train loss {hist['train_loss'][-1]:.4f}  val loss {vloss:.4f}  val acc {vacc:.3f}")
        if vacc >= best_acc:
            best_acc = vacc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    torch.save(best_state, MODEL_PATH)
    print(f"\nbest val accuracy {best_acc:.3f} -> saved {MODEL_PATH.name}")

    _, _, pred = evaluate(model, Xva, yva, device)
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for t, p in zip(yva.tolist(), pred.tolist()):
        cm[t, p] += 1

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(hist["train_loss"], label="train"); ax[0].plot(hist["val_loss"], label="val")
    ax[0].set(xlabel="epoch", ylabel="cross-entropy loss", title="Loss"); ax[0].legend()
    ax[1].plot(hist["val_acc"]); ax[1].set(xlabel="epoch", ylabel="accuracy", title="Validation accuracy", ylim=(0, 1.02))
    fig.tight_layout(); fig.savefig(HERE / "training_curves.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set(xticks=range(NUM_CLASSES), yticks=range(NUM_CLASSES), xticklabels=CLASS_NAMES,
           yticklabels=CLASS_NAMES, xlabel="predicted", ylabel="true", title="Validation confusion matrix")
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(HERE / "confusion_matrix.png", dpi=120); plt.close(fig)
    print("saved training_curves.png, confusion_matrix.png, augmentation_preview.png")


if __name__ == "__main__":
    main()
