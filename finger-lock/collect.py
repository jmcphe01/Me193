"""Data collection GUI.

    python collect.py

1. Use the sliders so the green square covers your black plate (and nothing else).
2. Pick a class (none / 1-5), press START (or SPACE), move your hand around a little
   and change its pose slightly, press STOP. Each START..STOP is one "burst".
3. Repeat for every class, several times, ideally with different people's hands.

Images are saved as 128x128 grayscale PNGs in data/<class>/. Crop settings are saved
to config.json and reused by train.py and lock.py.
"""
import time
import tkinter as tk
from tkinter import messagebox

import cv2

from common import (CLASS_NAMES, DATA_DIR, SAVE_SIZE, IMG_SIZE, crop_gray,
                    load_config, open_camera, roi_box, save_config)

CAPTURE_INTERVAL = 0.12   # seconds between saved frames while recording (~8 / s)
PREVIEW_MS = 30


def next_burst_id():
    ids = [int(p.stem.split("_")[0][1:]) for p in DATA_DIR.glob("*/b*_*.png")]
    return max(ids, default=-1) + 1


class App:
    def __init__(self, root):
        self.root = root
        root.title("Finger lock - data collection")
        self.cfg = load_config()
        self.cap = open_camera(self.cfg["camera_index"])
        for name in CLASS_NAMES:
            (DATA_DIR / name).mkdir(parents=True, exist_ok=True)

        self.cls = tk.StringVar(value=CLASS_NAMES[1])
        self.recording = False
        self.burst = None
        self.burst_files = []      # files written by the most recent burst
        self.idx = 0
        self.last_save = 0.0

        left = tk.Frame(root)
        left.grid(row=0, column=0, padx=8, pady=8)
        self.video = tk.Label(left)
        self.video.pack()

        right = tk.Frame(root)
        right.grid(row=0, column=1, padx=8, pady=8, sticky="n")

        tk.Label(right, text="Class (number of fingers)", font=("Helvetica", 13, "bold")).pack(anchor="w")
        self.count_labels = {}
        for name in CLASS_NAMES:
            row = tk.Frame(right)
            row.pack(anchor="w", fill="x")
            tk.Radiobutton(row, text=("no hand" if name == "none" else name), value=name,
                           variable=self.cls, command=self.on_class_change,
                           font=("Helvetica", 14), width=8, anchor="w").pack(side="left")
            self.count_labels[name] = tk.Label(row, text="0", font=("Helvetica", 14), width=6, anchor="e")
            self.count_labels[name].pack(side="left")

        self.btn = tk.Button(right, text="START  (space)", font=("Helvetica", 16, "bold"),
                             bg="#2e9e4f", fg="black", width=16, height=2, command=self.toggle)
        self.btn.pack(pady=10)
        tk.Button(right, text="Delete last burst", command=self.delete_last).pack(fill="x")
        self.status = tk.Label(right, text="", font=("Helvetica", 12), wraplength=220, justify="left")
        self.status.pack(pady=6, anchor="w")

        tk.Label(right, text="Crop square (saved)", font=("Helvetica", 12, "bold")).pack(anchor="w", pady=(10, 0))
        self.sliders = {}
        for key, label, lo, hi in [("roi_size", "size", 0.2, 1.0), ("roi_cx", "x", 0.0, 1.0), ("roi_cy", "y", 0.0, 1.0)]:
            s = tk.Scale(right, from_=lo, to=hi, resolution=0.01, orient="horizontal", label=label,
                         length=220, command=lambda v, k=key: self.on_slider(k, v))
            s.set(self.cfg[key])
            s.pack()
            self.sliders[key] = s

        tk.Label(right, text="What the network sees:", font=("Helvetica", 11)).pack(anchor="w", pady=(8, 0))
        self.thumb = tk.Label(right)
        self.thumb.pack(anchor="w")

        root.bind("<space>", lambda e: self.toggle())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh_counts()
        self.tick()

    # ---- callbacks
    def on_slider(self, key, value):
        self.cfg[key] = float(value)

    def on_class_change(self):
        if self.recording:
            self.toggle()

    def refresh_counts(self):
        for name, lbl in self.count_labels.items():
            lbl.config(text=str(len(list((DATA_DIR / name).glob("*.png")))))

    def toggle(self):
        if not self.recording:
            self.burst = next_burst_id()
            self.burst_files, self.idx = [], 0
            self.recording = True
            self.btn.config(text="STOP  (space)", bg="#d64545")
            self.status.config(text=f"Recording class '{self.cls.get()}' ... move your hand a little.")
        else:
            self.recording = False
            self.btn.config(text="START  (space)", bg="#2e9e4f")
            self.status.config(text=f"Saved {len(self.burst_files)} images (burst {self.burst}).")
            save_config(self.cfg)
            self.refresh_counts()

    def delete_last(self):
        if self.recording or not self.burst_files:
            return
        for f in self.burst_files:
            f.unlink(missing_ok=True)
        self.status.config(text=f"Deleted {len(self.burst_files)} images.")
        self.burst_files = []
        self.refresh_counts()

    def close(self):
        save_config(self.cfg)
        self.cap.release()
        self.root.destroy()

    # ---- main loop
    def tick(self):
        ok, frame = self.cap.read()
        if ok:
            now = time.time()
            if self.recording and now - self.last_save >= CAPTURE_INTERVAL:
                img = crop_gray(frame, self.cfg, SAVE_SIZE)
                path = DATA_DIR / self.cls.get() / f"b{self.burst}_{self.idx:04d}.png"
                cv2.imwrite(str(path), img)
                self.burst_files.append(path)
                self.idx += 1
                self.last_save = now
                self.status.config(text=f"Recording '{self.cls.get()}': {self.idx} images")

            shown = frame.copy()
            x0, y0, x1, y1 = roi_box(frame.shape, self.cfg)
            color = (0, 0, 255) if self.recording else (0, 255, 0)
            cv2.rectangle(shown, (x0, y0), (x1, y1), color, 3)
            self.video.config(image=self.to_photo(shown))
            self.thumb.config(image=self.to_photo(
                cv2.resize(crop_gray(frame, self.cfg, IMG_SIZE), (128, 128), interpolation=cv2.INTER_NEAREST)))
        self.root.after(PREVIEW_MS, self.tick)

    def to_photo(self, img):
        ok, png = cv2.imencode(".png", img)
        photo = tk.PhotoImage(data=png.tobytes())
        self._keep = getattr(self, "_keep", {})
        self._keep[id(img.shape), img.ndim] = photo   # stop Tk garbage-collecting it
        return photo


if __name__ == "__main__":
    root = tk.Tk()
    try:
        App(root)
    except RuntimeError as e:
        messagebox.showerror("Camera", str(e))
        raise
    root.mainloop()
