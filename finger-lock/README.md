# Finger Lock

A safe that unlocks when you hold up the right three finger counts (1–5) under a downward-facing camera. A small PyTorch CNN, trained from scratch on this computer with the same webcam, classifies each frame as **none / 1 / 2 / 3 / 4 / 5**. The trained `finger_model.pt` is then copied to the UnoQ (no training there).

## Setup

```sh
cd finger-lock && python3 -m venv my_env && my_env/bin/pip install -r requirements.txt
```

## Workflow

1. **Collect data** – `my_env/bin/python collect.py`
   - Slide the crop square so it covers just the black plate (saved to `config.json`, reused everywhere).
   - Pick a class, press START (or SPACE), wiggle/rotate the hand a little, press STOP. Each START→STOP is one *burst*.
   - Classes: `none` (empty plate – important, it separates the digits), `1`…`5`.
   - Aim for ~10+ bursts per class (~100–200 images each), several hand positions, different people. **3 is the hardest, so give it extra bursts.**
2. **Train** – `my_env/bin/python train.py` → `finger_model.pt`, `training_curves.png`, `confusion_matrix.png`, `augmentation_preview.png`.
3. **Run the lock** – `my_env/bin/python lock.py --code 2 5 3` (SPACE stands in for the button; `q` quits).

## Design

- **Grayscale + per-image standardisation** (inside the model) removes skin-tone and brightness offsets.
- **Crop** to a fixed square on the black plate → small 64×64 input, no zoom problems.
- **CNN** (`common.py: FingerNet`): 3 conv blocks (8→16→32 channels, 5×5 then 3×3), max-pool after each, every pooled map squeezed to 4×4 and concatenated, then one linear layer → 6 scores, cross-entropy loss.
- **Augmentation** (train.py, on the fly): rotation ±20°, shift ±15%, zoom ±15%, mirror, brightness/contrast, noise.
- **Validation split by burst**, not by image – consecutive frames are near-identical, so a random split would overstate accuracy.
- **Lock logic** (`lock.py`): a digit is accepted after 8 consecutive confident frames, then the hand must leave the plate (`none`) before the next digit. 20 s timeout; wrong code → DENIED.

## Hardware TODO (UnoQ)

`lock.py` has stubbed, commented-out `button_pressed()`, `set_leds()`, `set_lock()` under the `HARDWARE` banner. Fill in with the real GPIO/servo calls, then run with `--headless` and the same webcam and `config.json`. For consistent images, lock the webcam's exposure/focus if possible and keep the box light on.
