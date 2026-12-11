"""The finger lock.

    python lock.py [--code 2 5 3] [--headless]

Flow:  IDLE (LEDs off)  --button-->  ARMED (LEDs on)  --3 digits-->  UNLOCKED / DENIED  --> IDLE

A digit counts when the network holds the same answer (1-5) with high confidence for
HOLD_FRAMES frames in a row. Then you must take your hand away (class "none") before the
next digit is accepted, so holding one pose can't enter the same digit three times.

Until the real button exists, press SPACE in the preview window instead.
Hardware (button, LEDs, lock servo/relay) is stubbed out below -- search for "HARDWARE".
"""
import argparse
import time

import cv2
import torch

from common import CLASS_NAMES, load_config, load_model, open_camera, preprocess, roi_box

SECRET_CODE = [2, 5, 3]      # three different numbers, 1-5
HOLD_FRAMES = 8              # consecutive agreeing frames needed to accept a digit
MIN_CONFIDENCE = 0.80
CLEAR_CONFIDENCE = 0.50      # looser: an empty plate only has to be the best guess
CLEAR_FRAMES = 4             # consecutive "none" frames needed between digits
ENTRY_TIMEOUT = 20.0         # seconds to enter the code before going back to idle
RESULT_SECONDS = 3.0         # how long UNLOCKED / DENIED is shown / the lock stays open


# ------------------------------------------------------------ HARDWARE ----
# Fill these in on the UnoQ. Left commented out so the script runs on a laptop.
#
# from gpiozero import Button, LED, Servo      # or whatever the UnoQ exposes
# button = Button(2)
# leds = LED(3)
# servo = Servo(4)

def button_pressed():
    """True when the physical button was pressed since the last call."""
    # return button.is_pressed
    return False          # laptop: SPACE key is handled in the main loop instead


def set_leds(on):
    # leds.on() if on else leds.off()
    pass


def set_lock(open_):
    # servo.max() if open_ else servo.min()
    pass
# ------------------------------------------------------------------------


@torch.no_grad()
def predict(model, frame, cfg):
    probs = torch.softmax(model(preprocess(frame, cfg)), dim=1)[0]
    conf, idx = probs.max(0)
    return idx.item(), conf.item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", type=int, nargs=3, default=SECRET_CODE)
    ap.add_argument("--headless", action="store_true", help="no preview window (for the UnoQ)")
    args = ap.parse_args()

    cfg = load_config()
    model = load_model()
    cap = open_camera(cfg["camera_index"])

    state, entered = "IDLE", []
    last_label, streak = None, 0
    raw, conf = 0, 0.0
    need_clear = False
    deadline = result_until = 0.0
    message = "Press the button (SPACE)"
    set_leds(False)
    set_lock(False)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            now = time.time()
            key = cv2.waitKey(1) & 0xFF if not args.headless else 255
            if key == ord("q"):
                break

            if state == "IDLE":
                if button_pressed() or key == ord(" "):
                    state, entered, need_clear = "ARMED", [], False
                    last_label, streak = None, 0
                    deadline = now + ENTRY_TIMEOUT
                    set_leds(True)
                    message = "Show digit 1 of 3"

            elif state == "ARMED":
                raw, conf = predict(model, frame, cfg)
                if need_clear:
                    # waiting for the hand to leave: "none" (or anything that isn't confidently a digit)
                    label = 0 if (raw == 0 and conf >= CLEAR_CONFIDENCE) or conf < MIN_CONFIDENCE else None
                else:
                    label = raw if conf >= MIN_CONFIDENCE else None
                streak = streak + 1 if (label == last_label and label is not None) else (1 if label is not None else 0)
                last_label = label

                if need_clear:
                    if label == 0 and streak >= CLEAR_FRAMES:
                        need_clear = False
                        streak = 0
                elif label is not None and label != 0 and streak >= HOLD_FRAMES:
                    entered.append(label)
                    print("digit accepted:", label)
                    need_clear, streak, last_label = True, 0, None
                    message = f"Got {len(entered)} of 3 - remove hand" if len(entered) < 3 else ""

                if len(entered) == 3:
                    if entered == list(args.code):
                        state, message = "UNLOCKED", "UNLOCKED"
                        set_lock(True)
                    else:
                        state, message = "DENIED", "DENIED"
                    print(message, entered)
                    result_until = now + RESULT_SECONDS
                elif now > deadline:
                    state, message = "IDLE", "Timed out - press the button"
                    set_leds(False)
                elif not need_clear and len(entered) < 3:
                    message = f"Show digit {len(entered) + 1} of 3"

            elif state in ("UNLOCKED", "DENIED"):
                if now > result_until:
                    state, message = "IDLE", "Press the button (SPACE)"
                    set_lock(False)
                    set_leds(False)

            if not args.headless:
                shown = frame.copy()
                x0, y0, x1, y1 = roi_box(frame.shape, cfg)
                color = {"IDLE": (120, 120, 120), "ARMED": (0, 200, 255),
                         "UNLOCKED": (0, 200, 0), "DENIED": (0, 0, 255)}[state]
                cv2.rectangle(shown, (x0, y0), (x1, y1), color, 3)
                cv2.putText(shown, message, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
                cv2.putText(shown, f"sees: {CLASS_NAMES[raw]} ({conf:.0%})" if state == "ARMED" else "", (10, 105),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.putText(shown, "entered: " + " ".join("*" * len(entered)), (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.imshow("finger lock  (SPACE = button, q = quit)", shown)
    finally:
        set_leds(False)
        set_lock(False)
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
