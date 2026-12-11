"""Betty's mailbox: contacts and voice messages, kept on the Uno Q's own disk.

Two directions per contact:
  "to"    the kid recorded it on Betty, for that person (they hear it in the web app)
  "from"  that person recorded it in the web app, for the kid (Betty plays it)

Layout (under config.DATA_DIR, a hidden folder so deploys never overwrite it):
  contacts.json             [{"id": "jakey", "name": "Jakey", "color": "#..."}, ...]
  index.json                [{"id", "contact", "direction", "file", "created", "heard"}, ...]
  audio/<message id>.wav    16 kHz mono 16-bit
"""
import json
import re
import threading
import time
import uuid
from pathlib import Path

import config

COLORS = ["#ff7eb6", "#7ec8ff", "#ffd166", "#8be0a4", "#c3a6ff", "#ff9f68", "#6ee7e7", "#f7a8d8"]
DEFAULT_CONTACTS = [{"id": "mommy", "name": "Mommy", "color": COLORS[0]},
                    {"id": "jakey", "name": "Jakey", "color": COLORS[1]}]
MAX_CONTACTS = 8
MAX_NAME = 16


def contact_id(name):
    """'Grandma Sue' -> 'grandma sue' (lowercase letters, digits, single spaces)."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", str(name).lower())).strip()[:MAX_NAME]


class StoreError(Exception):
    pass


class MessageStore:
    def __init__(self, root=None):
        self.root = Path(root or config.DATA_DIR)
        self.audio = self.root / "audio"
        self.audio.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._contacts = self._load("contacts.json", None)
        if self._contacts is None:
            self._contacts = [dict(c) for c in DEFAULT_CONTACTS]
            self._save("contacts.json", self._contacts)
        self._index = self._load("index.json", [])
        self.on_change = lambda: None       # main.py: rebuild the LLM grammar on contact edits

    # ---- files ----
    def _load(self, name, default):
        try:
            return json.loads((self.root / name).read_text())
        except (OSError, ValueError):
            return default

    def _save(self, name, data):
        tmp = self.root / (name + ".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        tmp.replace(self.root / name)        # atomic: a crash never leaves half a file

    # ---- contacts ----
    def contacts(self):
        with self._lock:
            return [dict(c) for c in self._contacts]

    def contact_ids(self):
        return [c["id"] for c in self.contacts()]

    def contact(self, cid):
        cid = contact_id(cid)
        return next((c for c in self.contacts() if c["id"] == cid), None)

    def display_name(self, cid):
        c = self.contact(cid)
        return c["name"] if c else cid.title()

    def add_contact(self, name):
        name = re.sub(r"[^A-Za-z0-9 ]", "", str(name)).strip()[:MAX_NAME]
        cid = contact_id(name)
        if not cid:
            raise StoreError("name needs letters")
        with self._lock:
            if any(c["id"] == cid for c in self._contacts):
                raise StoreError("already a contact")
            if len(self._contacts) >= MAX_CONTACTS:
                raise StoreError(f"at most {MAX_CONTACTS} contacts")
            c = {"id": cid, "name": name, "color": COLORS[len(self._contacts) % len(COLORS)]}
            self._contacts.append(c)
            self._save("contacts.json", self._contacts)
        self.on_change()
        return dict(c)

    def remove_contact(self, cid):
        cid = contact_id(cid)
        with self._lock:
            before = len(self._contacts)
            self._contacts = [c for c in self._contacts if c["id"] != cid]
            if len(self._contacts) == before:
                raise StoreError("no such contact")
            self._save("contacts.json", self._contacts)
            for m in [m for m in self._index if m["contact"] == cid]:
                (self.audio / m["file"]).unlink(missing_ok=True)
            self._index = [m for m in self._index if m["contact"] != cid]
            self._save("index.json", self._index)
        self.on_change()

    # ---- messages ----
    def add(self, cid, direction, wav):
        if direction not in ("to", "from"):
            raise StoreError("direction must be to/from")
        if not self.contact(cid):
            raise StoreError("no such contact")
        mid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        with self._lock:
            (self.audio / f"{mid}.wav").write_bytes(wav)
            m = {"id": mid, "contact": contact_id(cid), "direction": direction,
                 "file": f"{mid}.wav", "created": time.time(), "heard": False,
                 "seconds": round(_wav_seconds(wav), 1)}
            self._index.append(m)
            self._save("index.json", self._index)
        return dict(m)

    def messages(self, cid=None):
        """Oldest first."""
        with self._lock:
            out = [dict(m) for m in self._index if cid is None or m["contact"] == contact_id(cid)]
        return sorted(out, key=lambda m: m["created"])

    def get(self, mid):
        return next((m for m in self.messages() if m["id"] == mid), None)

    def wav(self, mid):
        m = self.get(mid)
        if not m:
            raise StoreError("no such message")
        return (self.audio / m["file"]).read_bytes()

    def mark_heard(self, mid):
        with self._lock:
            for m in self._index:
                if m["id"] == mid:
                    m["heard"] = True
            self._save("index.json", self._index)

    def delete(self, mid):
        with self._lock:
            m = next((m for m in self._index if m["id"] == mid), None)
            if not m:
                raise StoreError("no such message")
            (self.audio / m["file"]).unlink(missing_ok=True)
            self._index = [x for x in self._index if x["id"] != mid]
            self._save("index.json", self._index)

    def unheard_for_kid(self):
        """Messages from contacts that Betty hasn't played yet, oldest first."""
        return [m for m in self.messages() if m["direction"] == "from" and not m["heard"]]

    def last_from(self, cid):
        msgs = [m for m in self.messages(cid) if m["direction"] == "from"]
        return msgs[-1] if msgs else None


def _wav_seconds(wav):
    import io
    import wave
    try:
        with wave.open(io.BytesIO(wav)) as w:
            return w.getnframes() / float(w.getframerate())
    except (wave.Error, EOFError, ZeroDivisionError):
        return 0.0
