"""Cleaning untrusted text. test.mosquitto.org is public: anyone can publish to our
command topic, so every string from MQTT (and from the LLM) passes through here."""

_SMART = {
    "“": '"', "”": '"', "„": '"', "″": '"',
    "‘": "'", "’": "'", "′": "'",
    "–": "-", "—": "-", "…": "...", " ": " ",
}


def ascii_text(value, limit):
    """Printable ASCII only, whitespace collapsed, cut to `limit` characters."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="ignore")
    s = str(value)
    for k, v in _SMART.items():
        s = s.replace(k, v)
    s = "".join(c if 32 <= ord(c) < 127 else " " for c in s)
    s = " ".join(s.split())
    return s[:limit]
