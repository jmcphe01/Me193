# Betty's body: ESP32-S3 HTTP API

The ESP32-S3 inside Betty runs a plain HTTP server on port 80. The Uno Q hat calls it over
local Wi-Fi.

- Home Wi-Fi (PowderPuffGirls): `192.168.0.176`
- Tufts_Robot: `10.247.137.118`
- `http://betty-body.local` works where mDNS does.

All JSON replies have `"ok": true|false`. Use a 3 s timeout, except for `/record` (~35 s)
and `/imu/trace` (`ms` + 3 s).

The web server handles **one request at a time**. While `/record` or `/imu/trace` is
running, every other call waits, `/imu/events` polls included. Tips and pickups still
count during that time, because the IMU runs in its own task. The next poll after the
recording sees the raised counters.

## Status

### `GET /health`
```json
{"ok":true,"uptime_s":47,"ip":"192.168.0.176","rssi":-32,"free_psram":4821012,
 "playing":true,"imu":true,"squeeze":false,"mic":true}
```
`playing` is true while a clip is queued or sounding.

## Sound

### `POST /jingle?name=start|done|message|tune`
Plays a built-in synthesized jingle and replies at once:
```json
{"ok":true,"name":"start","seconds":1.05}
```
An unknown or missing name returns **400**.

| name      | length | sound | use |
|-----------|--------|-------|-----|
| `start`   | 1.05 s | rising C-major arpeggio with a sparkle | recording begins |
| `done`    | 1.05 s | falls, then lands on a C chord | recording saved |
| `message` | 1.05 s | high tick, then a two-tone bell "ding-dong" | a new message arrived |
| `tune`    | 10.8 s | original 7-bar music-box melody with a bass line | "play a song" |

### `POST /play_wav`
- **Body:** a 16-bit PCM WAV file (16 kHz mono is expected; any rate, and stereo, also work). Max 2 MB.
- **Reply:** 200 at once, `{"ok":true,"bytes":..,"rate":..,"seconds":..}`. 400 means it isn't a 16-bit PCM WAV; 413 means it is too big.
- Every clip is auto-gained so its peak plays at full volume (up to x8).

### How clips are ordered
Clips play in the order they arrive. So `POST /jingle?name=done` followed right away by
`POST /play_wav` plays the jingle and then the speech.
- A new jingle replaces a jingle that hasn't finished.
- Speech (`/play_wav`) stops the long `tune` at once, but it waits behind a short jingle.
- If earlier speech is still playing, the `/play_wav` request blocks until it ends. That was already the behavior before.

## Microphone

### `GET /record?ms=30000&silence_ms=3000`
Records from the INMP441 and replies with a 16 kHz, 16-bit mono WAV (`audio/wav`). The
call blocks while it records; use a ~35 s timeout.

| param | default | meaning |
|-------|---------|---------|
| `ms` | 3000 | maximum length, 100 to 30000 |
| `silence_ms` | 0 (off) | stop early: once speech has been heard, stop after this much quiet |
| `grace_ms` | 2000 | the silence clock doesn't run before this |
| `speech_rms` | 1500 | a 20 ms window louder than this counts as speech |
| `quiet_rms` | 700 | a 20 ms window quieter than this counts as silence |

How it behaves:
- It **first waits for playback to finish**, up to 15 s, so it doesn't record its own jingle or voice. Calling `/jingle?name=start` and then `/record` right away is fine: recording starts when the jingle ends.
- With `silence_ms` set:
  - It stops after `silence_ms` of quiet that follows speech.
  - If no speech is heard by `grace_ms + silence_ms` (5 s with the defaults), it stops with `X-Stop: no_speech`. The Uno Q can use that to say "I didn't hear anything".

Reply headers:

| header | value |
|--------|-------|
| `X-Duration-Ms` | real length of the clip |
| `X-Peak` | peak sample (0 to 32767) |
| `X-Speech` | `1` if speech was heard, else `0` (always `0` without `silence_ms`) |
| `X-Stop` | `max` (hit `ms`), `silence`, or `no_speech` |
| `X-Max-Rms` | loudest 20 ms window, for tuning |

`503 {"ok":false,"error":"no mic"}` if the mic didn't start.

## IMU

### `GET /imu`
```json
{"ok":true,"yaw":0.0,"pitch":2.1,"roll":-1.0,"orientation":"upright","calibrated":true}
```
`orientation` is one of `upright | upside_down | lying_down | shaken`.

### `POST /imu/calibrate` (add `?reset=1` to forget it)
Hold Betty still in her normal upright pose; this saves it. It returns 409 if she moved.

### `GET /imu/events`
```json
{"ok":true,"tipped":2,"picked_up":5,"tipped_ago_ms":8123,"picked_up_ago_ms":1200,"up":0.98}
```
- The counters run from boot. `*_ago_ms` is -1 before the first event.
- Poll about 4 times a second. React when a count rises: "Weee!" for `tipped`, "Can I have a hug?" for `picked_up`.
- If a count rose by more than one since the last poll, react once.
- If the counts go down, the board rebooted: take the new values as the baseline.
- `up` is the Z part of the smoothed gravity direction in her calibrated frame: 1 = upright, 0 = on her side, -1 = upside down.

How the events are detected (100 Hz):
- **tipped:** she was upright (`up > up_z`) for `arm_ms`, then `up < tip_z` for `tip_ms`. Each tip counts once. She must be upright again for `arm_ms` before the next one, and `tip_cool_ms` must have passed.
- **picked_up:**
  - She must be armed and upright.
  - The lift: raw vertical acceleration (calibrated Z) above `pick_g` for `pick_ms`.
  - Then for `pick_confirm_ms` she stays upright with no tip, and the gyro peak in that window reaches `pick_dps` (0 turns this check off).
  - Cooldown: `pick_cool_ms`.
  - A tip during the confirm window cancels the pickup. Setting her back upright doesn't count as a pickup, because she isn't armed until she has been upright for `arm_ms`.

### `GET /imu/tune` and `POST /imu/tune?key=value&...`
`GET` shows the thresholds. `POST` sets any subset of them and saves them in flash
(Preferences). `POST /imu/tune?reset=1` restores the defaults.
```json
{"ok":true,"up_z":0.75,"tip_z":0.45,"arm_ms":300,"tip_ms":300,"tip_cool_ms":2000,
 "pick_g":1.20,"pick_ms":50,"pick_confirm_ms":400,"pick_cool_ms":3000,"pick_dps":0}
```

### `GET /imu/trace?ms=5000[&format=csv]`
- Blocks for `ms` (max 15000), then returns 50 Hz samples in the calibrated frame.
- Columns: `t` (ms), `ax ay az` (g), `gx gy gz` (deg/s), `up`, `tipped`, `picked_up` (the counters, so you can see when events fired).
- JSON (the default): `{"ok":true,"hz":50,"cols":[...],"rows":[[0,0.01,-0.02,1.00,0,0,0,1.00,0,0],...]}`
- With `format=csv`: a header line, then one row per line.

## Legacy

### `GET /squeeze`
The BMP280 squeeze sensor is unplugged; its pins went to the MPU6050. This returns
`503 {"ok":false,"error":"squeeze sensor not responding"}`.
