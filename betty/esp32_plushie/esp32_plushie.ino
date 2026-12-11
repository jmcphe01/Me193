// Betty, body node: ESP32-S3-DevKitC N16R8 inside the unicorn.
//
// "Walkie-talkie Betty". Full API with examples: API.md next to this file.
// HTTP API (the Uno Q hat calls these over local Wi-Fi; 3 s timeout except /record, /imu/trace):
//   GET  /health    {"ok":true,"uptime_s":..,"ip":..,"rssi":..,"free_psram":..,"playing":..,
//                    "imu":..,"squeeze":..,"mic":..}   playing = a clip is queued or sounding
//   GET  /imu       {"ok":true,"yaw":..,"pitch":..,"roll":..,
//                    "orientation":"upright|upside_down|lying_down|shaken","calibrated":..}
//   POST /imu/calibrate          hold Betty in her normal upright pose; saved (survives reboots)
//   POST /imu/calibrate?reset=1  forget it (back to UP_AXIS)
//   GET  /imu/events  {"ok":true,"tipped":N,"picked_up":M,"tipped_ago_ms":..,"picked_up_ago_ms":..,"up":..}
//                     counters since boot; *_ago_ms = -1 before the first one. Poll and react
//                     when a count rises. Detected in a 100 Hz task, so they count even while
//                     /record or /imu/trace is holding the web server.
//   GET  /imu/trace?ms=5000[&format=csv]  blocks ms (max 15000); 50 Hz calibrated-frame rows
//                     t,ax,ay,az (g),gx,gy,gz (deg/s),up,tipped,picked_up. JSON: {"cols":[..],"rows":[[..],..]}
//   GET  /imu/tune    the tip/pickup thresholds (JSON)
//   POST /imu/tune?tip_z=0.45&pick_g=1.2...  set any of them; saved. ?reset=1 = defaults.
//   GET  /squeeze     the BMP280 is unplugged: 503 {"ok":false,...}
//   GET  /record?ms=30000&silence_ms=3000   records the INMP441 mic (max 30 s) and replies with a
//                     16 kHz 16-bit mono WAV. Blocks; first waits (<= 15 s) for playback to end.
//                     silence_ms (optional): stop once speech was heard and then this much quiet;
//                     the silence clock starts after a 2 s grace; no speech by grace + silence_ms
//                     also stops. Headers: X-Duration-Ms, X-Peak, X-Speech (1/0),
//                     X-Stop (max|silence|no_speech), X-Max-Rms. Optional speech_rms, quiet_rms, grace_ms.
//   POST /play_wav    body = a 16-bit PCM WAV (16 kHz mono expected, any rate works). Replies
//                     200 at once; auto-gain to full volume; queued after a playing jingle.
//   POST /jingle?name=start|done|message|tune  synthesized jingle, replies 200 at once
//                     {"ok":true,"name":..,"seconds":..}; unknown name = 400. start/done/message
//                     ~1 s, tune ~10.8 s (speech cuts the tune short).
//
// Arduino IDE settings: Board "ESP32S3 Dev Module", PSRAM "OPI PSRAM",
// Flash Size "16MB", USB CDC On Boot "Enabled". Needs esp32 core 3.x (ESP_I2S.h).
// Copy secrets.example.h to secrets.h first.
//
// Wiring (GPIO 35-37 are taken by the octal PSRAM; don't use them):
//   MAX98357A: BCLK -> 5, LRC -> 6, DIN -> 7, VIN -> 5V, GND -> GND, GAIN floating (9 dB).
//              Put a 100-470 uF capacitor across VIN/GND at the amp (brown-out guard).
//   MPU6050:   SDA -> 42, SCL -> 39, VCC -> 3V3, GND -> GND (address 0x68). It took over the
//              BMP280's wires on 2026-12-07; with both on the same pins the BMP280 is skipped.
//   INMP441:   SCK -> 15, WS -> 16, SD -> 17, L/R -> GND, VDD -> 3V3.
//   BMP280:    SDA -> 42, SCL -> 39, VCC -> 3V3, GND -> GND (own I2C bus, Wire1; 0x76 or
//              0x77). Sits in the sealed squeeze bulb: a squeeze raises the pressure.

#include <WiFi.h>
#include <WiFiMulti.h>
#include <WebServer.h>
#include <ESPmDNS.h>
#include <Wire.h>
#include <ESP_I2S.h>
#include <Preferences.h>
#include <ArduinoOTA.h>
#include "secrets.h"

// Declared up here so the Arduino prototype generator sees them.
struct WavInfo { uint32_t rate; uint16_t channels, bits; size_t dataOff, dataLen; };
struct RecResult { size_t n; int peak; bool speech; const char* stop; int maxRms; };

// ---------- Pins and tuning ----------
const int AMP_BCLK = 5, AMP_LRC = 6, AMP_DIN = 7;
const int IMU_SDA = 42, IMU_SCL = 39;   // was 8/9; now on the old squeeze-sensor wires
const uint8_t MPU_ADDR = 0x68;
const int BMP_SDA = 42, BMP_SCL = 39;
const int MIC_SCK = 15, MIC_WS = 16, MIC_SD = 17;
const uint32_t MIC_RATE = 16000;
const unsigned long MIC_MAX_MS = 30000;  // 30 s x 16 kHz x 2 B = 960 KB in PSRAM
const int MIC_SHIFT = 14;                // 32-bit I2S word -> 16-bit; lower = louder
// /record?silence_ms=...: loudness is the RMS of each 20 ms window (16-bit units).
// Speech starts at a window above SPEECH_RMS; afterwards, silence_ms of windows below
// QUIET_RMS ends the clip. Override per call with speech_rms= / quiet_rms= / grace_ms=.
const int SPEECH_RMS = 1500;
const int QUIET_RMS = 700;
const unsigned long GRACE_MS = 2000;     // the silence clock doesn't run before this
const unsigned long PLAY_WAIT_MS = 15000; // /record first waits for playback to finish

// Squeeze: pressure above the slow baseline. On/off thresholds differ (hysteresis)
// so a wobbly squeeze doesn't flicker. Tune with GET /squeeze while squeezing.
// Measured on the real bulb: noise < 40 Pa, a hug/lean ~120 Pa (counts, on purpose), a squeeze
// 350 Pa (slow start) to 35 kPa (hard). Releasing can rebound to -4 kPa for ~0.5 s.
const float SQUEEZE_ON_PA = 100.0f;
const float SQUEEZE_OFF_PA = 50.0f;
const float BASELINE_ALPHA = 0.002f;     // ~10 s time constant at 50 Hz: follows weather/heat
const float BASELINE_BAND_PA = 200.0f;   // only learn the baseline while near it (not during rebound)
const unsigned long SQUEEZE_MIN_MS = 60; // shorter blips are ignored
const unsigned long SQUEEZE_MERGE_MS = 500; // a wobble this soon after release is the same squeeze
const unsigned long SQUEEZE_MAX_MS = 20000; // "held" longer than this = the baseline moved; relearn

const float VOLUME = 1.0f;               // software gain; was 0.75 as a brown-out guard on 5V
const float MAX_BOOST = 8.0f;            // auto-gain: each clip is raised so its peak hits full
                                         // scale, but never more than this (keeps hiss down)
const size_t MAX_WAV_BYTES = 2 * 1024 * 1024;   // ~60 s at 16 kHz mono, lives in PSRAM
const char* HOSTNAME = "betty-body";     // http://betty-body.local where mDNS works

// Default "up" axis until POST /imu/calibrate saves her real upright pose.
// 2 = Z axis. Use -2 if the board is mounted upside down, 0/1 for X/Y.
const int UP_AXIS = 2;
const float GYRO_DEADBAND_DPS = 1.5f;    // ignore yaw rates below this (drift guard)
const float SHAKE_G = 0.6f;              // accel deviation from 1 g that counts as a shake
const unsigned long SHAKE_HOLD_MS = 1500;

WebServer server(80);
WiFiMulti wifiMulti;
I2SClass i2s;                         // speaker (TX)
I2SClass mic;                         // INMP441 (RX), its own I2S port
bool micOk = false;
int16_t* micBuf = nullptr;

// ---------- Audio: upload buffer, jingles and a small play queue ----------
// Two buffers: wavBuf (POST /play_wav uploads) and jingBuf (synthesized jingles). Clips
// play in the order they arrive, so "jingle, then speech" sounds right. A new jingle
// replaces an older one that hasn't finished; speech stops the long "tune" but waits
// for a short jingle (and for earlier speech) to end.
uint8_t* wavBuf = nullptr;
size_t wavLen = 0;
uint8_t* jingBuf = nullptr;
size_t jingLen = 0;
bool uploadOverflow = false;

enum ClipKind : int8_t { CLIP_NONE = -1, CLIP_WAV = 0, CLIP_JINGLE = 1 };
struct Clip { const uint8_t* buf; size_t len; ClipKind kind; bool interruptible; };
Clip playQ[4];
int playQn = 0;
portMUX_TYPE playMux = portMUX_INITIALIZER_UNLOCKED;
volatile ClipKind playingKind = CLIP_NONE;
volatile bool playingInterruptible = false;
volatile bool stopPlay = false;
volatile bool playing = false;        // something is queued or sounding

bool queuedOrPlaying(ClipKind k) {
  bool r = playingKind == k;
  portENTER_CRITICAL(&playMux);
  for (int i = 0; i < playQn; i++) r |= playQ[i].kind == k;
  portEXIT_CRITICAL(&playMux);
  return r;
}

void enqueueClip(const uint8_t* buf, size_t len, ClipKind kind, bool interruptible) {
  portENTER_CRITICAL(&playMux);
  if (playQn < 4) playQ[playQn++] = {buf, len, kind, interruptible};
  playing = true;
  portEXIT_CRITICAL(&playMux);
}

// Drops queued clips of this kind and stops it if it is sounding; returns once it's quiet.
void cancelClip(ClipKind kind) {
  portENTER_CRITICAL(&playMux);
  int j = 0;
  for (int i = 0; i < playQn; i++) if (playQ[i].kind != kind) playQ[j++] = playQ[i];
  playQn = j;
  if (playingKind == kind) stopPlay = true;
  portEXIT_CRITICAL(&playMux);
  while (playingKind == kind) delay(1);
}


bool parseWav(const uint8_t* b, size_t n, WavInfo& w) {
  if (n < 44 || memcmp(b, "RIFF", 4) || memcmp(b + 8, "WAVE", 4)) return false;
  size_t p = 12;
  bool fmt = false;
  while (p + 8 <= n) {
    uint32_t sz = b[p + 4] | b[p + 5] << 8 | b[p + 6] << 16 | (uint32_t)b[p + 7] << 24;
    if (!memcmp(b + p, "fmt ", 4) && p + 24 <= n) {
      w.channels = b[p + 10] | b[p + 11] << 8;
      w.rate = b[p + 12] | b[p + 13] << 8 | b[p + 14] << 16 | (uint32_t)b[p + 15] << 24;
      w.bits = b[p + 22] | b[p + 23] << 8;
      fmt = true;
    } else if (!memcmp(b + p, "data", 4)) {
      w.dataOff = p + 8;
      w.dataLen = min((size_t)sz, n - w.dataOff);
      return fmt && w.bits == 16 && (w.channels == 1 || w.channels == 2);
    }
    p += 8 + sz + (sz & 1);
  }
  return false;
}

void audioTask(void*) {
  int16_t out[256];
  for (;;) {
    Clip c;
    bool have = false;
    portENTER_CRITICAL(&playMux);
    if (playQn) {
      c = playQ[0];
      for (int i = 1; i < playQn; i++) playQ[i - 1] = playQ[i];
      playQn--;
      playingKind = c.kind; playingInterruptible = c.interruptible; stopPlay = false;
      have = true;
    } else {
      playing = playingKind != CLIP_NONE;
    }
    portEXIT_CRITICAL(&playMux);
    if (!have) { vTaskDelay(pdMS_TO_TICKS(5)); continue; }
    WavInfo w;
    if (!parseWav(c.buf, c.len, w)) { Serial.println("play: bad WAV"); playingKind = CLIP_NONE; continue; }
    i2s.end();
    i2s.setPins(AMP_BCLK, AMP_LRC, AMP_DIN);
    if (!i2s.begin(I2S_MODE_STD, w.rate, I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO)) {
      Serial.println("play: I2S begin failed"); playingKind = CLIP_NONE; continue;
    }
    Serial.printf("play %s: %u Hz, %u ch, %.2f s\n", c.kind == CLIP_JINGLE ? "jingle" : "wav",
                  (unsigned)w.rate, w.channels, w.dataLen / (2.0f * w.channels * w.rate));
    const int16_t* s = (const int16_t*)(c.buf + w.dataOff);
    size_t frames = w.dataLen / (2 * w.channels);
    int32_t peak = 1;                   // normalize: every clip plays at full volume
    for (size_t i = 0; i < frames; i++) {
      int32_t v = s[i * w.channels];
      if (w.channels == 2) v = (v + s[i * 2 + 1]) / 2;
      if (abs(v) > peak) peak = abs(v);
    }
    float gain = min(32000.0f / peak, MAX_BOOST) * VOLUME;
    for (size_t i = 0; i < frames && !stopPlay;) {
      size_t k = 0;
      for (; k < 256 && i < frames; k++, i++) {
        int32_t v = s[i * w.channels];
        if (w.channels == 2) v = (v + s[i * 2 + 1]) / 2;
        float o = v * gain;
        out[k] = (int16_t)(o > 32767 ? 32767 : o < -32767 ? -32767 : o);
      }
      i2s.write((uint8_t*)out, k * 2);
    }
    if (stopPlay) Serial.println("play: stopped");
    memset(out, 0, sizeof(out));       // flush silence so the amp doesn't pop
    for (int j = 0; j < 8; j++) i2s.write((uint8_t*)out, sizeof(out));
    playingKind = CLIP_NONE;
  }
}

void handlePlayDone() {
  if (uploadOverflow) { server.send(413, "application/json", "{\"ok\":false,\"error\":\"too big\"}"); return; }
  WavInfo w;
  if (!parseWav(wavBuf, wavLen, w)) { server.send(400, "application/json", "{\"ok\":false,\"error\":\"not 16-bit PCM WAV\"}"); return; }
  enqueueClip(wavBuf, wavLen, CLIP_WAV, false);
  char msg[96];
  snprintf(msg, sizeof msg, "{\"ok\":true,\"bytes\":%u,\"rate\":%u,\"seconds\":%.2f}",
           (unsigned)wavLen, (unsigned)w.rate, w.dataLen / (2.0 * w.channels * w.rate));
  server.send(200, "application/json", msg);
}

void handlePlayUpload() {             // raw body arrives in chunks
  HTTPRaw& raw = server.raw();
  if (raw.status == RAW_START) {
    if (playingKind == CLIP_JINGLE && playingInterruptible) cancelClip(CLIP_JINGLE);  // the tune
    unsigned long t0 = millis();      // wavBuf is still in use: let earlier speech finish
    while (queuedOrPlaying(CLIP_WAV) && millis() - t0 < 60000) delay(2);
    wavLen = 0; uploadOverflow = false;
  } else if (raw.status == RAW_WRITE) {
    if (wavLen + raw.currentSize > MAX_WAV_BYTES) { uploadOverflow = true; return; }
    memcpy(wavBuf + wavLen, raw.buf, raw.currentSize);
    wavLen += raw.currentSize;
  }
}

// ---------- Jingles: little music-box tunes synthesized into jingBuf ----------
const uint32_t JING_RATE = 16000;
const size_t JING_MAX_BYTES = 44 + 13 * JING_RATE * 2;   // 13 s
int16_t sineTab[1024];

float midiHz(int m) { return 440.0f * powf(2.0f, (m - 69) / 12.0f); }

// Adds one plucked/bell note: fast attack, exponential decay (tau), a short fade at the end.
void addNote(int16_t* d, size_t total, float startMs, float ringMs, int midi, float amp, float tauMs) {
  size_t s0 = startMs * JING_RATE / 1000, n = ringMs * JING_RATE / 1000;
  if (s0 >= total) return;
  if (s0 + n > total) n = total - s0;
  uint32_t ph = 0, inc = (uint32_t)(midiHz(midi) / JING_RATE * 4294967296.0);
  float env = 1, decay = expf(-1000.0f / (tauMs * JING_RATE));
  size_t att = JING_RATE * 4 / 1000, rel = JING_RATE * 15 / 1000;
  for (size_t i = 0; i < n; i++, ph += inc, env *= decay) {
    float e = env * amp;
    if (i < att) e *= (float)i / att;
    if (i + rel > n) e *= (float)(n - i) / rel;
    // music-box timbre: fundamental + a little 2nd and 3rd harmonic
    float v = sineTab[ph >> 22] + 0.35f * sineTab[(ph * 2) >> 22] + 0.12f * sineTab[(ph * 3) >> 22];
    int32_t x = d[s0 + i] + (int32_t)(v * e / 32767.0f);
    d[s0 + i] = x > 32767 ? 32767 : x < -32767 ? -32767 : x;
  }
}

struct Step { uint8_t midi, len; };   // midi 0 = rest; len in eighth notes

// Returns the clip length in bytes (0 = unknown name).
size_t makeJingle(const String& name, bool& interruptible) {
  float totalMs;
  interruptible = false;
  if (name == "start" || name == "done" || name == "message") totalMs = 1050;
  else if (name == "tune") { totalMs = 10800; interruptible = true; }
  else return 0;
  size_t total = totalMs * JING_RATE / 1000;
  int16_t* d = (int16_t*)(jingBuf + 44);
  memset(d, 0, total * 2);
  if (name == "start") {              // rising C major arpeggio with a sparkle on top
    addNote(d, total, 0, 300, 72, 9000, 110);     // C5
    addNote(d, total, 110, 300, 76, 9000, 110);   // E5
    addNote(d, total, 220, 300, 79, 9000, 110);   // G5
    addNote(d, total, 330, 700, 84, 10000, 220);  // C6
    addNote(d, total, 330, 700, 88, 4000, 200);   // E6
    addNote(d, total, 480, 520, 91, 3500, 140);   // G6 sparkle
  } else if (name == "done") {        // falls, then lands home: "got it!"
    addNote(d, total, 0, 260, 86, 8000, 100);     // D6
    addNote(d, total, 120, 260, 83, 8000, 100);   // B5
    addNote(d, total, 240, 300, 79, 8000, 110);   // G5
    addNote(d, total, 400, 650, 84, 10000, 220);  // C6
    addNote(d, total, 400, 650, 76, 5000, 220);   // E5
    addNote(d, total, 400, 650, 72, 4000, 240);   // C5
  } else if (name == "message") {     // bright pickup, then a two-tone bell "ding-dong"
    addNote(d, total, 0, 120, 93, 3500, 50);      // A6 tick
    addNote(d, total, 80, 600, 88, 10000, 260);   // E6 ding
    addNote(d, total, 80, 600, 100, 2000, 120);   // E7 shimmer
    addNote(d, total, 360, 690, 84, 10000, 320);  // C6 dong
    addNote(d, total, 360, 690, 96, 1800, 140);   // C7 shimmer
  } else {                            // "tune": an original 7-bar music-box melody in C
    static const Step mel[] = {
      {72,2},{76,1},{79,1},{81,2},{79,2},   {77,1},{81,1},{79,1},{76,1},{74,4},
      {76,1},{79,1},{84,2},{83,1},{81,1},{79,2},   {81,1},{77,1},{76,1},{74,1},{76,4},
      {72,2},{76,1},{79,1},{81,2},{84,2},   {86,1},{84,1},{81,1},{79,1},{76,2},{79,2},
      {77,1},{81,1},{79,1},{71,1},{72,4}};
    static const Step bass[] = {
      {60,4},{67,4}, {65,4},{67,4}, {60,4},{64,4}, {65,4},{67,4},
      {60,4},{69,4}, {65,4},{60,4}, {65,2},{67,2},{60,4}};
    const float E = 180;              // ms per eighth note
    float t = 0;
    for (const Step& s : mel) {
      float dur = s.len * E;
      bool last = &s == &mel[sizeof mel / sizeof mel[0] - 1];
      if (s.midi) addNote(d, total, t, last ? 900 : dur * 1.25f, s.midi, 9000, last ? 350 : dur * 0.5f + 60);
      t += dur;
    }
    t = 0;
    for (const Step& s : bass) {
      float dur = s.len * E;
      bool last = &s == &bass[sizeof bass / sizeof bass[0] - 1];
      addNote(d, total, t, last ? 900 : dur, s.midi, 4000, last ? 400 : dur * 0.6f);
      t += dur;
    }
  }
  uint32_t dataLen = total * 2;
  uint8_t* h = jingBuf;
  static const uint8_t hdr[44] = {'R','I','F','F',0,0,0,0,'W','A','V','E','f','m','t',' ',16,0,0,0,
                                  1,0,1,0,0,0,0,0,0,0,0,0,2,0,16,0,'d','a','t','a',0,0,0,0};
  memcpy(h, hdr, 44);
  auto put32 = [&](int o, uint32_t v) { for (int i = 0; i < 4; i++) h[o + i] = v >> (8 * i); };
  put32(4, 36 + dataLen); put32(24, JING_RATE); put32(28, JING_RATE * 2); put32(40, dataLen);
  return 44 + dataLen;
}

void handleJingle() {
  String name = server.arg("name");
  if (name != "start" && name != "done" && name != "message" && name != "tune") {
    server.send(400, "application/json", "{\"ok\":false,\"error\":\"name must be start|done|message|tune\"}");
    return;
  }
  if (!jingBuf) { server.send(503, "application/json", "{\"ok\":false,\"error\":\"no PSRAM\"}"); return; }
  cancelClip(CLIP_JINGLE);            // a newer jingle replaces an unfinished one
  bool interruptible;
  jingLen = makeJingle(name, interruptible);
  enqueueClip(jingBuf, jingLen, CLIP_JINGLE, interruptible);
  char msg[96];
  snprintf(msg, sizeof msg, "{\"ok\":true,\"name\":\"%s\",\"seconds\":%.2f}", name.c_str(),
           (jingLen - 44) / (2.0 * JING_RATE));
  server.send(200, "application/json", msg);
}

// ---------- IMU: MPU6050 read directly over I2C ----------
// Runs in its own task (imuTask, 100 Hz) so tips and pickups still count while a
// blocking HTTP call such as /record or /imu/trace holds the web server.
float pitch = 0, roll = 0, yaw = 0;
float gyroBias[3] = {0, 0, 0};
float accelG[3] = {0, 0, 1};          // Betty frame (calibrated: +Z = her up), in g
float gyroB[3] = {0, 0, 0};           // Betty frame, deg/s
float rawAccel[3] = {0, 0, 1};        // sensor frame, in g (for calibration)
unsigned long lastImuUs = 0, lastShakeMs = 0;
volatile bool imuOk = false;
bool imuCalibrated = false;
float upVec[3] = {0, 0, 1};           // gravity direction (sensor frame) when she sits upright
float R[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};   // sensor frame -> Betty frame (up = +Z)
Preferences prefs;
SemaphoreHandle_t imuLock;            // guards Wire and R

// R rotates upVec onto +Z (Rodrigues), so pitch/roll read 0 in her calibrated pose no
// matter how the board sits inside her.
void setUp(float ux, float uy, float uz) {
  float n = sqrtf(ux * ux + uy * uy + uz * uz);
  if (n < 0.3f) return;
  ux /= n; uy /= n; uz /= n;
  upVec[0] = ux; upVec[1] = uy; upVec[2] = uz;
  float v[3] = {uy, -ux, 0};          // u x z
  float c = uz, s2 = v[0] * v[0] + v[1] * v[1];
  float I[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  if (s2 < 1e-8f) {
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) R[i][j] = I[i][j];
    if (c < 0) { R[1][1] = -1; R[2][2] = -1; }   // flipped: 180 deg about X
    return;
  }
  float K[3][3] = {{0, -v[2], v[1]}, {v[2], 0, -v[0]}, {-v[1], v[0], 0}};
  float k = (1 - c) / s2;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {
      float kk = 0;
      for (int m = 0; m < 3; m++) kk += K[i][m] * K[m][j];
      R[i][j] = I[i][j] + K[i][j] + kk * k;
    }
}

void rotate(const float in[3], float out[3]) {
  for (int i = 0; i < 3; i++) out[i] = R[i][0] * in[0] + R[i][1] * in[1] + R[i][2] * in[2];
}

void loadCalibration() {
  prefs.begin("imu", true);
  imuCalibrated = prefs.getBool("cal", false);
  float ux = prefs.getFloat("ux", 0), uy = prefs.getFloat("uy", 0), uz = prefs.getFloat("uz", 1);
  prefs.end();
  if (imuCalibrated) setUp(ux, uy, uz);
  else {
    float d[3] = {0, 0, 0};
    d[abs(UP_AXIS)] = UP_AXIS < 0 ? -1 : 1;
    setUp(d[0], d[1], d[2]);
  }
}

void mpuWrite(uint8_t reg, uint8_t v) {
  Wire.beginTransmission(MPU_ADDR); Wire.write(reg); Wire.write(v); Wire.endTransmission();
}

bool mpuRead(int16_t a[3], int16_t g[3]) {
  Wire.beginTransmission(MPU_ADDR); Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(MPU_ADDR, (uint8_t)14) != 14) return false;
  int16_t r[7];
  for (int i = 0; i < 7; i++) r[i] = (Wire.read() << 8) | Wire.read();
  a[0] = r[0]; a[1] = r[1]; a[2] = r[2]; g[0] = r[4]; g[1] = r[5]; g[2] = r[6];
  return true;
}

void imuBegin() {
  Wire.begin(IMU_SDA, IMU_SCL, 400000);
  mpuWrite(0x6B, 0x00);   // wake up
  mpuWrite(0x1A, 0x03);   // 44 Hz low-pass
  mpuWrite(0x1B, 0x00);   // gyro +-250 dps  (131 LSB/dps)
  mpuWrite(0x1C, 0x08);   // accel +-4 g     (8192 LSB/g): a hard knock would clip +-2 g
  delay(100);
  // Gyro bias: keep Betty still for the first second after power-up.
  int16_t a[3], g[3];
  float sum[3] = {0, 0, 0};
  int n = 0;
  for (int i = 0; i < 200; i++) {
    if (mpuRead(a, g)) { for (int k = 0; k < 3; k++) sum[k] += g[k] / 131.0f; n++; }
    delay(5);
  }
  imuOk = n > 100;
  if (imuOk) for (int k = 0; k < 3; k++) gyroBias[k] = sum[k] / n;
  loadCalibration();
  lastImuUs = micros();
  Serial.printf("IMU upright %s: up = (%.2f, %.2f, %.2f)\n", imuCalibrated ? "calibrated" : "default",
                upVec[0], upVec[1], upVec[2]);
  Serial.printf("IMU %s (bias %.2f %.2f %.2f dps)\n", imuOk ? "ok" : "NOT FOUND",
                gyroBias[0], gyroBias[1], gyroBias[2]);
}

const float ACC_LSB = 8192.0f;

void imuUpdate() {                    // 100 Hz from imuTask
  int16_t a[3], g[3];
  if (!mpuRead(a, g)) { imuOk = false; return; }
  imuOk = true;
  unsigned long now = micros();
  float dt = (now - lastImuUs) / 1e6f;
  lastImuUs = now;
  float gs[3], as[3], ab[3], gb[3];
  for (int k = 0; k < 3; k++) { gs[k] = g[k] / 131.0f - gyroBias[k]; as[k] = a[k] / ACC_LSB; }
  rotate(gs, gb);                     // into Betty's frame
  rotate(as, ab);
  for (int k = 0; k < 3; k++) { rawAccel[k] = as[k]; accelG[k] = ab[k]; gyroB[k] = gb[k]; }
  float gx = gb[0], gy = gb[1], gz = gb[2];
  float ax = ab[0], ay = ab[1], az = ab[2];

  // Complementary filter for pitch/roll (gravity corrects the gyro).
  float accPitch = atan2f(-ax, sqrtf(ay * ay + az * az)) * 57.2958f;
  float accRoll = atan2f(ay, az) * 57.2958f;
  pitch = 0.98f * (pitch + gy * dt) + 0.02f * accPitch;
  roll = 0.98f * (roll + gx * dt) + 0.02f * accRoll;

  // Yaw: gyro only (no magnetometer), so it drifts. The deadband hides slow drift.
  if (fabsf(gz) > GYRO_DEADBAND_DPS) yaw += gz * dt;
  if (yaw > 180) yaw -= 360;
  if (yaw < -180) yaw += 360;

  float mag = sqrtf(ax * ax + ay * ay + az * az);
  if (fabsf(mag - 1.0f) > SHAKE_G) lastShakeMs = millis();
}

const char* orientation() {
  if (millis() - lastShakeMs < SHAKE_HOLD_MS) return "shaken";
  float up = accelG[2];               // Betty frame: +Z = her calibrated up
  if (up > 0.7f) return "upright";
  if (up < -0.7f) return "upside_down";
  return "lying_down";
}

// ---------- IMU events: tipped over / picked up (counters, polled by the Uno Q) ----------
// "up" below = the Z part of the low-passed gravity direction in her calibrated frame:
// 1 sitting upright, 0 lying on a side, -1 upside down.
//   tipped:    she was upright (up > up_z) for arm_ms, then up < tip_z for tip_ms.
//              Counts once; she must be upright again for arm_ms before the next one.
//   picked_up: while armed upright, raw vertical accel az > pick_g for pick_ms (the lift),
//              then for pick_confirm_ms she stays upright with no tip, and the gyro peak
//              in that window reaches pick_dps (0 = don't check). Cooldown pick_cool_ms.
struct ImuTune {
  float up_z, tip_z; int arm_ms, tip_ms, tip_cool_ms;
  float pick_g; int pick_ms, pick_confirm_ms, pick_cool_ms; float pick_dps;
};
const ImuTune TUNE_DEFAULTS = {0.75f, 0.45f, 300, 300, 2000, 1.20f, 50, 400, 3000, 0.0f};
ImuTune tune = TUNE_DEFAULTS;

volatile uint32_t tipCount = 0, pickCount = 0;
volatile unsigned long lastTipMs = 0, lastPickMs = 0;
float lpG[3] = {0, 0, 1};
float upZ = 1;                        // low-passed up component (see above)

void loadTune() {
  prefs.begin("imutune", true);
  tune.up_z = prefs.getFloat("up_z", TUNE_DEFAULTS.up_z);
  tune.tip_z = prefs.getFloat("tip_z", TUNE_DEFAULTS.tip_z);
  tune.arm_ms = prefs.getInt("arm_ms", TUNE_DEFAULTS.arm_ms);
  tune.tip_ms = prefs.getInt("tip_ms", TUNE_DEFAULTS.tip_ms);
  tune.tip_cool_ms = prefs.getInt("tip_cool", TUNE_DEFAULTS.tip_cool_ms);
  tune.pick_g = prefs.getFloat("pick_g", TUNE_DEFAULTS.pick_g);
  tune.pick_ms = prefs.getInt("pick_ms", TUNE_DEFAULTS.pick_ms);
  tune.pick_confirm_ms = prefs.getInt("pick_conf", TUNE_DEFAULTS.pick_confirm_ms);
  tune.pick_cool_ms = prefs.getInt("pick_cool", TUNE_DEFAULTS.pick_cool_ms);
  tune.pick_dps = prefs.getFloat("pick_dps", TUNE_DEFAULTS.pick_dps);
  prefs.end();
}

void saveTune() {
  prefs.begin("imutune", false);
  prefs.putFloat("up_z", tune.up_z); prefs.putFloat("tip_z", tune.tip_z);
  prefs.putInt("arm_ms", tune.arm_ms); prefs.putInt("tip_ms", tune.tip_ms);
  prefs.putInt("tip_cool", tune.tip_cool_ms); prefs.putFloat("pick_g", tune.pick_g);
  prefs.putInt("pick_ms", tune.pick_ms); prefs.putInt("pick_conf", tune.pick_confirm_ms);
  prefs.putInt("pick_cool", tune.pick_cool_ms); prefs.putFloat("pick_dps", tune.pick_dps);
  prefs.end();
}

void eventsUpdate() {                 // 100 Hz, right after imuUpdate()
  unsigned long now = millis();
  for (int k = 0; k < 3; k++) lpG[k] += 0.1f * (accelG[k] - lpG[k]);   // ~100 ms
  float n = sqrtf(lpG[0] * lpG[0] + lpG[1] * lpG[1] + lpG[2] * lpG[2]);
  upZ = n > 0.2f ? lpG[2] / n : upZ;

  static unsigned long uprightSince = 0, downSince = 0, liftSince = 0, candidateAt = 0;
  static bool armed = false;
  static float candGyroPeak = 0;
  bool upright = upZ > tune.up_z;

  // Tip.
  if (upright) {
    if (!uprightSince) uprightSince = now;
    if (now - uprightSince >= (unsigned long)tune.arm_ms) armed = true;
  } else {
    uprightSince = 0;
  }
  if (upZ < tune.tip_z) {
    if (!downSince) downSince = now;
    if (armed && now - downSince >= (unsigned long)tune.tip_ms &&
        (!lastTipMs || now - lastTipMs >= (unsigned long)tune.tip_cool_ms)) {
      tipCount++; lastTipMs = now; armed = false;
      candidateAt = 0;                // a tip is not a pickup
      Serial.printf("event: tipped (#%u, up %.2f)\n", (unsigned)tipCount, upZ);
    }
  } else {
    downSince = 0;
  }

  // Pickup.
  float az = accelG[2];
  if (armed && upright && az > tune.pick_g) {
    if (!liftSince) liftSince = now;
    if (!candidateAt && now - liftSince >= (unsigned long)tune.pick_ms) { candidateAt = now; candGyroPeak = 0; }
  } else {
    liftSince = 0;
  }
  if (candidateAt) {
    float gm = sqrtf(gyroB[0] * gyroB[0] + gyroB[1] * gyroB[1] + gyroB[2] * gyroB[2]);
    if (gm > candGyroPeak) candGyroPeak = gm;
    if (upZ < tune.tip_z || (lastTipMs && lastTipMs >= candidateAt)) {
      candidateAt = 0;                // she went over: that was a tip, not a lift
    } else if (now - candidateAt >= (unsigned long)tune.pick_confirm_ms) {
      if (candGyroPeak >= tune.pick_dps &&
          (!lastPickMs || now - lastPickMs >= (unsigned long)tune.pick_cool_ms)) {
        pickCount++; lastPickMs = now;
        Serial.printf("event: picked up (#%u, gyro peak %.0f dps)\n", (unsigned)pickCount, candGyroPeak);
      }
      candidateAt = 0;
    }
  }
}

void imuTask(void*) {
  TickType_t wake = xTaskGetTickCount();
  for (;;) {
    xSemaphoreTake(imuLock, portMAX_DELAY);
    imuUpdate();
    xSemaphoreGive(imuLock);
    if (imuOk) eventsUpdate();
    vTaskDelayUntil(&wake, pdMS_TO_TICKS(10));
  }
}

void handleImu() {
  if (!imuOk) { server.send(503, "application/json", "{\"ok\":false,\"error\":\"imu not responding\"}"); return; }
  char msg[200];
  snprintf(msg, sizeof msg,
           "{\"ok\":true,\"yaw\":%.1f,\"pitch\":%.1f,\"roll\":%.1f,\"orientation\":\"%s\",\"calibrated\":%s}",
           yaw, pitch, roll, orientation(), imuCalibrated ? "true" : "false");
  server.send(200, "application/json", msg);
}

void handleImuEvents() {
  if (!imuOk) { server.send(503, "application/json", "{\"ok\":false,\"error\":\"imu not responding\"}"); return; }
  unsigned long now = millis();
  char msg[200];
  snprintf(msg, sizeof msg,
           "{\"ok\":true,\"tipped\":%u,\"picked_up\":%u,\"tipped_ago_ms\":%ld,\"picked_up_ago_ms\":%ld,\"up\":%.2f}",
           (unsigned)tipCount, (unsigned)pickCount, lastTipMs ? (long)(now - lastTipMs) : -1L,
           lastPickMs ? (long)(now - lastPickMs) : -1L, upZ);
  server.send(200, "application/json", msg);
}

void sendTune() {
  char msg[360];
  snprintf(msg, sizeof msg,
           "{\"ok\":true,\"up_z\":%.2f,\"tip_z\":%.2f,\"arm_ms\":%d,\"tip_ms\":%d,\"tip_cool_ms\":%d,"
           "\"pick_g\":%.2f,\"pick_ms\":%d,\"pick_confirm_ms\":%d,\"pick_cool_ms\":%d,\"pick_dps\":%.0f}",
           tune.up_z, tune.tip_z, tune.arm_ms, tune.tip_ms, tune.tip_cool_ms, tune.pick_g,
           tune.pick_ms, tune.pick_confirm_ms, tune.pick_cool_ms, tune.pick_dps);
  server.send(200, "application/json", msg);
}

void handleImuTunePost() {
  if (server.hasArg("reset")) tune = TUNE_DEFAULTS;
  auto f = [](const char* k, float& v) { if (server.hasArg(k)) v = server.arg(k).toFloat(); };
  auto i = [](const char* k, int& v) { if (server.hasArg(k)) v = server.arg(k).toInt(); };
  f("up_z", tune.up_z); f("tip_z", tune.tip_z); i("arm_ms", tune.arm_ms); i("tip_ms", tune.tip_ms);
  i("tip_cool_ms", tune.tip_cool_ms); f("pick_g", tune.pick_g); i("pick_ms", tune.pick_ms);
  i("pick_confirm_ms", tune.pick_confirm_ms); i("pick_cool_ms", tune.pick_cool_ms);
  f("pick_dps", tune.pick_dps);
  saveTune();
  sendTune();
}

// GET /imu/trace?ms=5000[&format=csv]: 50 Hz calibrated-frame samples for tuning.
// Columns: t (ms), ax ay az (g), gx gy gz (deg/s), up, tipped, picked_up (counters).
void handleImuTrace() {
  if (!imuOk) { server.send(503, "application/json", "{\"ok\":false,\"error\":\"imu not responding\"}"); return; }
  unsigned long ms = server.hasArg("ms") ? server.arg("ms").toInt() : 5000;
  ms = constrain(ms, 100UL, 15000UL);
  bool csv = server.arg("format") == "csv";
  String out;
  out.reserve(ms * 3 + 200);
  out = csv ? "t,ax,ay,az,gx,gy,gz,up,tipped,picked_up\n"
            : "{\"ok\":true,\"hz\":50,\"cols\":[\"t\",\"ax\",\"ay\",\"az\",\"gx\",\"gy\",\"gz\",\"up\",\"tipped\",\"picked_up\"],\"rows\":[";
  unsigned long t0 = millis(), next = t0;
  bool first = true;
  char row[96];
  while (millis() - t0 < ms) {
    while ((long)(millis() - next) < 0) delay(1);
    next += 20;
    snprintf(row, sizeof row, "%s%lu,%.2f,%.2f,%.2f,%.0f,%.0f,%.0f,%.2f,%u,%u%s",
             csv ? "" : (first ? "[" : ",["), millis() - t0, accelG[0], accelG[1], accelG[2],
             gyroB[0], gyroB[1], gyroB[2], upZ, (unsigned)tipCount, (unsigned)pickCount,
             csv ? "\n" : "]");
    out += row;
    first = false;
  }
  if (!csv) out += "]}";
  server.send(200, csv ? "text/csv" : "application/json", out);
}

void handleImuCalibrate() {
  if (!imuOk) { server.send(503, "application/json", "{\"ok\":false,\"error\":\"imu not responding\"}"); return; }
  if (server.hasArg("reset")) {
    prefs.begin("imu", false); prefs.clear(); prefs.end();
    xSemaphoreTake(imuLock, portMAX_DELAY);
    loadCalibration();
    xSemaphoreGive(imuLock);
  } else {
    float sum[3] = {0, 0, 0};       // average 1 s of raw gravity; she must hold still
    for (int i = 0; i < 100; i++) {
      for (int k = 0; k < 3; k++) sum[k] += rawAccel[k];
      delay(10);
    }
    float mag = sqrtf(sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]) / 100;
    if (fabsf(mag - 1.0f) > 0.15f) {
      server.send(409, "application/json", "{\"ok\":false,\"error\":\"hold her still and try again\"}");
      return;
    }
    xSemaphoreTake(imuLock, portMAX_DELAY);
    setUp(sum[0] / 100, sum[1] / 100, sum[2] / 100);
    xSemaphoreGive(imuLock);
    imuCalibrated = true;
    prefs.begin("imu", false);
    prefs.putBool("cal", true);
    prefs.putFloat("ux", upVec[0]); prefs.putFloat("uy", upVec[1]); prefs.putFloat("uz", upVec[2]);
    prefs.end();
  }
  pitch = roll = yaw = 0;           // start fresh in the new frame
  char msg[160];
  snprintf(msg, sizeof msg, "{\"ok\":true,\"calibrated\":%s,\"up\":[%.3f,%.3f,%.3f]}",
           imuCalibrated ? "true" : "false", upVec[0], upVec[1], upVec[2]);
  server.send(200, "application/json", msg);
}

// ---------- BMP280 squeeze sensor (raw I2C on Wire1, Bosch compensation formulas) ----------
uint8_t bmpAddr = 0;
bool bmpOk = false;
uint16_t calT1, calP1;
int16_t calT2, calT3, calP2, calP3, calP4, calP5, calP6, calP7, calP8, calP9;
int32_t tFine = 0;
float pressurePa = 0, baselinePa = 0, peakDeltaPa = 0;
bool squeezed = false;
unsigned long squeezeStartMs = 0, lastSqueezeMs = 0, aboveSinceMs = 0, offBandSinceMs = 0;
uint32_t squeezeCount = 0;

uint8_t bmpRead8(uint8_t reg) {
  Wire1.beginTransmission(bmpAddr); Wire1.write(reg);
  if (Wire1.endTransmission(false) != 0 || Wire1.requestFrom(bmpAddr, (uint8_t)1) != 1) return 0;
  return Wire1.read();
}

void bmpWrite8(uint8_t reg, uint8_t v) {
  Wire1.beginTransmission(bmpAddr); Wire1.write(reg); Wire1.write(v); Wire1.endTransmission();
}

bool bmpReadBytes(uint8_t reg, uint8_t* buf, uint8_t n) {
  Wire1.beginTransmission(bmpAddr); Wire1.write(reg);
  if (Wire1.endTransmission(false) != 0 || Wire1.requestFrom(bmpAddr, n) != n) return false;
  for (int i = 0; i < n; i++) buf[i] = Wire1.read();
  return true;
}

bool bmpSample(float& pa) {
  uint8_t d[6];
  if (!bmpReadBytes(0xF7, d, 6)) return false;
  int32_t adcP = ((int32_t)d[0] << 12) | ((int32_t)d[1] << 4) | (d[2] >> 4);
  int32_t adcT = ((int32_t)d[3] << 12) | ((int32_t)d[4] << 4) | (d[5] >> 4);
  if (adcP == 0x80000) return false;                     // "no measurement yet"
  int32_t v1 = ((((adcT >> 3) - ((int32_t)calT1 << 1))) * (int32_t)calT2) >> 11;
  int32_t v2 = (((((adcT >> 4) - (int32_t)calT1) * ((adcT >> 4) - (int32_t)calT1)) >> 12) *
                (int32_t)calT3) >> 14;
  tFine = v1 + v2;
  int64_t a = (int64_t)tFine - 128000;
  int64_t b = a * a * (int64_t)calP6 + ((a * (int64_t)calP5) << 17) + ((int64_t)calP4 << 35);
  a = ((a * a * (int64_t)calP3) >> 8) + ((a * (int64_t)calP2) << 12);
  a = ((((int64_t)1) << 47) + a) * (int64_t)calP1 >> 33;
  if (a == 0) return false;
  int64_t p = 1048576 - adcP;
  p = (((p << 31) - b) * 3125) / a;
  int64_t c = ((int64_t)calP9 * (p >> 13) * (p >> 13)) >> 25;
  int64_t e = ((int64_t)calP8 * p) >> 19;
  p = ((p + c + e) >> 8) + ((int64_t)calP7 << 4);
  pa = p / 256.0f;
  return true;
}

void bmpBegin() {
  Wire1.begin(BMP_SDA, BMP_SCL, 400000);
  for (uint8_t addr : {0x76, 0x77}) {
    bmpAddr = addr;
    uint8_t id = bmpRead8(0xD0);
    if (id == 0x58 || id == 0x60 || id == 0x56 || id == 0x57) {
      uint8_t c[24];
      if (!bmpReadBytes(0x88, c, 24)) break;
      auto u16 = [&](int i) { return (uint16_t)(c[i] | c[i + 1] << 8); };
      calT1 = u16(0); calT2 = (int16_t)u16(2); calT3 = (int16_t)u16(4);
      calP1 = u16(6); calP2 = (int16_t)u16(8); calP3 = (int16_t)u16(10); calP4 = (int16_t)u16(12);
      calP5 = (int16_t)u16(14); calP6 = (int16_t)u16(16); calP7 = (int16_t)u16(18);
      calP8 = (int16_t)u16(20); calP9 = (int16_t)u16(22);
      bmpWrite8(0xF5, 0x08);   // standby 0.5 ms, IIR filter x4
      bmpWrite8(0xF4, 0x2F);   // temp x1, pressure x4, normal mode (~75 Hz)
      delay(50);
      float sum = 0; int n = 0; float pa;
      for (int i = 0; i < 20; i++) { if (bmpSample(pa)) { sum += pa; n++; } delay(15); }
      bmpOk = n > 10;
      if (bmpOk) baselinePa = pressurePa = sum / n;
      Serial.printf("Squeeze sensor %s at 0x%02X (chip 0x%02X), %.0f Pa\n",
                    bmpOk ? "ok" : "not reading", addr, id, baselinePa);
      return;
    }
  }
  bmpOk = false;
  Serial.println("Squeeze sensor NOT FOUND (BMP280 on SDA 42 / SCL 39?)");
}

bool bmpEnabled = BMP_SDA != IMU_SDA && BMP_SCL != IMU_SCL;

void squeezeUpdate() {                 // ~50 Hz from loop()
  if (!bmpEnabled) return;
  float pa;
  if (!bmpSample(pa)) { bmpOk = false; return; }
  bmpOk = true;
  pressurePa = pa;
  float delta = pa - baselinePa;
  unsigned long now = millis();
  if (!squeezed) {
    if (fabsf(delta) < BASELINE_BAND_PA) {                // only drift when at rest
      baselinePa += BASELINE_ALPHA * (pa - baselinePa);
      offBandSinceMs = 0;
    } else if (delta < 0) {                               // below baseline: rebound or a real drop
      if (!offBandSinceMs) offBandSinceMs = now;
      if (now - offBandSinceMs > 3000) { baselinePa = pa; offBandSinceMs = 0; }
    }
    if (delta > SQUEEZE_ON_PA && lastSqueezeMs && now - lastSqueezeMs < SQUEEZE_MERGE_MS) {
      squeezed = true; aboveSinceMs = 0;                  // wobble: resume the last squeeze
      Serial.println("  (same squeeze)");
    } else if (delta > SQUEEZE_ON_PA) {
      if (!aboveSinceMs) aboveSinceMs = now;
      if (now - aboveSinceMs >= SQUEEZE_MIN_MS) {
        squeezed = true; squeezeStartMs = aboveSinceMs; peakDeltaPa = delta;
        squeezeCount++;
        Serial.printf("squeeze! (+%.0f Pa)\n", delta);
      }
    } else {
      aboveSinceMs = 0;
    }
  } else {
    if (delta > peakDeltaPa) peakDeltaPa = delta;
    if (now - squeezeStartMs > SQUEEZE_MAX_MS) {          // stuck: pressure shifted, not a squeeze
      baselinePa = pa; squeezed = false; aboveSinceMs = 0; lastSqueezeMs = 0;
      Serial.println("squeeze held 20 s: relearned the baseline");
    } else if (delta < SQUEEZE_OFF_PA) {
      squeezed = false; aboveSinceMs = 0; lastSqueezeMs = now;
      Serial.printf("released after %lu ms (peak +%.0f Pa)\n", now - squeezeStartMs, peakDeltaPa);
    }
  }
}

void handleSqueeze() {
  if (!bmpOk) { server.send(503, "application/json", "{\"ok\":false,\"error\":\"squeeze sensor not responding\"}"); return; }
  char msg[260];
  unsigned long now = millis();
  snprintf(msg, sizeof msg,
           "{\"ok\":true,\"pressure_pa\":%.1f,\"baseline_pa\":%.1f,\"delta_pa\":%.1f,"
           "\"squeezed\":%s,\"held_ms\":%lu,\"count\":%u,\"last_ago_ms\":%ld,\"peak_pa\":%.0f}",
           pressurePa, baselinePa, pressurePa - baselinePa, squeezed ? "true" : "false",
           squeezed ? now - squeezeStartMs : 0UL, (unsigned)squeezeCount,
           lastSqueezeMs ? (long)(now - lastSqueezeMs) : -1L, peakDeltaPa);
  server.send(200, "application/json", msg);
}

void handleHealth() {
  char msg[240];
  snprintf(msg, sizeof msg,
           "{\"ok\":true,\"uptime_s\":%lu,\"ip\":\"%s\",\"rssi\":%d,\"free_psram\":%u,\"playing\":%s,\"imu\":%s,\"squeeze\":%s,\"mic\":%s}",
           millis() / 1000, WiFi.localIP().toString().c_str(), WiFi.RSSI(),
           (unsigned)ESP.getFreePsram(), playing ? "true" : "false", imuOk ? "true" : "false",
           bmpOk ? "true" : "false", micOk ? "true" : "false");
  server.send(200, "application/json", msg);
}

// ---------- Microphone ----------
void micBegin() {
  micBuf = (int16_t*)ps_malloc(MIC_MAX_MS * MIC_RATE / 1000 * 2);
  mic.setPins(MIC_SCK, MIC_WS, -1, MIC_SD);
  micOk = micBuf && mic.begin(I2S_MODE_STD, MIC_RATE, I2S_DATA_BIT_WIDTH_32BIT,
                              I2S_SLOT_MODE_MONO, I2S_STD_SLOT_LEFT);
  Serial.println(micOk ? "Mic ok (INMP441 on 15/16/17)" : "Mic I2S begin FAILED");
}


// Reads up to n samples into micBuf: 32-bit words -> 16-bit, DC removed.
// silenceMs > 0: stop once speech has been heard and then silenceMs of quiet follows,
// or when nothing loud came by graceMs + silenceMs (stop = "no_speech").
RecResult micRecord(size_t n, unsigned long silenceMs, int speechRms, int quietRms,
                    unsigned long graceMs) {
  int32_t raw[320];
  for (int i = 0; i < 8; i++) mic.readBytes((char*)raw, 256 * 4);   // drop stale/startup data
  RecResult r = {0, 0, false, "max", 0};
  const size_t WIN = MIC_RATE / 50;                   // 20 ms windows
  const size_t grace = graceMs * MIC_RATE / 1000, quietMax = silenceMs * MIC_RATE / 1000;
  size_t quietRun = 0;                                // samples of quiet since the last loud window
  float dc = 0;
  while (r.n < n) {
    size_t want = min(WIN, n - r.n);
    size_t b = mic.readBytes((char*)raw, want * 4);
    if (b == 0) break;
    double sq = 0;
    size_t k = 0;
    for (; k < b / 4; k++) {
      float v = (float)(raw[k] >> MIC_SHIFT);
      dc += 0.001f * (v - dc);                        // slow high-pass
      int x = (int)(v - dc);
      x = x > 32767 ? 32767 : x < -32767 ? -32767 : x;
      micBuf[r.n++] = (int16_t)x;
      if (abs(x) > r.peak) r.peak = abs(x);
      sq += (double)x * x;
    }
    if (!silenceMs || !k || r.n < MIC_RATE / 4) continue;   // first 250 ms: high-pass settling
    int rms = (int)sqrt(sq / k);
    if (rms > r.maxRms) r.maxRms = rms;
    if (rms > speechRms) r.speech = true;
    if (rms < quietRms) quietRun += k; else quietRun = 0;
    if (r.n < grace) continue;
    if (r.speech && quietRun >= quietMax) { r.stop = "silence"; break; }
    if (!r.speech && r.n >= grace + quietMax) { r.stop = "no_speech"; break; }
  }
  return r;
}

void handleRecord() {
  if (!micOk) { server.send(503, "application/json", "{\"ok\":false,\"error\":\"no mic\"}"); return; }
  unsigned long ms = server.hasArg("ms") ? server.arg("ms").toInt() : 3000;
  ms = constrain(ms, 100UL, MIC_MAX_MS);
  unsigned long silenceMs = server.hasArg("silence_ms") ? server.arg("silence_ms").toInt() : 0;
  int speechRms = server.hasArg("speech_rms") ? server.arg("speech_rms").toInt() : SPEECH_RMS;
  int quietRms = server.hasArg("quiet_rms") ? server.arg("quiet_rms").toInt() : QUIET_RMS;
  unsigned long graceMs = server.hasArg("grace_ms") ? server.arg("grace_ms").toInt() : GRACE_MS;
  // Don't record our own jingle/voice: wait for playback to end first.
  unsigned long t0 = millis();
  bool waited = playing;
  while (playing && millis() - t0 < PLAY_WAIT_MS) delay(5);
  if (waited) delay(80);                              // let the speaker ring down
  RecResult rr = micRecord(ms * MIC_RATE / 1000, silenceMs, speechRms, quietRms, graceMs);
  size_t n = rr.n;
  int peak = rr.peak;
  unsigned long durMs = n * 1000 / MIC_RATE;
  Serial.printf("record: %lu of %lu ms, peak %d, max rms %d, speech %d, stop %s\n", durMs, ms,
                peak, rr.maxRms, rr.speech, rr.stop);
  uint32_t dataLen = n * 2;
  uint8_t h[44] = {'R','I','F','F',0,0,0,0,'W','A','V','E','f','m','t',' ',16,0,0,0,1,0,1,0,
                   0,0,0,0,0,0,0,0,2,0,16,0,'d','a','t','a',0,0,0,0};
  auto put32 = [&](int o, uint32_t v) { for (int i = 0; i < 4; i++) h[o + i] = v >> (8 * i); };
  put32(4, 36 + dataLen); put32(24, MIC_RATE); put32(28, MIC_RATE * 2); put32(40, dataLen);
  server.sendHeader("X-Peak", String(peak));
  server.sendHeader("X-Duration-Ms", String(durMs));
  server.sendHeader("X-Speech", rr.speech ? "1" : "0");
  server.sendHeader("X-Stop", rr.stop);
  server.sendHeader("X-Max-Rms", String(rr.maxRms));
  server.setContentLength(44 + dataLen);
  server.send(200, "audio/wav", "");
  server.sendContent((const char*)h, 44);
  const char* p = (const char*)micBuf;
  for (uint32_t off = 0; off < dataLen; off += 4096) server.sendContent(p + off, min((uint32_t)4096, dataLen - off));
}

// ---------- Setup / loop ----------
void connectWifi() {
  WiFi.mode(WIFI_STA);
  WiFi.setHostname(HOSTNAME);
  WiFi.setSleep(false);               // lower latency for HTTP
  // Joins whichever known network is in range (school and home). WIFI_SSID2 is optional.
  wifiMulti.addAP(WIFI_SSID, WIFI_PASS);
#ifdef WIFI_SSID2
  wifiMulti.addAP(WIFI_SSID2, WIFI_PASS2);
#endif
  Serial.print("Wi-Fi");
  for (int i = 0; i < 6 && wifiMulti.run(5000) != WL_CONNECTED; i++) Serial.print(".");
  if (WiFi.status() != WL_CONNECTED) {
    // Say why, and what the ESP32 can actually see (it only does 2.4 GHz).
    int st = WiFi.status();
    Serial.printf("\nWi-Fi failed: status %d (%s). Looking for \"%s\"...\n", st,
                  st == WL_NO_SSID_AVAIL ? "network not found: wrong name, or 5 GHz only" :
                  st == WL_CONNECT_FAILED ? "rejected: wrong password or WPA3-only" : "no answer",
                  WIFI_SSID);
    WiFi.disconnect();
    int n = WiFi.scanNetworks();
    for (int i = 0; i < n; i++)
      Serial.printf("  %-32s ch %2d  %4d dBm  auth %d%s\n", WiFi.SSID(i).c_str(), WiFi.channel(i),
                    WiFi.RSSI(i), (int)WiFi.encryptionType(i),
                    WiFi.SSID(i) == WIFI_SSID ? "   <- yours" : "");
  }
  Serial.printf("\nIP: %s on \"%s\"  <- uno_q_hat/python/config.py ESP32_HOSTS\n",
                WiFi.localIP().toString().c_str(), WiFi.SSID().c_str());
}

void setup() {
  Serial.begin(115200);
  delay(500);
  wavBuf = (uint8_t*)ps_malloc(MAX_WAV_BYTES);
  jingBuf = (uint8_t*)ps_malloc(JING_MAX_BYTES);
  if (!wavBuf || !jingBuf) Serial.println("PSRAM alloc failed: set PSRAM to OPI PSRAM in Tools");
  for (int i = 0; i < 1024; i++) sineTab[i] = (int16_t)(32767 * sinf(i * 2 * PI / 1024));

  imuLock = xSemaphoreCreateMutex();
  imuBegin();
  loadTune();
  if (bmpEnabled) bmpBegin();
  else Serial.println("Squeeze sensor skipped: the IMU is on its pins");
  micBegin();
  connectWifi();
  if (MDNS.begin(HOSTNAME)) MDNS.addService("http", "tcp", 80);
#ifdef OTA_PASS
  // Flash over Wi-Fi (she's sewn shut). Only on when secrets.h defines OTA_PASS.
  ArduinoOTA.setHostname(HOSTNAME);
  ArduinoOTA.setPassword(OTA_PASS);
  ArduinoOTA.setMdnsEnabled(false);   // mDNS is already running
  ArduinoOTA.onStart([] { stopPlay = true; Serial.println("OTA: updating..."); });
  ArduinoOTA.onError([](ota_error_t e) { Serial.printf("OTA error %u\n", e); });
  ArduinoOTA.begin();
  Serial.println("OTA: Wi-Fi flashing on");
#else
  Serial.println("OTA: off (add OTA_PASS to secrets.h to flash over Wi-Fi)");
#endif

  server.on("/health", HTTP_GET, handleHealth);
  server.on("/imu", HTTP_GET, handleImu);
  server.on("/imu/calibrate", HTTP_POST, handleImuCalibrate);
  server.on("/imu/events", HTTP_GET, handleImuEvents);
  server.on("/imu/trace", HTTP_GET, handleImuTrace);
  server.on("/imu/tune", HTTP_GET, sendTune);
  server.on("/imu/tune", HTTP_POST, handleImuTunePost);
  server.on("/jingle", HTTP_POST, handleJingle);
  server.on("/squeeze", HTTP_GET, handleSqueeze);
  server.on("/record", HTTP_GET, handleRecord);
  server.on("/play_wav", HTTP_POST, handlePlayDone, handlePlayUpload);
  server.onNotFound([] { server.send(404, "application/json", "{\"ok\":false}"); });
  server.begin();

  xTaskCreatePinnedToCore(audioTask, "audio", 8192, nullptr, 2, nullptr, 1);
  xTaskCreatePinnedToCore(imuTask, "imu", 4096, nullptr, 3, nullptr, 0);
}

unsigned long lastBmpMs = 0;

void loop() {
#ifdef OTA_PASS
  ArduinoOTA.handle();
#endif
  server.handleClient();
  if (millis() - lastBmpMs >= 20) { lastBmpMs = millis(); squeezeUpdate(); }
  if (WiFi.status() != WL_CONNECTED) {      // auto-reconnect
    static unsigned long lastTry = 0;
    if (millis() - lastTry > 5000) { lastTry = millis(); wifiMulti.run(3000); }
  }
  delay(1);
}
