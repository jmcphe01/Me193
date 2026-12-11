// Betty, hat node, MCU (STM32U585) side.
//
// Python (python/devices.py) calls these over the Bridge:
//
//   display_text(text, loops)   scroll ASCII text (<= 64 chars) `loops` times (1..5)
//   display_icon(icon, seconds) show a mouth: 0 none, 1 happy, 2 sad, 3 thinking,
//                               4 confused, 5 neutral, 6 talking (animated), for 1..30 s.
//                               When it runs out the mouth goes back to happy (REST).
//   set_status(code)            RGB status LEDs: 0 idle (blue), 1 thinking (yellow),
//                               2 executing (green), 3 error (red), 4 booting (white)
//   ping()                      returns 1, so Python can check the MCU is alive
//
// Rules (see CLAUDE.md): keep this file small and finished, since every edit means a
// reflash. Callbacks only copy their arguments; all drawing happens in loop().
// Never call Bridge.call() or Monitor.print() inside a provide() callback (deadlock).

#include <Arduino_LED_Matrix.h>
#include <Arduino_RouterBridge.h>

const int COLS = 13, ROWS = 8;
const uint8_t ON = 7;                    // matrix brightness 0..7
const unsigned long SCROLL_MS = 90;      // ms per one-column step
const int MAX_TEXT = 64;

Arduino_LED_Matrix matrix;
uint8_t frame[COLS * ROWS];

// ---- 5x7 font, printable ASCII 32..126, 5 columns per glyph, bit 0 = top row ----
const uint8_t FONT[95][5] = {
  {0x00,0x00,0x00,0x00,0x00},{0x00,0x00,0x5F,0x00,0x00},{0x00,0x07,0x00,0x07,0x00},
  {0x14,0x7F,0x14,0x7F,0x14},{0x24,0x2A,0x7F,0x2A,0x12},{0x23,0x13,0x08,0x64,0x62},
  {0x36,0x49,0x55,0x22,0x50},{0x00,0x05,0x03,0x00,0x00},{0x00,0x1C,0x22,0x41,0x00},
  {0x00,0x41,0x22,0x1C,0x00},{0x08,0x2A,0x1C,0x2A,0x08},{0x08,0x08,0x3E,0x08,0x08},
  {0x00,0x50,0x30,0x00,0x00},{0x08,0x08,0x08,0x08,0x08},{0x00,0x60,0x60,0x00,0x00},
  {0x20,0x10,0x08,0x04,0x02},{0x3E,0x51,0x49,0x45,0x3E},{0x00,0x42,0x7F,0x40,0x00},
  {0x42,0x61,0x51,0x49,0x46},{0x21,0x41,0x45,0x4B,0x31},{0x18,0x14,0x12,0x7F,0x10},
  {0x27,0x45,0x45,0x45,0x39},{0x3C,0x4A,0x49,0x49,0x30},{0x01,0x71,0x09,0x05,0x03},
  {0x36,0x49,0x49,0x49,0x36},{0x06,0x49,0x49,0x29,0x1E},{0x00,0x36,0x36,0x00,0x00},
  {0x00,0x56,0x36,0x00,0x00},{0x00,0x08,0x14,0x22,0x41},{0x14,0x14,0x14,0x14,0x14},
  {0x41,0x22,0x14,0x08,0x00},{0x02,0x01,0x51,0x09,0x06},{0x32,0x49,0x79,0x41,0x3E},
  {0x7E,0x11,0x11,0x11,0x7E},{0x7F,0x49,0x49,0x49,0x36},{0x3E,0x41,0x41,0x41,0x22},
  {0x7F,0x41,0x41,0x22,0x1C},{0x7F,0x49,0x49,0x49,0x41},{0x7F,0x09,0x09,0x01,0x01},
  {0x3E,0x41,0x41,0x51,0x32},{0x7F,0x08,0x08,0x08,0x7F},{0x00,0x41,0x7F,0x41,0x00},
  {0x20,0x40,0x41,0x3F,0x01},{0x7F,0x08,0x14,0x22,0x41},{0x7F,0x40,0x40,0x40,0x40},
  {0x7F,0x02,0x04,0x02,0x7F},{0x7F,0x04,0x08,0x10,0x7F},{0x3E,0x41,0x41,0x41,0x3E},
  {0x7F,0x09,0x09,0x09,0x06},{0x3E,0x41,0x51,0x21,0x5E},{0x7F,0x09,0x19,0x29,0x46},
  {0x46,0x49,0x49,0x49,0x31},{0x01,0x01,0x7F,0x01,0x01},{0x3F,0x40,0x40,0x40,0x3F},
  {0x1F,0x20,0x40,0x20,0x1F},{0x7F,0x20,0x18,0x20,0x7F},{0x63,0x14,0x08,0x14,0x63},
  {0x03,0x04,0x78,0x04,0x03},{0x61,0x51,0x49,0x45,0x43},{0x00,0x00,0x7F,0x41,0x41},
  {0x02,0x04,0x08,0x10,0x20},{0x41,0x41,0x7F,0x00,0x00},{0x04,0x02,0x01,0x02,0x04},
  {0x40,0x40,0x40,0x40,0x40},{0x00,0x01,0x02,0x04,0x00},{0x20,0x54,0x54,0x54,0x78},
  {0x7F,0x48,0x44,0x44,0x38},{0x38,0x44,0x44,0x44,0x20},{0x38,0x44,0x44,0x48,0x7F},
  {0x38,0x54,0x54,0x54,0x18},{0x08,0x7E,0x09,0x01,0x02},{0x08,0x14,0x54,0x54,0x3C},
  {0x7F,0x08,0x04,0x04,0x78},{0x00,0x44,0x7D,0x40,0x00},{0x20,0x40,0x44,0x3D,0x00},
  {0x00,0x7F,0x10,0x28,0x44},{0x00,0x41,0x7F,0x40,0x00},{0x7C,0x04,0x18,0x04,0x78},
  {0x7C,0x08,0x04,0x04,0x78},{0x38,0x44,0x44,0x44,0x38},{0x7C,0x14,0x14,0x14,0x08},
  {0x08,0x14,0x14,0x18,0x7C},{0x7C,0x08,0x04,0x04,0x08},{0x48,0x54,0x54,0x54,0x20},
  {0x04,0x3F,0x44,0x40,0x20},{0x3C,0x40,0x40,0x20,0x7C},{0x1C,0x20,0x40,0x20,0x1C},
  {0x3C,0x40,0x30,0x40,0x3C},{0x44,0x28,0x10,0x28,0x44},{0x0C,0x50,0x50,0x50,0x3C},
  {0x44,0x64,0x54,0x4C,0x44},{0x00,0x08,0x36,0x41,0x00},{0x00,0x00,0x7F,0x00,0x00},
  {0x00,0x41,0x36,0x08,0x00},{0x02,0x01,0x02,0x04,0x02},
};

// ---- Mouths, 13 x 8, 'X' = lit. The matrix sits behind a mouth cutout: every face has the
// little vertical line from the nose (column 6) down to the mouth. Resting face = happy (REST). ----
const int N_ICONS = 7, HAPPY = 1, NEUTRAL = 5, TALKING = 6;
const int REST = HAPPY;                  // the mouth she makes when nothing else is showing
const char* const ICONS[N_ICONS][ROWS] = {
  { // 0 none (blank)
    ".............", ".............", ".............", ".............",
    ".............", ".............", ".............", "............." },
  { // 1 happy: a wide U, the line meets its bottom
    "X.....X.....X", ".X....X....X.", "..X...X...X..", "...XX.X.XX...",
    ".....XXX.....", ".............", ".............", "............." },
  { // 2 sad: an arch, the line meets its top
    "......X......", "....XXXXX....", "..XX.....XX..", ".X.........X.",
    "X...........X", "X...........X", ".............", "............." },
  { // 3 thinking: small pursed mouth
    "......X......", "......X......", "......X......", "......X......",
    "....XXXXX....", ".............", ".............", "............." },
  { // 4 confused: wavy mouth
    "......X......", "......X......", "......X......", "...XX.X.XX...",
    ".XX..X.X..XX.", ".............", ".............", "............." },
  { // 5 neutral: an upside-down T
    "......X......", "......X......", "......X......", "......X......",
    ".XXXXXXXXXXX.", ".............", ".............", "............." },
  { // 6 talking: an open oval (animated with TALK_FRAMES while speaking)
    "......X......", "...XXXXXXX...", "..X.......X..", ".X.........X.",
    "..X.......X..", "...XXXXXXX...", ".............", "............." },
};

// Talking cycles open / half-open / closed so the mouth moves while she speaks.
const char* const TALK_HALF[ROWS] = {
    "......X......", "......X......", "..XXXXXXXXX..", ".X.........X.",
    "..XXXXXXXXX..", ".............", ".............", "............." };
const char* const* const TALK_FRAMES[] = {ICONS[TALKING], TALK_HALF, ICONS[NEUTRAL], TALK_HALF};
const unsigned long TALK_FRAME_MS = 140;

// ---- What the matrix is doing (only loop() touches these) ----
enum Mode { IDLE, SCROLL, ICON };
Mode mode = IDLE;
char text[MAX_TEXT + 1];
int textCols = 0;            // total columns of rendered text (6 per char)
int scrollPos = 0;           // leftmost visible column, starts at -COLS
int loopsLeft = 0;
unsigned long nextStepMs = 0, iconUntilMs = 0, nextTalkMs = 0;
int currentIcon = 0, talkFrame = 0;

// ---- Requests from Python (callbacks write, loop() reads) ----
volatile bool textPending = false, iconPending = false;
char pendingText[MAX_TEXT + 1];
volatile int pendingLoops = 1, pendingIcon = 0, pendingSeconds = 3;

// ---- Status LEDs (onboard RGB LED3/LED4 are active-low on the Uno Q) ----
void rgb(bool r, bool g, bool b) {
#if defined(LED3_R) && defined(LED4_R)
  digitalWrite(LED3_R, r ? LOW : HIGH); digitalWrite(LED4_R, r ? LOW : HIGH);
  digitalWrite(LED3_G, g ? LOW : HIGH); digitalWrite(LED4_G, g ? LOW : HIGH);
  digitalWrite(LED3_B, b ? LOW : HIGH); digitalWrite(LED4_B, b ? LOW : HIGH);
#endif
}

void set_status(int code) {
  switch (code) {
    case 0: rgb(0, 0, 1); break;   // idle: blue
    case 1: rgb(1, 1, 0); break;   // thinking: yellow
    case 2: rgb(0, 1, 0); break;   // executing: green
    case 3: rgb(1, 0, 0); break;   // error: red
    default: rgb(1, 1, 1); break;  // booting: white
  }
}

void display_text(String s, int loops) {
  int n = 0;
  for (unsigned i = 0; i < s.length() && n < MAX_TEXT; i++) {
    char c = s[i];
    pendingText[n++] = (c >= 32 && c <= 126) ? c : '?';
  }
  pendingText[n] = 0;
  pendingLoops = constrain(loops, 1, 5);
  textPending = true;
}

void display_icon(int icon, int seconds) {
  pendingIcon = constrain(icon, 0, N_ICONS - 1);
  pendingSeconds = constrain(seconds, 1, 30);
  iconPending = true;
}

int ping() { return 1; }

// ---- Drawing ----
uint8_t textColumn(int col) {          // column `col` of the rendered string
  if (col < 0 || col >= textCols) return 0;
  int ch = col / 6, x = col % 6;
  if (x == 5) return 0;                // 1-column gap between letters
  char c = text[ch];
  return FONT[c - 32][x];
}

void drawScroll() {
  memset(frame, 0, sizeof(frame));
  for (int x = 0; x < COLS; x++) {
    uint8_t bits = textColumn(scrollPos + x);
    for (int y = 0; y < 7; y++)
      if (bits & (1 << y)) frame[y * COLS + x] = ON;
  }
  matrix.draw(frame);
}

void drawRows(const char* const* rows) {
  for (int y = 0; y < ROWS; y++)
    for (int x = 0; x < COLS; x++)
      frame[y * COLS + x] = rows[y][x] == 'X' ? ON : 0;
  matrix.draw(frame);
}

void drawIcon(int id) { drawRows(ICONS[id]); }

void setup() {
#if defined(LED3_R) && defined(LED4_R)
  int pins[] = {LED3_R, LED3_G, LED3_B, LED4_R, LED4_G, LED4_B};
  for (int p : pins) pinMode(p, OUTPUT);
#endif
  set_status(4);
  matrix.begin();
  drawIcon(REST);

  Bridge.begin();
  Bridge.provide("display_text", display_text);
  Bridge.provide("display_icon", display_icon);
  Bridge.provide("set_status", set_status);
  Bridge.provide("ping", ping);
}

void loop() {
  unsigned long now = millis();

  if (textPending) {
    strncpy(text, pendingText, MAX_TEXT);
    text[MAX_TEXT] = 0;
    textCols = strlen(text) * 6;
    loopsLeft = pendingLoops;
    scrollPos = -COLS;
    mode = SCROLL;
    nextStepMs = now;
    textPending = false;
  }
  if (iconPending) {
    currentIcon = pendingIcon;
    drawIcon(currentIcon);
    iconUntilMs = now + (unsigned long)pendingSeconds * 1000UL;
    talkFrame = 0; nextTalkMs = now + TALK_FRAME_MS;
    mode = ICON;
    iconPending = false;
  }

  if (mode == SCROLL && now >= nextStepMs) {
    drawScroll();
    nextStepMs = now + SCROLL_MS;
    if (++scrollPos > textCols) {      // text has fully left the screen
      scrollPos = -COLS;
      if (--loopsLeft <= 0) { mode = IDLE; drawIcon(REST); }
    }
  } else if (mode == ICON && now >= iconUntilMs) {
    mode = IDLE;                       // bounded display time
    drawIcon(REST);
  } else if (mode == ICON && currentIcon == TALKING && now >= nextTalkMs) {
    talkFrame = (talkFrame + 1) % 4;
    drawRows(TALK_FRAMES[talkFrame]);
    nextTalkMs = now + TALK_FRAME_MS;
  }

  delay(5);
}
