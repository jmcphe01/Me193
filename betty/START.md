# Starting Betty: every command in one place

All the laptop programs run from the `betty` folder. Give each one its own Terminal
tab, because they keep running. The laptop, Betty and the phone must be on the same
Wi-Fi (home: PowderPuffGirls, school: Tufts_Robot).

## 1. Power on the boards

Plug in the ESP32 (body) and the Uno Q (hat). The ESP32 joins Wi-Fi by itself. Once
Betty's app is running, she takes about 2.5 minutes to wake up; the phone app and the
dashboard show a progress bar meanwhile. If https://192.168.0.84:7000 doesn't load
after a minute, start her ("Start her again" below).

After you change her code, deploy her (this also starts her):

```bash
cd ~/ArduinoApps && python3 tools/deploy.py betty
```

## 2. Laptop voice (Emma, pitched up 1.5x), tab 1

```bash
cd "/Users/jake_mcpherson/Desktop/Spring 2026 Courses/Me193/betty" && .venv-voice/bin/python voice/voice_server.py
```

When the voice server has found Betty, it prints `Betty at ... will use this voice`.
It's optional: without it, she talks in her own Piper voice. Other voices: `--list`;
other pitch: `--pitch 2.0` (an octave up) or `--pitch 1.0` (natural).

## 3. Debug dashboard, tab 2

```bash
cd "/Users/jake_mcpherson/Desktop/Spring 2026 Courses/Me193/betty" && .venv/bin/python debug_dash/dash.py
```

It opens http://localhost:7077 in your browser. You can type commands in its command box too.

## 4. Always-listening mic, tab 3

```bash
cd "/Users/jake_mcpherson/Desktop/Spring 2026 Courses/Me193/betty" && .venv/bin/python listen.py
```

Say "Betty, ..." before each command, e.g. "Betty, play my messages". Saying just
"Betty" plays a ding, and you then have 6 s to say the command. Only one copy can run at a time.
Options: `--sensitivity 2.5` (lower = hears quieter speech), `--wake ""` (no wake word).

## 5. Phone app

On the phone, open **https://192.168.0.84:7000** (school: https://10.247.137.42:7000)
and accept the certificate warning once. There, Mommy and Jakey hear the kid's
messages and record replies.

## Typing instead of talking

```bash
cd "/Users/jake_mcpherson/Desktop/Spring 2026 Courses/Me193/betty" && .venv/bin/python chat.py
```

## Checking on Betty

Her recent log:

```bash
cd ~/ArduinoApps && python3 tools/deploy.py --cmd "arduino-app-cli app logs /home/arduino/ArduinoApps/betty --tail 40"
```

Stop her:

```bash
cd ~/ArduinoApps && python3 tools/deploy.py --cmd "arduino-app-cli app stop /home/arduino/ArduinoApps/betty"
```

Start her again without redeploying:

```bash
cd ~/ArduinoApps && python3 tools/deploy.py --cmd "arduino-app-cli app start /home/arduino/ArduinoApps/betty"
```

(Always use `--cmd` without an app name; with one, deploy.py redeploys.)

## Stopping the laptop programs

Press Ctrl-C in each tab. Something still running in the background (e.g. "port already in use"):

```bash
pkill -f voice_server.py; pkill -f listen.py; pkill -f debug_dash/dash.py
```

## Tests (off the board)

```bash
cd "/Users/jake_mcpherson/Desktop/Spring 2026 Courses/Me193/betty" && .venv/bin/python -m pytest tests -q
```
