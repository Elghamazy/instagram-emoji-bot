# Instagram Emoji Bot

A low-latency bot that plays the purple-heart bouncing game in Instagram DMs
running inside Waydroid. It captures the game at 60 FPS over native Wayland,
tracks the heart and paddle with OpenCV, predicts the bounce with a small
constant-velocity model, and drags the paddle through a privileged touch
injector.

It starts in **observation mode**. Nothing is touched until you press **F8**.

## Requirements

- Arch/Omarchy with Hyprland on Wayland
- Waydroid running Instagram with the emoji game open
- `wf-recorder`, `ffmpeg`, `grim`, `socat`, `adb`, `python3`
- Passwordless `sudo` for the one-time helper installation

The host window layout this project was calibrated against:

| Item | Value |
| --- | --- |
| Host display | 1366 x 768 |
| Waydroid window | 664 x 718 at (690, 38) |
| Game capture strip | 384 x 718 at (830, 38) |
| Android logical display | 718 x 1342 |
| Capture scale | 0.5348 |

The region is rediscovered from Hyprland on every start and can also be
recalibrated live with F10, so small window moves do not need a config edit.

## Install

```bash
cd ~/Projects/instagram-emoji-bot
./setup.sh
```

`setup.sh` does four things:

1. Installs missing host packages.
2. Creates `.venv` and installs `requirements.txt`.
3. Installs and starts `emoji-bot-input.service`, a root-owned helper that
   writes touch events into Waydroid's `/dev/input/wl_touch_events` FIFO.
4. Adds a udev rule so the unprivileged `uinput` fallback can work.

Use `--skip-deps`, `--skip-service`, or `--skip-uinput` to opt out of parts.

## Run

```bash
.venv/bin/python main.py
```

Default startup is observation only. Watch the terminal (or press F9 for the
preview), then press **F8** to take control.

| Key | Action |
| --- | --- |
| F8 | Arm / disarm paddle control |
| F9 | Toggle floating debug preview |
| F10 | Recalibrate capture region and touch mapping |
| F11 | Toggle automatic "Play again" |
| F12 | Emergency stop: release touch and disarm immediately |

Useful flags:

```bash
.venv/bin/python main.py --debug              # start with the preview
.venv/bin/python main.py --arm                # start armed (careful!)
.venv/bin/python main.py --observe            # force observation only
.venv/bin/python main.py --input-backend null # no injection at all
.venv/bin/python main.py --capture-backend adb
.venv/bin/python main.py --region "830,38 384x718"
.venv/bin/python main.py --duration 30          # timed test run
```

`Ctrl+C` always releases the touch and removes the runtime F8–F12 bindings.

## How it works

### Capture

The preferred backend is a persistent `wf-recorder` process writing **raw BGRA**
frames into a FIFO at 60 FPS:

```text
wf-recorder -g "830,38 384x718" -c rawvideo -x bgra -m rawvideo -r 60 -f FIFO
```

There is no encoding, no per-frame process spawn, and no extra decode. A reader
thread assembles partial FIFO reads into whole frames and keeps only the latest
frame in memory, timestamped with `CLOCK_MONOTONIC` on arrival.

The fallback is `adb exec-out screenrecord` piped through `ffmpeg` to raw BGR.
It works even when the window is hidden, but runs slower and adds H.264
encoding/decoding latency. On an idle screen it can take one initial screenshot
to start; after that `screenrecord` may send nothing until the screen changes.
If automatic replay is waiting on a static screen in ADB mode, tap Play again
manually.

PipeWire and the Hyprland capture portal are available on this host, but the
portal would require a screen-sharing session and source selection.
`wf-recorder` captures the exact game region directly. scrcpy was considered as
an Android-side fallback; it was not installed on this host, and ADB provides
the fallback without an extra dependency.

### Coordinate spaces

Three spaces are used consistently:

1. **Logical game space** - 718 x 1342, where physics runs.
2. **Capture space** - the 384 x 718 wf-recorder strip; `logical * 384/718`.
3. **Waydroid raw touch space** - the 664 x 718 window; the game strip starts
   at x = 140:

```text
raw_x = 140 + logical_x * 384 / 718
raw_y =       logical_y * 718 / 1342
```

The capture strip and the raw touch space line up one-to-one, which makes the
mapping independent of the host window position. Window position is only
needed for the host-level `uinput` fallback.

### Vision

`vision.py` classifies each frame from colour fractions:

| State | Cue |
| --- | --- |
| `playing` | Yellow field or solid colored field with a tracked ball or paddle |
| `game_over_burst` | Game field plus the dark "Game Over" caption |
| `game_over_screen` | Pink/purple screen with the white “Play again” button |
| `other` | Anything else (Instagram UI, chat, etc.) |

The field changes color every five hits. The detector subtracts the solid
background when it can overlap the purple heart mask, and keeps recognizing
nearly gray fields during an active round. The paddle is a dark horizontal
component near the bottom (about 60 x 24 capture pixels). The detector searches
around the predicted heart position first, including partially visible hearts
at the walls, then falls back to a full-field scan.

A fresh round can be yellow with no paddle until the first touch brings it
out - that is still `playing`, which is why the caption, not the paddle,
distinguishes a game-over burst.

### Physics

The ball accelerates as the score rises. On native capture, `physics.py` learns
the motion angle and the current distance traveled per game tick from clear
frames. The model accounts for a full tick of motion before a wall reverses the
ball, including bounces that temporarily take the heart out of view. It uses
observed rebounds to narrow the possible wall positions. The predicted impact
point and time are recomputed every frame.

The heart is about 37 x 37 logical pixels. In the recorded 53-hit round, the
measured speed rose from about 1,800 to 6,200 logical px/s. The paddle took
roughly four to six frames to visibly respond to a touch move. Later traces
put the top-wall trigger near y = 24, above the older search window.

### Control

`controller.py` keeps one finger down for the whole round (the paddle is only
visible while touching). It starts positioning the paddle before the ball
comes down and applies a 4 px deadband. It normally commits to a target 90 ms
before impact. For a fast ball, it can make a large correction as late as
four frames before impact. If the visible paddle is still far from the target,
it can repeat the touch position after two frames. A 250 ms heartbeat keeps
an intentionally held finger active.

On any non-playing state the touch is released immediately. That happens before
the game-over animation, so a missed ball never leaves the paddle pressed when
the "Play again" screen appears.

Auto-restart is **off by default**. When enabled with F11 (or
`control.auto_restart`), the bot waits 2.2 s on the pink screen, taps Play again
at logical (359, 1237), and retries every 3 s if the tap missed. It only taps
while armed.

### Touch injection

Android's input dispatcher drops events whose timestamps are stale. The helper
therefore stamps every event with `CLOCK_MONOTONIC`, creates the FIFO inside the
Android mount namespace (`/proc/<system_server>/root/dev/input/wl_touch_events`),
and waits for InputReader to enumerate it before accepting touches. Events use
the standard multi-touch protocol (slot, tracking id, x, y, pressure, SYN).

The helper exposes a narrow line-based Unix socket API (`down`, `move`, `up`,
`tap`, `ping`, `status`). It is the only root component. A 600 ms watchdog and
a release on controller exit prevent a stuck finger.

If the helper is unavailable, the controller falls back to a user-level uinput
virtual touchscreen. That path only reaches Waydroid while its window is
focused and visible. If neither works, the bot stays in observation mode rather
than pretending to control the game.

### Debug preview

OpenCV here is built without a GUI (`GUI: NONE`), so the preview is a persistent
`ffplay` process fed raw frames over a pipe. A runtime Hyprland window rule
floats it at 12,38 on the left. This matters: a tiled debug window would resize
Waydroid and break the fixed capture region. F9 starts/stops it; stopping the
bot removes the rule.

## Files

| File | Purpose |
| --- | --- |
| `main.py` | CLI, loop, state machine, auto-restart, F8–F12 handling |
| `capture.py` | wf-recorder FIFO capture and ADB screenrecord fallback |
| `vision.py` | Game state, ball and paddle detection |
| `physics.py` | Ball predictor and playfield geometry |
| `controller.py` | Input backends, paddle targeting, touch safety |
| `calibration.py` | Window discovery, region mapping, saved calibration |
| `debug.py` | Overlay and ffplay preview window |
| `hotkeys.py` | Runtime Hyprland bindings and hotkey datagram channel |
| `input_helper.py` | Root-owned Waydroid touch injector daemon |
| `hotkey.sh` | One-shot socat sender used by the Hyprland bindings |
| `config.json` | All tunables |
| `setup.sh` | Installer and self-test |
| `tests/` | Unit tests plus real captured frames |

## Configuration

The important knobs in `config.json`:

- `capture.backend`: `auto`, `wf-recorder`, or `adb`.
- `capture.region`: null means auto-detect; set `{x,y,width,height}` to pin it.
- `control.start_armed`: keep `false` for a safe start.
- `control.auto_restart`: keep `false` unless you want unattended replays.
- `control.aim_horizon_s`: how early the paddle starts moving to the intercept.
- `physics.commit_window_ms`: no new aim updates this close to impact.
- `physics.target_deadband_px`: ignore target changes smaller than this.
- `input.backend`: `auto`, `helper`, `uinput`, or `null`.
- `input.touch_*`: logical-to-raw mapping; F10 updates these automatically.

`calibration.json` is written by F10 and loaded on the next start if the
Waydroid window cannot be found.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

The vision tests use real frames under `tests/data/`, including a playing frame,
low-ball frames, the yellow game-over burst, and the pink game-over screen.
Controller tests use a fake backend, so they never inject input. Helper tests
use an in-memory pipe instead of the real Waydroid FIFO.

## Performance

Measured on the Intel i5-8350U / 1366x768 host:

| Metric | Result |
| --- | --- |
| Capture | 384 x 718 BGRA at 60.0-60.3 FPS (~66 MB/s), 0-15 ms frame age |
| Vision pass (playing, tracked) | 0.6–1.3 ms on the benchmark frames |
| Vision pass (full-field reacquisition) | About 2–4 ms |
| Vision pass (game-over burst) | 2.6–3.7 ms/frame |
| Vision pass (pink screen) | 0.13–0.22 ms/frame |
| Full control loop | 59-61 FPS in live runs |
| Predictor update + intercept | Under 0.06 ms/frame on a live-round recording |
| Input | single `sendall` per change; no per-event process |

The vision budget is deliberately small: the ball is tracked with contours in a
playfield ROI, state fractions are sampled on a 4x4 pixel grid, and the
game-over caption is only inspected when the paddle is absent.

Live validation exercised both the Waydroid helper and the uinput fallback.
A helper round reached 90 hits after switching to the predicted search window.
All five Hyprland bindings were verified. F12 released the helper's held touch
within 80 ms in the timed test, and Ctrl+C also released an active touch.
F10's two-point fit reproduced the measured touch mapping (offset 140.0,
scale 0.534819). The ADB fallback captured a moving round at about 21 FPS in
a short test.

See the live stats line every 5 seconds for the current capture FPS, frame age,
loop FPS, ball velocity, intercept and send count.

## Limitations and safety

- **Waydroid must show the game.** If Instagram navigates away, the state
  becomes `other` and the bot releases and waits. It does not tap through chat
  UI on its own.
- **The capture region is fixed** while running. Press F10 after moving
  Waydroid; keep the tested window size for the helper's raw touch range.
- **The helper needs root** to create the FIFO inside the Android container's
  mount namespace. It exposes only the touch API described above and does not
  execute arbitrary commands.
- **The uinput fallback needs window focus** and visible pixels. It is a
  convenience fallback, not a low-latency replacement for the helper.
- **Auto-restart is disabled by default** and only runs while armed. A tap is a
  synthetic touch on the Play again button; if Instagram changes its layout,
  adjust `input.restart_logical`.
- **Game updates can change colours or physics.** Re-run F10 and the tests, and
  update `vision.py` thresholds if the field or heart hue shifts.
- The bot plays a game inside a container on your own account. Use it at your
  own risk with respect to Instagram's terms of service.

## Troubleshooting

**`wf-recorder exited during startup`**

The game window may not be visible, the region may be stale, or another
recorder may be running. Run with `--capture-backend adb` to confirm the rest
of the pipeline, then press F10 or move Waydroid back to (690, 38).

**`input helper is not running`**

```bash
sudo systemctl status emoji-bot-input
sudo journalctl -u emoji-bot-input -n 50
sudo systemctl restart emoji-bot-input
```

The helper logs when it finds `system_server` and when it creates the FIFO.

**Paddle does not move**

Check the stats line for `helper` vs `uinput` vs `null`. With `uinput`, keep the
Waydroid window focused. With `helper`, verify:

```bash
printf 'status\n' | socat - UNIX-CONNECT:/run/emoji-bot/input.sock
```

If `ready` is false, wait for InputReader enumeration or restart the service.

**Paddle moves to the wrong place**

Press F10 while armed and playing. It measures the paddle at two touch points
and fits the raw scale/offset, then saves `calibration.json`. When disarmed or
outside a round, F10 refreshes the window region without injecting a touch.

**Debug window covers the game**

The rule places it at (12, 38). If your layout is different, edit
`debug.window_x`, `debug.window_y`, or `debug.video_size` in `config.json`.

## Uninstall

```bash
sudo systemctl disable --now emoji-bot-input
sudo rm /etc/systemd/system/emoji-bot-input.service
sudo rm -f /etc/udev/rules.d/99-emoji-bot-uinput.rules
rm -rf .venv
```

Runtime F8–F12 bindings are removed when the bot exits. If it was killed with
`SIGKILL`, reload Hyprland or run `hyprctl eval 'hl.unbind("F8")'` for any key
that remains bound.
