# Two-Hand Shake Sound Detector

A webcam-based Python application that uses **MediaPipe Hands** and **OpenCV** to detect when you shake both hands violently at the same time and plays a sound via **Pygame** (using a synthesized NumPy shaker/chime sound, or your own `sound.wav`).

## Features

- Live mirrored webcam preview with hand landmark overlays.
- Size-normalized hand tracking (works close to or far from the camera).
- Rolling-window shake detection requiring both high speed/amplitude **and** rapid direction reversals.
- Triggers only when **both hands** are shaking simultaneously, with a cooldown and intensity-scaled volume.
- On-screen `"Shaking"` / `"Still"` labels, intensity bar, FPS counter, and `"SOUND!"` flash.

## Setup

> **Note on Python version:** MediaPipe works best on **Python 3.10 or 3.11**. Newer Python versions (such as 3.13/3.14) may not have prebuilt MediaPipe wheels.

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

## Run

```bash
python shake_detector.py
```

Press **`q`** or **`ESC`** to quit.

### Custom Sound (Optional)

Place a `sound.wav` file in the same folder as `shake_detector.py`. If present, the program will play `sound.wav` instead of the built-in synthesized sound.

## Tuning Guide (`CONFIG` in `shake_detector.py`)

All tunable parameters live in the `CONFIG` dictionary at the top of `shake_detector.py`:

| Key | Default | What to change |
|---|---|---|
| `SPEED_THRESHOLD` | `3.0` | Lower (e.g. `2.0`) if shakes aren't detected; raise (e.g. `4.5`) if normal waving triggers it. |
| `AMPLITUDE_THRESHOLD` | `0.45` | Lower for smaller/tighter shakes; raise to require wider arm/hand sweeps. |
| `MIN_REVERSALS` | `3` | Lower to `2` for easier triggering; raise to `4`–`5` to require more back-and-forth oscillation. |
| `WINDOW_SECONDS` | `0.6` | Rolling time window (`0.5`–`0.7`s). Longer windows make `MIN_REVERSALS` easier to hit. |
| `REVERSAL_MIN_SPEED` | `0.8` | Raise if landmark jitter counts as reversals; lower if slow/subtle reversals are missed. |
| `COOLDOWN_SECONDS` | `0.5` | Minimum delay between sound triggers. |
| `CAMERA_INDEX` | `0` | Change to `1` or `2` if you have multiple webcams. |

## Troubleshooting

- **`Could not open webcam at index 0`**: Close other apps using the camera (Zoom, Teams, browser tabs) or change `CAMERA_INDEX` in `CONFIG`. On macOS, grant Terminal/IDE camera permissions in System Settings -> Privacy & Security -> Camera.
- **`pip install mediapipe` fails**: Check `python --version`. If you are on Python 3.13+, install Python 3.10 or 3.11 and recreate `.venv` with that version.
- **No sound**: Check your system volume/output device, or place a standard 16-bit PCM `sound.wav` in the project directory.
