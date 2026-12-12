"""
Two-Hand Violent Shake Detector
===============================
Detects when both hands are shaken rapidly in front of a webcam and plays
a synthesized shaker/beep sound (or a custom sound.wav if present).
"""

import os
import sys
import time
import urllib.request
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import pygame
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

# ==============================================================================
# CONFIG - Tune these values to adjust detection sensitivity and behavior
# ==============================================================================
CONFIG = {
    # Camera settings
    "CAMERA_INDEX": 0,              # Default webcam index (0, 1, ...)
    "FRAME_WIDTH": 1280,            # Requested capture width
    "FRAME_HEIGHT": 720,            # Requested capture height

    # MediaPipe HandLandmarker settings
    "MODEL_FILENAME": "hand_landmarker.task",
    "MODEL_URL": (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    ),
    "MIN_DETECTION_CONFIDENCE": 0.6,
    "MIN_PRESENCE_CONFIDENCE": 0.6,
    "MIN_TRACKING_CONFIDENCE": 0.6,

    # Rolling motion window & shake thresholds
    "WINDOW_SECONDS": 0.6,          # Rolling history window (0.5 - 0.7s recommended)
    "MIN_SAMPLES": 5,               # Minimum frames in window before evaluating
    "HAND_TIMEOUT_SECONDS": 0.3,    # Clear hand history if unseen for this long

    # Movement thresholds (normalized by hand size: wrist -> middle finger MCP)
    "SPEED_THRESHOLD": 3.0,         # Avg normalized speed (hand-lengths / sec)
    "AMPLITUDE_THRESHOLD": 0.45,    # Min excursion (max-min range in hand-lengths)
    "MIN_REVERSALS": 3,             # Min velocity sign changes within the window
    "REVERSAL_MIN_SPEED": 0.8,      # Ignore tiny jitter slower than this (hand-lengths/s)

    # Intensity scaling (values at which intensity reaches 1.0)
    "MAX_SPEED_FOR_INTENSITY": 10.0,
    "MAX_REVERSALS_FOR_INTENSITY": 8,

    # Sound & feedback settings
    "COOLDOWN_SECONDS": 0.7,        # Minimum seconds between sound triggers
    "SOUND_FLASH_SECONDS": 0.35,    # How long "SOUND!" stays on screen
    "CUSTOM_SOUND_FILE": "C:/Users/fd2094/Downloads/huss.wav",
    "SAMPLE_RATE": 44100,
    "SOUND_DURATION": 0.25,         # Duration of synthesized sound in seconds
    "MIN_VOLUME": 0.2,              # Minimum volume when triggered (0.0 - 1.0)
    "MAX_VOLUME": 1.0,              # Maximum volume at full intensity (0.0 - 1.0)
}


class HandMotionTracker:
    """Tracks a single hand's normalized palm motion over a rolling time window."""

    def __init__(self, config: dict):
        self.config = config
        self.samples: deque[tuple[float, float, float]] = deque()  # (t, norm_x, norm_y)
        self.last_seen: float = 0.0
        self.is_shaking: bool = False
        self.intensity: float = 0.0
        self.last_palm_px: tuple[int, int] | None = None

    def reset(self) -> None:
        """Clear stored motion history."""
        self.samples.clear()
        self.is_shaking = False
        self.intensity = 0.0
        self.last_palm_px = None

    def update(self, landmarks, frame_w: int, frame_h: int, now: float) -> None:
        """
        Record the current palm position normalized by hand size and
        evaluate whether the hand is shaking.
        """
        self.last_seen = now

        # Wrist (0) and MCP joints (5, 9, 13, 17) give a stable palm center
        wrist = landmarks[0]
        middle_mcp = landmarks[9]
        palm_indices = (0, 5, 9, 13, 17)

        palm_x = sum(landmarks[i].x for i in palm_indices) / len(palm_indices)
        palm_y = sum(landmarks[i].y for i in palm_indices) / len(palm_indices)

        # Store pixel coordinates for on-screen label placement
        self.last_palm_px = (int(palm_x * frame_w), int(palm_y * frame_h))

        # Hand size in pixels (wrist to middle-finger MCP)
        dx_size = (middle_mcp.x - wrist.x) * frame_w
        dy_size = (middle_mcp.y - wrist.y) * frame_h
        hand_size_px = max((dx_size ** 2 + dy_size ** 2) ** 0.5, 1e-4)

        # Convert palm position into hand-size-normalized units
        norm_x = (palm_x * frame_w) / hand_size_px
        norm_y = (palm_y * frame_h) / hand_size_px

        self.samples.append((now, norm_x, norm_y))

        # Prune samples outside the rolling window
        cutoff = now - self.config["WINDOW_SECONDS"]
        while self.samples and self.samples[0][0] < cutoff:
            self.samples.popleft()

        self._evaluate()

    def check_timeout(self, now: float) -> None:
        """Reset tracker if the hand has not been seen recently."""
        if self.samples and (now - self.last_seen) > self.config["HAND_TIMEOUT_SECONDS"]:
            self.reset()

    def _evaluate(self) -> None:
        """Compute speed, amplitude, velocity reversals, and shake state."""
        if len(self.samples) < self.config["MIN_SAMPLES"]:
            self.is_shaking = False
            self.intensity = 0.0
            return

        xs = [s[1] for s in self.samples]
        ys = [s[2] for s in self.samples]
        amplitude = max(max(xs) - min(xs), max(ys) - min(ys))

        vx_list = []
        vy_list = []
        speeds = []

        for i in range(1, len(self.samples)):
            t0, x0, y0 = self.samples[i - 1]
            t1, x1, y1 = self.samples[i]
            dt = t1 - t0
            if dt <= 1e-6:
                continue
            vx = (x1 - x0) / dt
            vy = (y1 - y0) / dt
            vx_list.append(vx)
            vy_list.append(vy)
            speeds.append((vx ** 2 + vy ** 2) ** 0.5)

        if not speeds:
            self.is_shaking = False
            self.intensity = 0.0
            return

        avg_speed = sum(speeds) / len(speeds)
        reversals = max(
            self._count_reversals(vx_list),
            self._count_reversals(vy_list),
        )

        # Compute 0..1 intensity score
        speed_score = min(avg_speed / self.config["MAX_SPEED_FOR_INTENSITY"], 1.0)
        rev_score = min(reversals / self.config["MAX_REVERSALS_FOR_INTENSITY"], 1.0)
        self.intensity = 0.6 * speed_score + 0.4 * rev_score

        has_motion = (
            avg_speed >= self.config["SPEED_THRESHOLD"]
            or amplitude >= self.config["AMPLITUDE_THRESHOLD"]
        )
        has_reversals = reversals >= self.config["MIN_REVERSALS"]
        self.is_shaking = bool(has_motion and has_reversals)

    def _count_reversals(self, velocities: list[float]) -> int:
        """Count sign changes in velocity, ignoring small jitter."""
        min_v = self.config["REVERSAL_MIN_SPEED"]
        reversals = 0
        last_sign = 0

        for v in velocities:
            if abs(v) < min_v:
                continue
            sign = 1 if v > 0 else -1
            if last_sign != 0 and sign != last_sign:
                reversals += 1
            last_sign = sign

        return reversals


def ensure_hand_model(config: dict) -> str:
    """Return path to hand_landmarker.task, downloading it if not present."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, config["MODEL_FILENAME"])
    if not os.path.isfile(model_path):
        print(f"[INFO] Downloading MediaPipe hand landmarker model to {model_path}...")
        urllib.request.urlretrieve(config["MODEL_URL"], model_path)
        print("[INFO] Model download complete.")
    return model_path


def build_shaker_sound(sample_rate: int, duration: float) -> pygame.mixer.Sound:
    """Synthesize a crisp shaker-like percussive burst + chime in NumPy."""
    num_samples = int(sample_rate * duration)
    t = np.linspace(0.0, duration, num_samples, endpoint=False)

    # Exponential decay envelope for a punchy shaker hit
    envelope = np.exp(-14.0 * t) * (1.0 - np.exp(-120.0 * t))

    # Filtered noise burst (shaker texture) + high-frequency chime
    rng = np.random.default_rng(42)
    noise = rng.uniform(-1.0, 1.0, num_samples)
    shaker = np.diff(noise, prepend=noise[0]) * 0.55
    tone = 0.45 * np.sin(2.0 * np.pi * 880.0 * t)

    wave = (shaker + tone) * envelope
    peak = np.max(np.abs(wave))
    if peak > 0:
        wave = wave / peak

    pcm = (wave * 32767 * 0.85).astype(np.int16)
    stereo = np.column_stack((pcm, pcm))
    return pygame.sndarray.make_sound(stereo)


def load_sound(config: dict) -> pygame.mixer.Sound | None:
    """Initialize pygame mixer and load sound.wav if present, else synthesize."""
    try:
        pygame.mixer.init(
            frequency=config["SAMPLE_RATE"],
            size=-16,
            channels=2,
            buffer=512,
        )
    except pygame.error as exc:
        print(f"[WARNING] Could not initialize audio output: {exc}")
        return None

    sound_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        config["CUSTOM_SOUND_FILE"],
    )
    if os.path.isfile(sound_path):
        try:
            print(f"[INFO] Loaded custom sound: {sound_path}")
            return pygame.mixer.Sound(sound_path)
        except pygame.error as exc:
            print(f"[WARNING] Failed to load {sound_path} ({exc}); using built-in sound.")

    return build_shaker_sound(config["SAMPLE_RATE"], config["SOUND_DURATION"])


def draw_hud(
    frame,
    intensity: float,
    fps: float,
    flash_active: bool,
    hands_detected: int,
) -> None:
    """Draw the intensity bar, FPS counter, and SOUND! flash overlay."""
    _, w = frame.shape[:2]

    # Top-left status panel
    cv2.rectangle(frame, (15, 15), (320, 115), (20, 20, 20), -1)
    cv2.rectangle(frame, (15, 15), (320, 115), (80, 80, 80), 1)

    cv2.putText(
        frame,
        f"FPS: {fps:5.1f}  |  Hands: {hands_detected}/2",
        (25, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (230, 230, 230),
        2,
    )

    # Intensity bar
    bar_x, bar_y, bar_w, bar_h = 25, 65, 280, 22
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)

    fill_w = int(bar_w * max(0.0, min(1.0, intensity)))
    if intensity < 0.4:
        bar_color = (80, 200, 120)
    elif intensity < 0.75:
        bar_color = (0, 200, 255)
    else:
        bar_color = (0, 80, 255)

    if fill_w > 0:
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_color, -1)

    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (200, 200, 200), 1)
    cv2.putText(
        frame,
        f"Intensity: {int(intensity * 100)}%",
        (bar_x, bar_y + 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (210, 210, 210),
        1,
    )

    if flash_active:
        banner = "SOUND!"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 1.8
        thickness = 4
        (tw, th), _ = cv2.getTextSize(banner, font, scale, thickness)
        bx = (w - tw) // 2
        by = 90
        cv2.rectangle(frame, (bx - 20, by - th - 15), (bx + tw + 20, by + 15), (0, 140, 255), -1)
        cv2.putText(frame, banner, (bx, by), font, scale, (255, 255, 255), thickness)


def main() -> int:
    try:
        model_path = ensure_hand_model(CONFIG)
    except Exception as exc:
        print(f"[ERROR] Could not obtain MediaPipe hand model: {exc}")
        return 1

    cap = cv2.VideoCapture(CONFIG["CAMERA_INDEX"])
    if not cap.isOpened():
        print(
            f"[ERROR] Could not open webcam at index {CONFIG['CAMERA_INDEX']}. "
            "Check that a camera is connected and not used by another app."
        )
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CONFIG["FRAME_WIDTH"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG["FRAME_HEIGHT"])

    sound = load_sound(CONFIG)

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=CONFIG["MIN_DETECTION_CONFIDENCE"],
        min_hand_presence_confidence=CONFIG["MIN_PRESENCE_CONFIDENCE"],
        min_tracking_confidence=CONFIG["MIN_TRACKING_CONFIDENCE"],
    )

    landmark_style = vision.drawing_styles.get_default_hand_landmarks_style()
    connection_style = vision.drawing_styles.get_default_hand_connections_style()

    trackers = [HandMotionTracker(CONFIG), HandMotionTracker(CONFIG)]
    last_sound_time = 0.0
    flash_until = 0.0
    prev_frame_time = time.perf_counter()
    start_time = prev_frame_time
    last_timestamp_ms = -1
    fps = 0.0

    window_name = "Two-Hand Shake Detector (Press Q or ESC to quit)"

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("[ERROR] Failed to read frame from webcam.")
                    break

                # Mirror for natural interaction
                frame = cv2.flip(frame, 1)
                frame_h, frame_w = frame.shape[:2]

                now = time.perf_counter()
                dt = now - prev_frame_time
                prev_frame_time = now
                if dt > 0:
                    instant_fps = 1.0 / dt
                    fps = instant_fps if fps == 0.0 else (0.9 * fps + 0.1 * instant_fps)

                # Monotonically increasing timestamp in ms required by VIDEO mode
                timestamp_ms = int((now - start_time) * 1000)
                if timestamp_ms <= last_timestamp_ms:
                    timestamp_ms = last_timestamp_ms + 1
                last_timestamp_ms = timestamp_ms

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                hand_landmarks_list = result.hand_landmarks or []
                handedness_list = result.handedness or []

                # Map detected hands to tracker slots (Left -> 0, Right -> 1, with fallback)
                used_slots: set[int] = set()
                for idx, hand_lms in enumerate(hand_landmarks_list[:2]):
                    slot = idx
                    if idx < len(handedness_list) and handedness_list[idx]:
                        label = handedness_list[idx][0].category_name
                        preferred = 0 if label == "Left" else 1
                        slot = preferred if preferred not in used_slots else (1 - preferred)
                    used_slots.add(slot)

                    vision.drawing_utils.draw_landmarks(
                        frame,
                        hand_lms,
                        vision.HandLandmarksConnections.HAND_CONNECTIONS,
                        landmark_style,
                        connection_style,
                    )

                    tracker = trackers[slot]
                    tracker.update(hand_lms, frame_w, frame_h, now)

                    if tracker.last_palm_px is not None:
                        px, py = tracker.last_palm_px
                        status_text = "Shaking" if tracker.is_shaking else "Still"
                        color = (0, 220, 255) if tracker.is_shaking else (200, 200, 200)
                        cv2.putText(
                            frame,
                            status_text,
                            (max(10, px - 40), max(30, py - 25)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            color,
                            2,
                        )

                # Decay trackers for any hand not seen this frame
                for slot, tracker in enumerate(trackers):
                    if slot not in used_slots:
                        tracker.check_timeout(now)

                both_visible = len(hand_landmarks_list) >= 2
                both_shaking = both_visible and all(t.is_shaking for t in trackers)

                if both_visible:
                    combined_intensity = 0.5 * (trackers[0].intensity + trackers[1].intensity)
                elif len(hand_landmarks_list) == 1:
                    active = [trackers[s].intensity for s in used_slots]
                    combined_intensity = active[0] * 0.5 if active else 0.0
                else:
                    combined_intensity = 0.0

                if both_shaking and (now - last_sound_time) >= CONFIG["COOLDOWN_SECONDS"]:
                    last_sound_time = now
                    flash_until = now + CONFIG["SOUND_FLASH_SECONDS"]
                    if sound is not None:
                        vol = CONFIG["MIN_VOLUME"] + combined_intensity * (
                            CONFIG["MAX_VOLUME"] - CONFIG["MIN_VOLUME"]
                        )
                        sound.set_volume(max(0.0, min(1.0, vol)))
                        sound.play()

                draw_hud(
                    frame,
                    intensity=combined_intensity,
                    fps=fps,
                    flash_active=(now < flash_until),
                    hands_detected=len(hand_landmarks_list),
                )

                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:  # 'q' or ESC
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if pygame.mixer.get_init():
            pygame.mixer.quit()

    return 0


if __name__ == "__main__":
    sys.exit(main())
