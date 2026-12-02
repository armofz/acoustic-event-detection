"""Real-time detector of the MVP that listens to the microphone (or plays a test clip), classifies the last 2 s
every 0.5 s and decides when to raise an alert. Every result is passed to on_message as a dict.
The audio stays in memory and is never saved to disk.
"""
import csv
import queue
import random
import threading
import time
from pathlib import Path

import librosa
import numpy as np
import sounddevice as sd
import torch

from make_cqt import cqt
from make_logmel import OUT_DIR, SAMPLE_RATE, SEGMENT_LENGTH, logmel
from panns_models import load_panns
from train import make_model


# The MVP uses dataset v2: its test clips for the simulations and only the models trained on it
MANIFEST = Path("data/splits/manifest_v2.csv")
VERSION = MANIFEST.stem.removeprefix("manifest_")
# Folders where the models are searched; app.py --models-dir adds more
MODELS_DIRS = [Path("models"), Path("results_v2/models")]
HOP_LENGTH = SAMPLE_RATE // 2    # a new 2 s window every 0.5 s
STARTUP_S = 1.0
MIN_LEVEL_DB = -50
COOLDOWN_S = 5
ALL_THREADS = torch.get_num_threads()
# Vibration patterns the user can choose from, in ms (vibrate, pause, vibrate...), each one at most about 3 s
PATTERN_LIBRARY = {
    "one_short": [300],
    "one_long": [800],
    "one_very_long": [2000],
    "two_quick": [100, 50, 100, 50],
    "two_short": [150, 100, 150],
    "two_long": [800, 300, 800],
    "short_long": [200, 200, 600],
    "long_short": [600, 200, 200],
    "three_short": [200, 200, 200, 200, 200],
    "three_medium": [400, 200, 400, 200, 400],
    "three_very_long": [900, 300, 900, 300, 900],
    "long_short_long": [600, 200, 200, 200, 600],
    "four_quick": [100, 100, 100, 100, 100, 100, 100],
    "heartbeat": [100, 100, 100, 600, 100, 100, 100],
    "ramp_up": [100, 150, 200, 150, 300, 150, 500],
    "ramp_down": [500, 150, 300, 150, 200, 150, 100],
    "five_medium": [250, 100, 250, 100, 250, 100, 250, 100, 250],
    "sos": [100, 100, 100, 100, 100, 300, 400, 100, 400, 100, 400, 300, 100, 100, 100, 100, 100],
}
# Default pattern of every class that can alert. The user can change it in the page.
# The home sounds (speech, music, pets...) have no pattern because they never alert
PATTERNS = {"alarm": "three_medium", "siren": "three_very_long", "glass_breaking": "two_quick",
            "door_knock_bell": "two_short", "door_slam": "one_long", "crying": "three_short",
            "scream_shout": "long_short"}
# Classes that alert when the detector starts. The other classes of PATTERNS start off and the user can activate them
ALERT_EVENTS = {"alarm", "siren", "glass_breaking", "door_knock_bell"}


def list_models(models_dirs):
    """Model files of dataset v2 that can be loaded, as paths like 'results_v2/models/cnn14_waveform_v2_seed666.pt'"""
    model_files = [f for folder in models_dirs for f in folder.glob("*.pt")]
    return sorted(str(f) for f in model_files
                  if features_name(f).endswith(f"_{VERSION}") and (OUT_DIR / f"{features_name(f)}.npz").exists())


def features_name(model_file):
    """'linear_panns_cnn14_v1_seed1.pt' -> 'panns_cnn14_v1'."""
    return Path(model_file).stem.split("_", 1)[-1].rsplit("_seed", 1)[0]


def load_model(model_file):
    """Load a model trained by train.py, and returns its classes and a function from a 2 s waveform to class probabilities."""
    model_type, features = Path(model_file).name.split("_", 1)[0], features_name(model_file)
    checkpoint = torch.load(model_file, map_location="cpu")
    classes = checkpoint["classes"]
    data = np.load(OUT_DIR / f"{features}.npz")
    mean, std = float(data["mean"]), float(data["std"])
    # Same input as in training: log-Mel or CQT for the CNN, Cnn14 embedding for linear, waveform for fine-tuned PANNs
    if features.startswith("logmel"):
        n_fft = int(data["n_fft"])
        to_input = lambda window: logmel(window, n_fft)
    elif features.startswith("cqt"):
        to_input = cqt
    elif features.startswith("panns_cnn14"):
        cnn14 = load_panns("cnn14").eval()
        to_input = lambda window: cnn14(torch.from_numpy(window)[None])["embedding"][0].numpy()
    else:
        to_input = lambda window: window

    model = make_model(model_type, 2048, len(classes))    # Size of the Cnn14 embedding
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    torch.set_num_threads(1 if model_type == "cnn" else ALL_THREADS)

    def predict(window):
        with torch.no_grad():
            x = (to_input(window) - mean) / std
            scores = model(torch.from_numpy(np.asarray(x, dtype=np.float32))[None, None])
            return torch.softmax(scores, dim=1)[0].numpy()
    return classes, predict


def test_clips():
    """Clips of the test split by class for the simulations"""
    with open(MANIFEST, newline="", encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if row["split"] == "test"]
    return {cls: [row for row in rows if row["class"] == cls] for cls in {row["class"] for row in rows}}


class Detector:
    def __init__(self, on_message, models_dirs=MODELS_DIRS):
        self.on_message = on_message
        self.models_dirs = models_dirs
        self.blocks = queue.Queue()    # 0.5 s blocks of audio from the microphone or from a simulated clip
        self.stream = None    # microphone stream while listening
        self.simulating = False
        # Class of the clip being simulated, and whether the page asked to stop it
        self.simulated_event, self.stop_requested = None, False
        self.clips = test_clips()
        self.model_name, self.classes, self.predict = None, [], None
        self.events = set(ALERT_EVENTS)    # events the user wants to be alerted of
        # Pattern chosen for every event. It is kept in memory only, so it goes back to PATTERNS on restart
        self.patterns = dict(PATTERNS)
        self.threshold = 0.6    # minimum probability to alert
        self.reset()
        threading.Thread(target=self.run, daemon=True).start()

    def reset(self):
        """Forget the audio of the last window and the last detections."""
        self.window = np.zeros(SEGMENT_LENGTH, dtype=np.float32)
        self.n_blocks, self.candidate, self.last_alert = 0, None, {}

    def status(self):
        return {"type": "status", "listening": self.stream is not None,
                "simulating": self.simulating, "simulated_event": self.simulated_event,
                "models": list_models(self.models_dirs), "model": self.model_name, "classes": self.classes,
                "events": sorted(self.events), "threshold": self.threshold,
                "patterns": self.patterns, "pattern_library": PATTERN_LIBRARY}

    def handle(self, command):
        """Listen, model, settings, pattern, simulate or stop the simulation."""
        try:
            if command["type"] == "listen":
                self.start_mic() if command["on"] else self.stop_mic()
            elif command["type"] == "model":
                # The name comes from the page: only models of the models folders are accepted
                if command["name"] not in list_models(self.models_dirs):
                    raise ValueError(f"Unknown model: {command['name']}")
                # Load first, so if it fails the previous model stays selected
                self.classes, self.predict = load_model(command["name"])
                self.model_name = command["name"]
                self.reset()
            elif command["type"] == "settings":
                # Only classes with a vibration pattern can alert: the home sounds can never be activated
                unknown = set(command["events"]) - set(PATTERNS)
                if unknown:
                    raise ValueError(f"These events cannot alert: {sorted(unknown)}")
                self.events, self.threshold = set(command["events"]), float(command["threshold"])
            elif command["type"] == "pattern":
                # Only the classes that can alert have a pattern, and only patterns of the library can be chosen
                if command["event"] not in PATTERNS:
                    raise ValueError(f"This event cannot alert: {command['event']}")
                if command["name"] not in PATTERN_LIBRARY:
                    raise ValueError(f"Unknown pattern: {command['name']}")
                self.patterns[command["event"]] = command["name"]
            elif command["type"] == "simulate" and not self.simulating:
                if command["event"] not in self.clips:
                    raise ValueError(f"Unknown event: {command['event']}")
                clip = random.choice(self.clips[command["event"]])
                self.simulating, self.simulated_event, self.stop_requested = True, command["event"], False
                threading.Thread(target=self.play_clip, args=(clip,), daemon=True).start()
                self.on_message({"type": "simulation", "event": command["event"], "clip_id": clip["clip_id"]})
            elif command["type"] == "stop_simulation":
                self.stop_requested = True
        except Exception as error:
            self.on_message({"type": "error", "message": str(error)})
        self.on_message(self.status())

    def start_mic(self):
        if self.stream is None:
            self.reset()
            self.n_blocks = -int(STARTUP_S * SAMPLE_RATE / HOP_LENGTH)
            self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=HOP_LENGTH,
                                         callback=lambda data, frames, time_info, status: self.blocks.put(data[:, 0].copy()))
            self.stream.start()

    def stop_mic(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def play_clip(self, clip):
        was_listening = self.stream is not None
        try:
            self.stop_mic()
            self.reset()
            waveform, _ = librosa.load(clip["path"], sr=SAMPLE_RATE)
            silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
            audio = np.concatenate([silence, waveform, silence])
            for start in range(0, len(audio) - HOP_LENGTH + 1, HOP_LENGTH):
                if self.stop_requested:
                    break
                self.blocks.put(audio[start:start + HOP_LENGTH])
                time.sleep(HOP_LENGTH / SAMPLE_RATE)
        finally:
            self.simulating, self.simulated_event = False, None
            if was_listening:
                self.start_mic()
            self.on_message(self.status())

    def run(self):
        """Process every 0.5 s block: slide the 2 s window, classify it and send the result to the pages."""
        while True:
            block = self.blocks.get()
            self.n_blocks += 1
            if self.n_blocks <= 0:    # startup click of the microphone
                continue
            self.window = np.concatenate([self.window[len(block):], block])
            level_db = float(10 * np.log10(np.mean(block ** 2) + 1e-10))
            frame = {"type": "frame", "level_db": round(level_db, 1),
                     "spectrogram": np.round(logmel(block, 1024)).astype(int).T.tolist()}    # 64 bands x 51 frames
            if self.predict is not None:
                probabilities = self.predict(self.window)
                frame["probabilities"] = {cls: round(float(p), 3) for cls, p in zip(self.classes, probabilities)}
                self.decide(probabilities, float(10 * np.log10(np.mean(self.window ** 2) + 1e-10)))
            self.on_message(frame)

    def decide(self, probabilities, level_db):
        """Alert when the same selected event is the most likely one, above the threshold, in 2 windows in a row."""
        event = self.classes[int(np.argmax(probabilities))]
        confidence = float(np.max(probabilities))
        is_candidate = event in self.events and confidence >= self.threshold and level_db >= MIN_LEVEL_DB
        if is_candidate and self.candidate == event and time.time() - self.last_alert.get(event, 0) > COOLDOWN_S:
            self.last_alert[event] = time.time()
            self.on_message({"type": "alert", "event": event, "confidence": round(confidence, 3),
                             "pattern": PATTERN_LIBRARY[self.patterns[event]], "time": time.strftime("%H:%M:%S")})
        self.candidate = event if is_candidate else None