"""Test the detector with the real microphone, saving only alerts and marks (never audio) in results/live/.
loopback: plays test clips through the speaker; detection rate per class and latency from the start of the event.
session: listens for --minutes while you type a word + Enter when something happens; false alarms and latency.
Run from the repo root: python src/live_test.py --mode loopback
"""
import argparse
import csv
import random
import sys
import threading
import time
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import sounddevice as sd

from detector import ALERT_EVENTS, COOLDOWN_S, MANIFEST, PATTERNS, STARTUP_S, Detector, load_model
from make_logmel import SAMPLE_RATE
from predict_windows import event_start

MATCH_BEFORE_S = 2
MATCH_AFTER_S = 10
WAIT_AFTER_CLIP_S = 3
HEARD_RISE_DB = 6
MEL_FREQUENCIES = librosa.mel_frequencies(66, fmin=50, fmax=14000)[1:-1]
BAND = np.flatnonzero((MEL_FREQUENCIES >= 300) & (MEL_FREQUENCIES <= 8000))


def parse_args():
    """Read the mode, the model and the test options from the command line"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["loopback", "session"], required=True)
    parser.add_argument("--model-file", type=Path, default=Path("results_v2/models/cnn14_waveform_v2_seed666.pt"))
    parser.add_argument("--events", choices=["default", "all"], default="default", help="4 alert classes or all 7")
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--per-class", type=int, default=5, help="loopback: clips of each active event")
    parser.add_argument("--home", type=int, default=10, help="loopback: clips of home sounds")
    parser.add_argument("--max-duration", type=float, default=12, help="loopback: longest clip in s")
    parser.add_argument("--output-device", default=None, help="loopback: speaker number or name")
    parser.add_argument("--minutes", type=float, default=30, help="session: length")
    parser.add_argument("--out-dir", type=Path, default=Path("results/live"))
    return parser.parse_args()


def percentiles(values):
    if not values:
        return "no values"
    return (f"p50 {np.median(values):.2f} s  p95 {np.percentile(values, 95):.2f} s  max {max(values):.2f} s "
            f"(n {len(values)})")


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def run_loopback(args, events, heard, name):
    """Play test clips through the speaker and match each one with the alerts that come while it sounds"""
    with open(MANIFEST, newline="", encoding="utf-8") as f:
        test = sorted((row for row in csv.DictReader(f)
                       if row["split"] == "test" and float(row["duration_s"]) <= args.max_duration),
                      key=lambda row: row["clip_id"])
    chooser = random.Random(0)
    clips = []
    for event in sorted(events):
        options = [row for row in test if row["class"] == event]
        clips += chooser.sample(options, min(args.per_class, len(options)))
    home = [row for row in test if row["class"] not in PATTERNS]
    clips += chooser.sample(home, min(args.home, len(home)))
    chooser.shuffle(clips)

    rows = []
    try:
        for number, clip in enumerate(clips, start=1):
            waveform, _ = librosa.load(clip["path"], sr=SAMPLE_RATE)
            frames_before, alerts_before = heard["frames"], len(heard["alerts"])
            heard["levels"].clear()
            band_before = np.median(heard["bands"][-2:])
            played_at = time.time()
            sd.play(waveform, SAMPLE_RATE, device=args.output_device)
            sd.wait()
            time.sleep(WAIT_AFTER_CLIP_S)
            if heard["frames"] == frames_before:
                raise RuntimeError("The detector stopped receiving audio; the clips so far are saved")

            rise_db = max(heard["bands"][-(heard["frames"] - frames_before):]) - band_before
            alerts = heard["alerts"][alerts_before:]
            right = [alert["at"] for alert in alerts if alert["event"] == clip["class"]]
            offset = event_start(waveform)
            rows.append({"clip_id": clip["clip_id"], "class": clip["class"], "is_event": clip["class"] in events,
                         "max_level_db": round(max(heard["levels"]), 1), "rise_300_8000hz_db": round(rise_db, 1),
                         "alerts": " ".join(alert["event"] for alert in alerts),
                         "detected": bool(right), "any_alert": bool(alerts),
                         "latency_s": round(right[0] - played_at - offset, 3) if right and offset is not None else ""})
            print(f"{number}/{len(clips)} {clip['class']:20s} alerts: {rows[-1]['alerts'] or '-'}  "
                  f"latency: {rows[-1]['latency_s'] or '-'}  level: {rows[-1]['max_level_db']} dB"
                  + (f"  (only {rise_db:.0f} dB above the room noise)" if rise_db < HEARD_RISE_DB and not alerts
                     else "  (may be clipping, lower the volume)" if rows[-1]["max_level_db"] > -3 else ""))
            if number == 3 and all(r["rise_300_8000hz_db"] < HEARD_RISE_DB and not r["any_alert"] for r in rows):
                raise RuntimeError("The first 3 clips were not heard: is the sound on and the volume up?")
            time.sleep(COOLDOWN_S)
    except (KeyboardInterrupt, RuntimeError) as error:
        print(error or "Test stopped early")
    finally:
        write_csv(args.out_dir / f"{name}_clips.csv", rows)

    summary = [f"clips played: {len(rows)} of {len(clips)}"]
    for event in sorted(events):
        of_class = [row for row in rows if row["class"] == event]
        summary.append(f"{event}: detected {sum(r['detected'] for r in of_class)}/{len(of_class)}, "
                       f"any alert {sum(r['any_alert'] for r in of_class)}/{len(of_class)}")
    others = [row for row in rows if not row["is_event"]]
    summary.append(f"false alarms: {sum(r['any_alert'] for r in others)}/{len(others)} clips of other classes")
    latencies = [row["latency_s"] for row in rows if row["latency_s"] != ""]
    summary.append("latency from the start of the event: " + percentiles(latencies))
    if latencies:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(latencies, bins=np.arange(0, max(latencies) + 0.5, 0.25), color="#6366f1")
        ax.set_xlabel("Alert time minus start of the event (s)")
        ax.set_ylabel("Clips")
        fig.tight_layout()
        fig.savefig(args.out_dir / f"{name}_latency.png", dpi=200)
    return summary


def run_session(args, heard, name):
    """Listen while the user types marks, then pair each mark with the first free alert of its window"""
    marks = []
    def read_marks():
        for line in sys.stdin:
            marks.append({"at": time.time(), "mark": line.strip()})
            print(f"  mark saved: {line.strip()}")
    threading.Thread(target=read_marks, daemon=True).start()
    print(f"Listening for {args.minutes} min. Type a word and press Enter when something happens; Ctrl+C ends early.")
    started_at = time.time()
    try:
        while time.time() - started_at < args.minutes * 60:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("Session ended early")
    hours = (time.time() - started_at) / 3600

    alerts = list(heard["alerts"])
    clock = lambda moment: time.strftime("%H:%M:%S", time.localtime(moment))
    mark_rows = []
    for mark in marks:
        free = [alert for alert in alerts
                if "mark" not in alert and -MATCH_BEFORE_S <= alert["at"] - mark["at"] <= MATCH_AFTER_S]
        if free:
            free[0]["mark"] = mark["mark"]
        mark_rows.append({"time": clock(mark["at"]), "mark": mark["mark"], "alert": free[0]["event"] if free else "",
                          "latency_s": round(free[0]["at"] - mark["at"], 2) if free else ""})
    write_csv(args.out_dir / f"{name}_alerts.csv",
              [{"time": clock(a["at"]), "event": a["event"], "confidence": a["confidence"], "mark": a.get("mark", "")}
               for a in alerts])
    write_csv(args.out_dir / f"{name}_marks.csv", mark_rows)

    latencies = [row["latency_s"] for row in mark_rows if row["latency_s"] != ""]
    false_alarms = sum("mark" not in alert for alert in alerts)
    return [f"session: {hours * 60:.1f} min, {len(alerts)} alerts, {len(marks)} marks",
            f"false alarms (alerts without a mark): {false_alarms}, {false_alarms / hours:.1f} per hour",
            f"marks followed by an alert: {len(latencies)}/{len(marks)}",
            "approximate latency from the mark: " + percentiles(latencies)]


def main():
    args = parse_args()
    if args.output_device and args.output_device.isdigit():
        args.output_device = int(args.output_device)
    if args.mode == "loopback":
        try:
            sd.check_output_settings(device=args.output_device, samplerate=SAMPLE_RATE, channels=1)
        except (ValueError, sd.PortAudioError) as error:
            sys.exit(f"The speaker cannot play the clips ({error}); list them with python -m sounddevice")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    events = set(ALERT_EVENTS) if args.events == "default" else set(PATTERNS)
    name = f"{args.mode}_{time.strftime('%Y%m%d_%H%M')}"

    heard = {"alerts": [], "levels": [], "bands": [], "frames": 0}
    def on_message(message):
        if message["type"] == "alert":
            heard["alerts"].append({**message, "at": time.time()})
        elif message["type"] == "frame":
            heard["frames"] += 1
            heard["levels"].append(message["level_db"])
            heard["bands"].append(float(np.mean(np.array(message["spectrogram"])[:, BAND])))

    detector = Detector(on_message=on_message)
    detector.classes, detector.predict = load_model(args.model_file)
    detector.events, detector.threshold = events, args.threshold
    try:
        detector.start_mic()
    except sd.PortAudioError as error:
        sys.exit(f"The microphone cannot be opened ({error})")
    time.sleep(STARTUP_S + 2)
    if heard["frames"] == 0:
        detector.stop_mic()
        sys.exit("The microphone is open but no audio arrives: check the input device and its permissions")
    try:
        summary = run_loopback(args, events, heard, name) if args.mode == "loopback" else run_session(args, heard, name)
    finally:
        detector.stop_mic()

    info = [f"model_file: {args.model_file}", f"events: {', '.join(sorted(events))}", f"threshold: {args.threshold}",
            f"date: {time.strftime('%Y-%m-%d %H:%M')}"] + summary
    (args.out_dir / f"{name}_summary.txt").write_text("\n".join(info) + "\n", encoding="utf-8")
    print("\n".join(info))


if __name__ == "__main__":
    main()