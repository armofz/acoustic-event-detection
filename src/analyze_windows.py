"""Simulate the detector alert rule on the windows saved by predict_windows.py and compare it with the loudest segment.
Saves in --dir the recall of each alert class, the false alarm rate, a threshold curve (0.30 to 0.95) and the latency.
Choose the threshold with --split val; use --split test only to report.
Run from the repo root: python src/analyze_windows.py --split val
"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from detector import ALERT_EVENTS, COOLDOWN_S, MIN_LEVEL_DB, PATTERNS

THRESHOLDS = np.round(np.linspace(0.30, 0.95, 14), 2)

def parse_args():
    """Read the model file, the split, the events and the threshold from the command line"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-file", type=Path, default=Path("results_v2/models/cnn14_waveform_v2_seed666.pt"))
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--events", choices=["default", "all"], default="default",
                        help="default: the 4 alert classes; all: also the 3 classes that can be activated")
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--dir", type=Path, default=Path("results/windows"))
    return parser.parse_args()


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def detector_alerts(windows, classes, events, threshold):
    """Alerts of one clip with the rule of Detector.decide"""
    alerts, candidate, last_alert = [], None, {}
    for row in windows:
        probabilities = [float(row[cls]) for cls in classes]
        event = classes[int(np.argmax(probabilities))]
        is_candidate = event in events and max(probabilities) >= threshold and float(row["level_db"]) >= MIN_LEVEL_DB
        end_s = float(row["end_s"])
        if is_candidate and candidate == event and end_s - last_alert.get(event, -COOLDOWN_S - 1) > COOLDOWN_S:
            alerts.append((event, end_s))
            last_alert[event] = end_s
        candidate = event if is_candidate else None
    return alerts


def loudest_alert(clip, classes, events, threshold):
    """Event that the loudest segment would alert, or None"""
    probabilities = [float(clip[cls]) for cls in classes]
    event = classes[int(np.argmax(probabilities))]
    return event if event in events and max(probabilities) >= threshold else None


def rates(clips, alerted, events):
    """Recall and "any alert" of each active event, and false alarm rate of the clips of the other classes"""
    result = {}
    for event in sorted(events):
        ids = [clip["clip_id"] for clip in clips if clip["class"] == event]
        result[f"recall_{event}"] = np.mean([event in alerted[i] for i in ids])
        result[f"any_alert_{event}"] = np.mean([len(alerted[i]) > 0 for i in ids])
    others = [clip["clip_id"] for clip in clips if clip["class"] not in events]
    result["false_alarms"] = np.mean([len(alerted[i]) > 0 for i in others])
    result["n_other_clips"] = len(others)
    return result


def main():
    args = parse_args()
    events = set(ALERT_EVENTS) if args.events == "default" else set(PATTERNS)
    name = f"{args.model_file.stem}_{args.split}"
    clips = read_csv(args.dir / f"{name}_clips.csv")
    windows_by_clip = {}
    for row in read_csv(args.dir / f"{name}_windows.csv"):
        windows_by_clip.setdefault(row["clip_id"], []).append(row)
    classes = [column for column in clips[0] if column not in
               {"clip_id", "class", "source", "duration_s", "event_start_s", "loudest_offset_s"}]
    suffix = f"{args.events}"

    alerts = {clip["clip_id"]: detector_alerts(windows_by_clip[clip["clip_id"]], classes, events, args.threshold)
              for clip in clips}
    detector_view = rates(clips, {i: {event for event, _ in a} for i, a in alerts.items()}, events)
    loudest = {clip["clip_id"]: loudest_alert(clip, classes, events, args.threshold) for clip in clips}
    loudest_view = rates(clips, {i: {e} if e else set() for i, e in loudest.items()}, events)
    with open(args.dir / f"{name}_summary_{suffix}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "detector", "loudest_segment"])
        for metric in detector_view:
            writer.writerow([metric, round(detector_view[metric], 3), round(loudest_view[metric], 3)])
    print(f"{args.split}, {len(events)} events, threshold {args.threshold}")
    print(f"{'metric':28s} {'detector':>9s} {'loudest':>9s}")
    for metric in detector_view:
        print(f"{metric:28s} {detector_view[metric]:9.3f} {loudest_view[metric]:9.3f}")

    curve = []
    for threshold in THRESHOLDS:
        alerted = {clip["clip_id"]: {event for event, _ in detector_alerts(windows_by_clip[clip["clip_id"]],
                                                                            classes, events, threshold)} for clip in clips}
        curve.append({"threshold": threshold, **{k: round(v, 3) for k, v in rates(clips, alerted, events).items()}})
    with open(args.dir / f"{name}_thresholds_{suffix}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=curve[0].keys())
        writer.writeheader()
        writer.writerows(curve)
        
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for event in sorted(events):
        ax.plot(THRESHOLDS, [row[f"recall_{event}"] for row in curve], marker="o", markersize=3, label=f"recall {event}")
    ax.plot(THRESHOLDS, [row["false_alarms"] for row in curve], color="black", linestyle="--", label="false alarm rate")
    ax.axvline(args.threshold, color="grey", linewidth=0.8)
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1)
    ax.set_title(f"Detector view, {args.split}, {len(events)} events", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.dir / f"{name}_thresholds_{suffix}.png", dpi=200)

    latency_rows = []
    for clip in clips:
        right = [end_s for event, end_s in alerts[clip["clip_id"]] if event == clip["class"]]
        if right and clip["event_start_s"]:
            latency_rows.append({"clip_id": clip["clip_id"], "class": clip["class"],
                                 "latency_s": round(right[0] - float(clip["event_start_s"]), 3)})
    with open(args.dir / f"{name}_latency_{suffix}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["clip_id", "class", "latency_s"])
        writer.writeheader()
        writer.writerows(latency_rows)
    latencies = np.array([row["latency_s"] for row in latency_rows])
    print(f"\nAlgorithmic latency ({len(latencies)} detected clips): p50 {np.percentile(latencies, 50):.2f} s  "
          f"p95 {np.percentile(latencies, 95):.2f} s  max {latencies.max():.2f} s")
    for event in sorted(events):
        values = [row["latency_s"] for row in latency_rows if row["class"] == event]
        if values:
            print(f"  {event:16s} n {len(values):3d}  p50 {np.median(values):.2f} s  max {max(values):.2f} s")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(latencies, bins=np.arange(0, latencies.max() + 0.5, 0.25), color="#6366f1")
    ax.set_xlabel("End of the first window that alerts minus start of the event (s)")
    ax.set_ylabel("Clips")
    ax.set_title(f"Algorithmic latency, {args.split}, threshold {args.threshold}", fontsize=10)
    fig.tight_layout()
    fig.savefig(args.dir / f"{name}_latency_{suffix}.png", dpi=200)


if __name__ == "__main__":
    main()