"""Pass every clip of a split through the detector loop and save, for each window, the probabilities and the level.
Also saves the prediction of the loudest 2 s of each clip and the start of the event.
No audio is saved and no alert is raised: analyze_windows.py applies the rule later.
Run from the repo root: python src/predict_windows.py --split val
"""
import argparse
import csv
from pathlib import Path

import librosa
import numpy as np

from detector import HOP_LENGTH, MANIFEST, MIN_LEVEL_DB, Detector, load_model
from make_logmel import SAMPLE_RATE, loudest_segment

ONSET_FRAME = SAMPLE_RATE // 20


def parse_args():
    """Read the model file, the split and the output folder from the command line"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-file", type=Path, default=Path("results_v2/models/cnn14_waveform_v2_seed666.pt"))
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("results/windows"))
    parser.add_argument("--max-clips", type=int, default=None, help="only the first clips, for a quick check")
    return parser.parse_args()


def event_start(waveform):
    """Time in s of the first 50 ms frame with a level of at least MIN_LEVEL_DB, or None if the clip is quieter"""
    for start in range(0, len(waveform) - ONSET_FRAME + 1, ONSET_FRAME):
        frame = waveform[start:start + ONSET_FRAME]
        if 10 * np.log10(np.mean(frame ** 2) + 1e-10) >= MIN_LEVEL_DB:
            return start / SAMPLE_RATE
    return None


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with open(MANIFEST, newline="", encoding="utf-8") as f:
        clips = [row for row in csv.DictReader(f) if row["split"] == args.split]
    clips.sort(key=lambda clip: clip["clip_id"])
    if args.max_clips:
        clips = clips[:args.max_clips]

    detector = Detector(on_message=lambda message: None)
    detector.classes, detector.predict = load_model(args.model_file)
    classes = detector.classes

    received = []
    detector.decide = lambda probabilities, level_db: received.append((probabilities.copy(), level_db))

    window_rows, clip_rows = [], []
    for number, clip in enumerate(clips, start=1):
        waveform, _ = librosa.load(clip["path"], sr=SAMPLE_RATE)

        detector.reset()
        received.clear()
        silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
        audio = np.concatenate([silence, waveform, silence])
        for start in range(0, len(audio) - HOP_LENGTH + 1, HOP_LENGTH):
            detector.process_block(audio[start:start + HOP_LENGTH])
        for window, (probabilities, level_db) in enumerate(received):
            window_rows.append({"clip_id": clip["clip_id"], "class": clip["class"], "window": window,
                                "end_s": (window + 1) * HOP_LENGTH / SAMPLE_RATE, "level_db": round(level_db, 2),
                                **{cls: round(float(p), 5) for cls, p in zip(classes, probabilities)}})

        segment, offset_s = loudest_segment(waveform)
        probabilities = detector.predict(segment)
        start_s = event_start(waveform)
        clip_rows.append({"clip_id": clip["clip_id"], "class": clip["class"], "source": clip["source"],
                          "duration_s": round(len(waveform) / SAMPLE_RATE, 3),
                          "event_start_s": "" if start_s is None else round(1.0 + start_s, 3),
                          "loudest_offset_s": round(offset_s, 3),
                          **{cls: round(float(p), 5) for cls, p in zip(classes, probabilities)}})
        if number % 50 == 0:
            print(f"{number} of {len(clips)} clips")

    name = f"{args.model_file.stem}_{args.split}"
    for rows, suffix in [(window_rows, "windows"), (clip_rows, "clips")]:
        with open(args.out_dir / f"{name}_{suffix}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    accuracy = np.mean([max(classes, key=lambda cls: row[cls]) == row["class"] for row in clip_rows])
    print(f"{len(clip_rows)} clips, {len(window_rows)} windows. Accuracy of the loudest segment: {accuracy:.3f}")
    print(f"Saved {name}_windows.csv and {name}_clips.csv in {args.out_dir}")


if __name__ == "__main__":
    main()