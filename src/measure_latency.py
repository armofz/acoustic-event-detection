"""Measure on the CPU how long the detector takes to process one 0.5 s block.
Run from the repo root: python src/measure_latency.py --model-file results_v2/models/cnn14_waveform_v2_seed666.pt
"""
import argparse
import csv
import os
import platform
import random
import time
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import torch

from detector import HOP_LENGTH, Detector, load_model
from make_logmel import SAMPLE_RATE


def parse_args():
    """Read the model file, the number of measurements and the output folder from the command line"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-file", type=Path, default=Path("results_v2/models/cnn14_waveform_v2_seed666.pt"))
    parser.add_argument("--n", type=int, default=200, help="number of measured blocks")
    parser.add_argument("--warmup", type=int, default=10, help="blocks processed before measuring")
    parser.add_argument("--seed", type=int, default=0, help="seed to choose the test clips")
    parser.add_argument("--out-dir", type=Path, default=Path("results/latency"))
    return parser.parse_args()


def cpu_name():
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    detector = Detector(on_message=lambda message: None)
    detector.classes, detector.predict = load_model(args.model_file)
    detector.model_name = str(args.model_file)
    predict = detector.predict
    predict_ms = []
    def timed_predict(window):
        start = time.perf_counter()
        probabilities = predict(window)
        predict_ms.append((time.perf_counter() - start) * 1000)
        return probabilities
    detector.predict = timed_predict

    clips = [clip for class_clips in detector.clips.values() for clip in class_clips]
    clips.sort(key=lambda clip: clip["clip_id"])
    random.Random(args.seed).shuffle(clips)

    rows = []
    n_blocks = 0
    for clip in clips:
        if len(rows) >= args.n:
            break
        detector.reset()
        waveform, _ = librosa.load(clip["path"], sr=SAMPLE_RATE)
        silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
        audio = np.concatenate([silence, waveform, silence])
        for block_number, start in enumerate(range(0, len(audio) - HOP_LENGTH + 1, HOP_LENGTH)):
            block = audio[start:start + HOP_LENGTH]
            start_time = time.perf_counter()
            detector.process_block(block)
            total_ms = (time.perf_counter() - start_time) * 1000
            n_blocks += 1
            if n_blocks <= args.warmup:
                continue
            rows.append({"measurement": len(rows) + 1, "clip_id": clip["clip_id"], "class": clip["class"],
                         "block": block_number, "total_ms": round(total_ms, 3),
                         "predict_ms": round(predict_ms[-1], 3), "other_ms": round(total_ms - predict_ms[-1], 3)})
            if len(rows) >= args.n:
                break

    name = f"latency_{args.model_file.stem}"
    with open(args.out_dir / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    total = np.array([row["total_ms"] for row in rows])
    summary = {}
    for column in ["total_ms", "predict_ms", "other_ms"]:
        values = np.array([row[column] for row in rows])
        summary[column] = {"p50": np.percentile(values, 50), "p95": np.percentile(values, 95),
                           "p99": np.percentile(values, 99), "max": values.max()}

    # Computer and settings used, so the result can be compared with other computers
    info = [f"model_file: {args.model_file}", f"cpu: {cpu_name()}", f"logical_cores: {os.cpu_count()}",
            f"torch_threads: {torch.get_num_threads()}", f"torch_version: {torch.__version__}", 
            f"python_version: {platform.python_version()}", 
            f"measurements: {len(rows)} (warm-up: {args.warmup} blocks, seed: {args.seed})",
            f"date: {time.strftime('%Y-%m-%d %H:%M')}"]
    for column, values in summary.items():
        info.append(f"{column}: " + "  ".join(f"{key} {value:.1f}" for key, value in values.items()))
    (args.out_dir / f"{name}_info.txt").write_text("\n".join(info) + "\n", encoding="utf-8")
    print("\n".join(info))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(total, bins=30, color="#b8b9fc")
    for key, style in [("p50", "-"), ("p95", "--"), ("p99", ":")]:
        value = summary["total_ms"][key]
        ax.axvline(value, color="black", linestyle=style, label=f"{key} = {value:.1f} ms")
    ax.set_xlabel("Time to process a 0.5 s block (ms)")
    ax.set_ylabel("Blocks")
    ax.set_title(f"{args.model_file.stem} on {cpu_name()}, {torch.get_num_threads()} torch threads", fontsize=9)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out_dir / f"{name}.png", dpi=200)
    print(f"Saved {name}.csv, {name}_info.txt and {name}.png in {args.out_dir}")


if __name__ == "__main__":
    main()