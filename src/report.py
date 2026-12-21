"""Tables and figures for the report, made from results that are already saved. No model is run here.
- test_seeds.csv: test results of each seed of the final model and their mean and standard deviation (MLflow)
- class_distribution.png: clips of each class by split and by source dataset (manifest)
- logmel_vs_cqt.png: log-Mel (window of 1024) and CQT of the same training clip, as make_logmel.py and make_cqt.py
- confusion_test_normalized.png: confusion matrix on test normalized by rows (results/windows of predict_windows.py)
- reliability_test.png: reliability diagram and expected calibration error (ECE) on test
Run from the repo root: MLFLOW_TRACKING_URI=sqlite:///results_v2/mlflow.db python src/report.py
"""
import argparse
import csv
import os
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import mlflow
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

from make_cqt import CQT, cqt
from make_logmel import MEL, SAMPLE_RATE, logmel, loudest_segment
from train import ACTIVABLE_CLASSES, ALERT_CLASSES

MANIFEST = Path("data/splits/manifest_v2.csv")
TEST_METRICS = ["test_accuracy", "test_f1_macro", "test_alert_f1", "test_alert_false_alarms",
                "test_selectable_f1", "test_selectable_false_alarms"]
CLIP_COLUMNS = {"clip_id", "class", "source", "duration_s", "event_start_s", "loudest_offset_s"}


def parse_args():
    """Read the model, the example class and the folders from the command line"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-file", type=Path, default=Path("results_v2/models/cnn14_waveform_v2_seed666.pt"))
    parser.add_argument("--seeds-prefix", default="cnn14_waveform_v2_seed", help="model files of the test seeds table")
    parser.add_argument("--example-class", default="siren", help="class of the clip of the spectrogram figure")
    parser.add_argument("--example-clip", default=None, help="clip_id of that figure (default: first training clip)")
    parser.add_argument("--windows-dir", type=Path, default=Path("results/windows"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/report"))
    return parser.parse_args()


def test_seeds_table(prefix, out_dir):
    """Test metrics of each seed in the final_evaluation experiment, with mean and sample standard deviation"""
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    runs = mlflow.search_runs(experiment_names=["final_evaluation"], order_by=["start_time ASC"])
    if runs.empty:
        print("No final_evaluation runs found: is MLFLOW_TRACKING_URI pointing to results_v2/mlflow.db?")
        return
    runs = runs[runs["params.model_file"].str.startswith(prefix)]
    for model_file in runs["params.model_file"][runs["params.model_file"].duplicated()].unique():
        print(f"Warning: {model_file} was evaluated more than once, the last run is used")
    runs = runs.drop_duplicates("params.model_file", keep="last").sort_values("params.model_file")
    table = runs.set_index("params.model_file")[[f"metrics.{metric}" for metric in TEST_METRICS]]
    table.columns = TEST_METRICS
    # (n - 1) as in the validation results
    seeds = table.copy()
    table.loc["mean"] = seeds.mean()
    table.loc["std"] = seeds.std(ddof=1)
    table.round(4).to_csv(out_dir / "test_seeds.csv")
    print(table.round(3).to_string(), "\n")


def class_distribution(rows, classes, out_dir):
    """Stacked bars of the clips of each class"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharey=True)
    for ax, column, values in [(axes[0], "split", ["train", "val", "test"]), (axes[1], "source", ["ESC-50", "FSD50K"])]:
        left = np.zeros(len(classes))
        for value in values:
            counts = np.array([sum(row["class"] == cls and row[column] == value for row in rows) for cls in classes])
            ax.barh(classes, counts, left=left, label=value)
            left += counts
        ax.set_xlabel("Clips")
        ax.set_title(f"By {column}")
        ax.legend()
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(out_dir / "class_distribution.png", dpi=200)
    plt.close(fig)


def logmel_vs_cqt(rows, example_class, example_clip, out_dir):
    """Log-Mel and CQT of the loudest 2 s of one training clip, with the settings used to train"""
    candidates = sorted((row for row in rows if row["class"] == example_class and row["split"] == "train"),
                        key=lambda row: row["clip_id"])
    clip = next(row for row in candidates if example_clip in (None, row["clip_id"]))
    waveform, _ = librosa.load(clip["path"], sr=SAMPLE_RATE)
    segment, _ = loudest_segment(waveform)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    image = librosa.display.specshow(logmel(segment, 1024), sr=SAMPLE_RATE, hop_length=MEL["hop_length"],
                                     x_axis="time", y_axis="mel", fmin=MEL["fmin"], fmax=MEL["fmax"], ax=axes[0])
    fig.colorbar(image, ax=axes[0], format="%+.0f dB")
    axes[0].set_title(f"Log-Mel, window of 1024 ({example_class}, clip {clip['clip_id']})", fontsize=10)
    image = librosa.display.specshow(cqt(segment), sr=SAMPLE_RATE, hop_length=CQT["hop_length"], x_axis="time",
                                     y_axis="cqt_hz", fmin=CQT["fmin"], bins_per_octave=CQT["bins_per_octave"], ax=axes[1])
    fig.colorbar(image, ax=axes[1], format="%+.0f dB")
    axes[1].set_title(f"CQT ({example_class}, clip {clip['clip_id']})", fontsize=10)
    for ax in axes:
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz)")
    fig.tight_layout()
    fig.savefig(out_dir / "logmel_vs_cqt.png", dpi=200)
    plt.close(fig)


def test_predictions(windows_dir, model_file):
    """True class, predicted class and confidence of the loudest segment of each test clip"""
    path = windows_dir / f"{model_file.stem}_test_clips.csv"
    with open(path, newline="", encoding="utf-8") as f:
        clips = list(csv.DictReader(f))
    classes = [column for column in clips[0] if column not in CLIP_COLUMNS]
    probabilities = np.array([[float(clip[cls]) for cls in classes] for clip in clips])
    y_true = np.array([classes.index(clip["class"]) for clip in clips])
    return classes, y_true, probabilities.argmax(axis=1), probabilities.max(axis=1)


def confusion_normalized(classes, y_true, y_pred, out_dir):
    """Confusion matrix on test, each row divided by the clips of its class"""
    fig, ax = plt.subplots(figsize=(9, 8))
    display = ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=classes, normalize="true",
                                                      values_format=".2f", xticks_rotation="vertical", colorbar=False,
                                                      text_kw={"fontsize": 8}, ax=ax)
    for text in display.text_.ravel():
        if text.get_text() == "0.00":
            text.set_text("")
    ax.set_title("Test, normalized by rows")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_test_normalized.png", dpi=200)
    plt.close(fig)


def reliability(y_true, y_pred, confidence, out_dir, n_bins=10):
    """Accuracy against confidence in 10 equal bins, and ECE"""
    correct = y_pred == y_true
    edges = np.linspace(0, 1, n_bins + 1)
    # Bin of each clip
    bins = np.minimum(np.digitize(confidence, edges) - 1, n_bins - 1)
    centers, accuracies, counts, ece = [], [], [], 0.0
    for b in range(n_bins):
        in_bin = bins == b
        if in_bin.any():
            centers.append((edges[b] + edges[b + 1]) / 2)
            accuracies.append(correct[in_bin].mean())
            counts.append(in_bin.sum())
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.bar(centers, accuracies, width=1 / n_bins, edgecolor="black", color="#6366f1", label="Accuracy of the bin")
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", label="Perfect calibration")
    for x, y, n in zip(centers, accuracies, counts):
        ax.text(x, y + 0.02, str(n), ha="center", fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Confidence (highest probability)")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Test, ECE = {ece:.3f} (number of clips above each bar)", fontsize=10)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "reliability_test.png", dpi=200)
    plt.close(fig)
    return ece


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    present = {row["class"] for row in rows}
    classes = (sorted(ALERT_CLASSES & present) + sorted(ACTIVABLE_CLASSES & present)
               + sorted(present - ALERT_CLASSES - ACTIVABLE_CLASSES))

    test_seeds_table(args.seeds_prefix, args.out_dir)
    class_distribution(rows, classes, args.out_dir)
    logmel_vs_cqt(rows, args.example_class, args.example_clip, args.out_dir)
    model_classes, y_true, y_pred, confidence = test_predictions(args.windows_dir, args.model_file)
    print(f"Test accuracy of the loudest segment: {np.mean(y_true == y_pred):.3f}")
    confusion_normalized(model_classes, y_true, y_pred, args.out_dir)
    ece = reliability(y_true, y_pred, confidence, args.out_dir)
    print(f"ECE on test: {ece:.3f}")
    print(f"Saved in {args.out_dir}")


if __name__ == "__main__":
    main()