# Design and implementation of a spectrogram-based automatic acoustic event detection system for assistive applications

Final degree project (UOC, Applied Data Science). It detects home sounds from log-Mel spectrograms and alerts with a vibration pattern.

**Classes (17):** 4 alert classes (alarm, siren, glass breaking, door knock or bell), 3 that can be turned on (door slam, crying, scream or shout) and 10 home sounds that never alert (speech, music, pets...).

## Setup

Python 3.11. This installs PyTorch for CPU. On Linux the microphone needs PortAudio (`sudo apt install libportaudio2`).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-cpu.txt
```

## Data

The audio is not in the repo. Download it into *data/raw/*. Each dataset keeps its own license.

- ESC-50: https://github.com/karolpiczak/ESC-50 -> *data/raw/ESC-50-master/*
- FSD50K: https://zenodo.org/records/4060432 -> *data/raw/FSD50K/* (`FSD50K.ground_truth`, `FSD50K.metadata`, `FSD50K.dev_audio`, `FSD50K.eval_audio`)

## Run

All commands run from the repo root.

**1. Build the dataset.** Choose the clips and split them into train, validation and test. v1 (5 classes) was used to compare representations; v2 (17 classes) is the final one.

```bash
python src/build_dataset_v1.py
python src/build_dataset_v2.py
```

**2. Compute the inputs of the models**, all from the same 2 s of each clip, in *data/processed/*: log-Mel, CQT, Cnn14 embeddings and waveforms.

- `--manifest`: clips and splits (default: *data/splits/manifest_v1.csv*)
- `--n-fft`: make_logmel.py only, window of 512, 1024 or 2048 samples (default: 1024)

```bash
python src/make_logmel.py --manifest data/splits/manifest_v2.csv
python src/make_cqt.py --manifest data/splits/manifest_v2.csv
python src/extract_panns.py --manifest data/splits/manifest_v2.csv
python src/make_waveforms.py --manifest data/splits/manifest_v2.csv
```

**3. Train.** Keeps the epoch with the best validation F1, saves the model in *models/* and logs the run in MLflow. To train all models with 3 seeds on a GPU, use the Colab notebook (below).

- `--model`: cnn (log-Mel), linear (Cnn14 embeddings), cnn14 or mobilenetv1 (fine-tuning on waveforms) (default: cnn)
- `--manifest`, `--features`: clips and input file (default: the v1 files)
- `--seed` (default: 666), `--learning-rate` (default: 1e-3; 1e-4 for fine-tuning), `--batch-size` (default: 32)

```bash
python src/train.py --model cnn --manifest data/splits/manifest_v2.csv --features data/processed/logmel_win1024_v2.npz
python src/train.py --model linear --manifest data/splits/manifest_v2.csv --features data/processed/panns_cnn14_v2.npz
python src/train.py --model mobilenetv1 --manifest data/splits/manifest_v2.csv --features data/processed/waveform_v2.npz --learning-rate 1e-4 --batch-size 16
python src/train.py --model cnn14 --manifest data/splits/manifest_v2.csv --features data/processed/waveform_v2.npz --learning-rate 1e-4 --batch-size 16
```

**4. Evaluate on test.** Only for the chosen model. It stops if that model file is already evaluated, so test is used once. Use the same `--model`, `--manifest` and `--features` as in training.

```bash
export MLFLOW_TRACKING_URI=sqlite:///results_v2/mlflow.db
python src/evaluate.py --model cnn14 --model-file results_v2/models/cnn14_waveform_v2_seed666.pt --manifest data/splits/manifest_v2.csv --features data/processed/waveform_v2.npz
```

## Train on Google Colab (GPU)

`notebooks/train_colab.ipynb` trains the 4 models of v2 with seeds 123, 333 and 666 on a free T4 GPU.

1. Upload `logmel_win1024_v2.npz`, `panns_cnn14_v2.npz` and `waveform_v2.npz` to *MyDrive/tfg/processed/*.
2. Open the notebook in Colab, choose *Runtime → Change runtime type → T4 GPU* and *Run all*. If Colab disconnects, run it again: finished runs are skipped.
3. Download *MyDrive/tfg/results_v2/* to `results_v2/` and fix the paths that MLflow saved in Colab:

```bash
(cd results_v2 && python ../src/relocate_mlflow.py)
```

## See the runs

Local runs are in `mlflow.db`; the Colab runs and the test evaluation, in `results_v2/mlflow.db`.

```bash
mlflow ui --backend-store-uri sqlite:///results_v2/mlflow.db
```

Then open http://127.0.0.1:5000.

## Check the model in the detector

All results go to *results/* (not versioned).

**Processing time.** Time to process each 0.5 s block on the CPU, with real test clips. Saves a CSV, a histogram and the CPU and threads used in *results/latency/*.

- `--model-file` (default: the final CNN14), `--n` measured blocks (default: 200)

```bash
python src/measure_latency.py
```

**Detector windows.** Plays each clip of a split through the detector, as in the app, and compares it with the loudest 2 s used in training: recall of each alert class, false alarms, threshold curve and time to the alert, in *results/windows/*. Choose the threshold with val; use test only to report.

- `--split`: val or test; `--events`: default (4 alert classes) or all (7); `--threshold` (default: 0.6)

```bash
python src/predict_windows.py --split val
python src/analyze_windows.py --split val --events default
```

**Report.** Tables and figures from the saved results, without running a model: test results of each seed (mean and standard deviation), class distribution, log-Mel and CQT of one clip, confusion matrix and reliability diagram, in *results/report/*.

```bash
MLFLOW_TRACKING_URI=sqlite:///results_v2/mlflow.db python src/report.py
```

**Real microphone.** Saves alerts and marks, never audio, in *results/live/*. `loopback` plays test clips through the speaker: detection rate and time to the alert. `session` listens while you type a word and press Enter when something happens: false alarms per hour and time from your mark.

- `--mode`: loopback or session; `--events`: default or all; `--minutes` (session, default: 30); `--output-device` (loopback)

```bash
python src/live_test.py --mode loopback
python src/live_test.py --mode session --minutes 30
```

## App (MVP)

Runs the detector and the page http://localhost:8000. On a phone in the same Wi-Fi, `http://<computer's IP>:8000/?view=band` works as the wristband. Only the page opened on the computer itself (localhost) can start the microphone or change the settings; other devices only receive the alerts. The page lists the v2 models in *models/* and *results_v2/models/*; the user chooses the events and the vibration pattern of each one (kept until the server stops).

- `--models-dir`: another folder with .pt files, can be repeated

```bash
python src/app.py
```

The server has no password: use it only on a network you trust.

## Docs and license

Design decisions: `docs/decisions.md`. Code under the MIT License (`LICENSE`). `src/panns_models.py` is adapted from [audioset_tagging_cnn](https://github.com/qiuqiangkong/audioset_tagging_cnn) (MIT); datasets and third-party code keep their licenses (`THIRD_PARTY_LICENSES.md`).
