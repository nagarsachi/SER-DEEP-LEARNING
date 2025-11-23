# Speech Emotion Recognition (Deep Learning)

This project implements a speech emotion recognition (SER) system using deep learning (PyTorch).
It is designed as a final-year project template.

## 1. Setup

```bash
# (optional) create virtual environment
python -m venv venv
venv\Scripts\activate  # on Windows

# install dependencies
pip install -r requirements.txt
```

## 2. Dataset (RAVDESS)

1. Download the **RAVDESS** audio-only dataset ("Audio_Speech_Actors_01-24") from the official source.
2. Extract it, for example to:

```text
c:/Users/ajayk/Downloads/speech-emotion-recognition/data/RAVDESS
```

The folder should contain actor subfolders with `.wav` files.

## 3. Training

```bash
python src/train.py --data-dir data/RAVDESS --batch-size 32 --epochs 30
```

This will:

- Load RAVDESS audio files.
- Extract log-Mel spectrogram features.
- Train a CNN model to classify emotions.
- Save the best model to `models/best_model.pth`.

## 4. Inference (Predict Emotion for One File)

```bash
python src/infer.py --model-checkpoint models/best_model.pth --audio-file path/to/your_file.wav
```

This will print the predicted emotion label.

You can adapt this code to other datasets by changing the preprocessing logic.
