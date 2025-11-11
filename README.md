# 🐦 Bird Species Classification Using Bioacoustic Audio Signals

This repository contains an end-to-end system for **automated bird species identification** from audio recordings.  
It implements both a **deep learning model (ResNet-18)** and a **classical machine learning baseline (Linear-SVM)** to classify Indian bird species using **bioacoustic signals**.

---

## 📘 Overview

Manual bird call identification is slow, subjective, and not scalable for large datasets.  
This project leverages **machine learning and deep learning** to automate the process — enabling ecological monitoring, conservation research, and biodiversity studies at scale.

The system:
- Downloads Indian bird recordings from [**Xeno-Canto**](https://xeno-canto.org)
- Preprocesses and converts them into **PCEN Mel-spectrograms**
- Trains two models (ResNet-18 and Linear-SVM)
- Compares their accuracy and efficiency
- Provides a **Gradio web app** for real-time classification

---

## ⚙️ System Architecture

Data Acquisition:
- Collected from Xeno-Canto using its public API.
- Filtered for Type: Song, Quality: A, Region: India.

Preprocessing:
- Converted MP3 → 32 kHz mono WAV using FFmpeg.
- Split each file into 5-second overlapping windows (stride = 2.5 s).

Feature Extraction:
- Computed PCEN Mel-spectrograms (n_mels=128), robust to noise and loudness variation.
- Saved in compressed .npz shards for training.

Model Training:
- ResNet-18 CNN: fine-tuned for spectrogram classification with SpecAugment.
- Linear-SVM: used PCA-reduced (128-dim) flattened features.

Evaluation Metrics:
- Macro F1-Score: overall accuracy across all classes.
- Top-3 Accuracy: probability of true label being in top-3 predictions.

## 🧰 Tools and Libraries
Audio Processing:	
- Librosa
- SoundFile
- FFmpeg

ML/DL Frameworks:
- PyTorch
- TorchVision
- scikit-learn

Data Handling:
- NumPy
- Pandas

Visualization:
- Matplotlib
- Seaborn

Interface:
- Gradio

Utility:
- tqdm
- requests

## 🐦 Dataset Attribution

Recordings sourced from Xeno-Canto,
licensed under CC-BY-NC 4.0.

This project was conducted for research and educational purposes.

