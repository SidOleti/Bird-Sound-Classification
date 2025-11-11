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

''' mermaid
flowchart TD
    A[Audio Recordings<br>(Xeno-Canto API)] --> B[Preprocessing<br>FFmpeg + Librosa]
    B --> C[Feature Extraction<br>PCEN Mel-Spectrograms]
    C --> D1[ResNet-18 CNN<br>(Deep Learning)]
    C --> D2[Linear-SVM + PCA<br>(Classical ML)]
    D1 --> E[Model Evaluation<br>F1-Score, Top-3 Accuracy]
    D2 --> E
    E --> F[Interactive Web App<br>Gradio Interface]
'''

