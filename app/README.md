# 🐦 Bird-Song Classifier — Gradio App

This is a **web-based interface** for classifying bird species from uploaded or recorded audio clips.  
It uses a **ResNet-18 CNN** trained on Mel-spectrogram features derived from Xeno-Canto bird recordings.

---

## 🚀 Features
- Upload or record bird calls directly in the browser  
- Classify using either a **ResNet-18 CNN** or **Linear SVM**  
- View the **top-3 predicted species** with raw confidence scores  
- Works fully offline once dependencies are installed  

---

## ⚙️ Installation

###  Clone this repository
git clone https://github.com/<your-username>/birdsound-classifier.git
cd birdsound-classifier/app /bash

## 🎧 Using the Interface

- Upload or Record a Bird Call
- Click "Upload or record bird song"
- You can choose a .wav, .mp3, or .ogg file or record directly using your microphone
- Click Submit
- Wait a few seconds for inference
- View Results
- The top 3 predicted species will appear
- Each label corresponds to the species name from your dataset.
- Use Clear to upload a new file and repeat the process.
