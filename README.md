# 🎭 Complete Deepfake Suite (Mini Project)

**An all-in-one, offline Deepfake Studio with GUI**  
Face Swap • Video Face Swap • Zero-Shot Voice Cloning • Talking Head Deepfake

---

## 📌 Overview

Generative AI deepfake tools today are often **fragmented**, **API-dependent**, or **require heavy coding knowledge**.  
This project solves that problem by providing a **single, unified desktop application** that performs multiple deepfake tasks **completely offline**, ensuring **privacy, performance, and usability**.

The application integrates **computer vision**, **audio synthesis**, and **lip-sync GAN pipelines** into a simple **Tabbed GUI architecture**.

---

## 🎯 Problem Statement

- Existing deepfake tools are scattered across multiple frameworks
- Many tools require internet access or paid APIs
- Dependency conflicts and setup complexity discourage beginners
- Lack of a unified GUI for vision + audio deepfake workflows

---

## ✅ Project Objectives

- Build an **offline, all-in-one Deepfake Suite**
- Integrate **image, video, and audio deepfake pipelines**
- Provide a **user-friendly GUI (no coding required)**
- Ensure **GPU-accelerated performance**
- Maintain **modular, extensible architecture**

---

## 🚀 Features

### 🔹 Feature 1: Neural Image Face Swap
- Swaps a target face into a source image
- Uses facial landmark detection (68 points)
- Preserves facial identity and expressions

**Model:** `InsightFace (inswapper_128.onnx)`  
**Tech:** OpenCV, ONNX Runtime (GPU)

---

### 🔹 Feature 2: Video Face Swap
- Performs face swapping on every video frame
- Automatically extracts frames using FFmpeg
- Re-encodes video and merges original audio
- Uses multi-threading to avoid GUI freezing

**Pipeline:**  
`Video → Frames → Face Swap → Video + Audio`

---

### 🔹 Feature 3: Zero-Shot Voice Cloning
- Generates speech mimicking a reference voice
- Requires only **5 seconds of audio**
- No model training required (zero-shot)

**Model:** Coqui TTS (`YourTTS / VITS`)  
**Output:** High-quality `.wav` audio

---

### 🔹 Feature 4: Deepfake Talking-Head Video
- Syncs any face image with any speech audio
- Produces realistic lip-sync even for fast speech
- Legacy model updated to support modern frameworks

**Model:** Wav2Lip GAN (Official)  
**Framework:** Updated to PyTorch 2.0

---

## 🧠 System Architecture

- Modular AI pipelines (Vision + Audio + Sync)
- Tab-based GUI design
- Background threading for heavy models
- GPU-accelerated inference (CUDA)

---

## 🛠 Tech Stack

### Core
- **Python 3.10**
- **CustomTkinter** (GUI)

### AI / ML
- **PyTorch (CUDA)**
- **ONNX Runtime**
- **TensorFlow (Legacy)**

### Media Processing
- FFmpeg  
- OpenCV  
- Librosa  
- MoviePy  

### Hardware
- Optimized for **NVIDIA RTX GPUs**

---

## ⚠️ Implementation Challenges & Solutions

| Challenge | Solution |
|--------|---------|
| Conflicting `numpy` versions | Pinned `numpy==1.23.5` |
| GUI freezing during inference | Used isolated threads & subprocesses |
| Audio driver issues (`soundfile`) | Switched to `librosa` |
| API failures (401/403) | Eliminated APIs, ensured offline execution |
| Legacy Wav2Lip code | Refactored for PyTorch 2.0 |

---

## 📦 Installation & Setup

```bash
git clone https://github.com/your-username/complete-deepfake-suite.git
cd complete-deepfake-suite
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
