# ♻️ Recyclable Material Classification Model

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18-orange?logo=tensorflow&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.1-black?logo=flask&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

**An AI-powered system that automatically classifies recyclable waste — Cold Drink Cans and Plastic Bottles — using a deep learning CNN model, paired with a modern web UI for real-time predictions.**

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Demo](#-demo)
- [Features](#-features)
- [Project Structure](#-project-structure)
- [Dataset](#-dataset)
- [Model Architecture](#-model-architecture)
- [Installation](#-installation)
- [Usage](#-usage)
  - [Web UI (Recommended)](#web-ui-recommended)
  - [Command Line Interface](#command-line-interface)
  - [GUI Mode](#gui-mode)
- [API Reference](#-api-reference)
- [Training](#-training)
- [Results](#-results)
- [Tech Stack](#-tech-stack)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🌍 Overview

This project implements a **binary image classifier** designed for a **Reverse Vending Machine (RVM)** system. Given an image of a waste item, the model predicts whether it is:

- 🥫 **Colddrink_Cans** — Aluminium / steel beverage cans
- ♻️ **Plastic_Bottles** — PET plastic bottles of any size

The system helps automate waste segregation, reducing human error and supporting sustainable recycling infrastructure.

---

## 🎬 Demo

Start the web server and open `http://localhost:5000`:

```bash
python app.py
```

The app provides:
- **Drag & drop** image upload
- **Real-time AI prediction** with confidence score
- **Per-class probability bars**
- **Eco-tips** per waste type
- **Eco points gamification** system

---

## ✨ Features

| Feature | Details |
|---|---|
| 🧠 **Deep Learning** | CNN trained on 900+ labelled images per class |
| 🌐 **Web Interface** | Modern glassmorphism UI — drag & drop, animated results |
| 💻 **CLI Support** | Headless inference from command line |
| 🖥️ **GUI Mode** | Optional Tkinter file-picker dialog |
| 📊 **Confidence Scores** | Per-class probability breakdown |
| ♻️ **Eco Tips** | Contextual recycling advice per predicted class |
| ⚡ **Fast Inference** | < 1 second per image on CPU |
| 🔌 **REST API** | `/predict` endpoint for integration |

---

## 📁 Project Structure

```
WasteMLmodel/
│
├── app.py                   # Flask web server + beautiful UI (recommended entry point)
├── frontend.py              # CLI / Tkinter frontend (legacy entry point)
├── potatoes.h5              # Trained Keras model weights
│
├── reverse_vending/         # Training dataset
│   ├── Colddrink_Cans/      # ~432 labelled images of cans
│   └── Plastic_Bottles/     # ~497 labelled images of bottles
│
├── Untitled.ipynb           # Training notebook (model development)
├── potato copy.ipynb        # Experimentation notebook
│
├── frontend_help.txt        # CLI help output reference
└── README.md                # This file
```

---

## 📦 Dataset

The training data is located in `reverse_vending/` and was collected and augmented for the RVM use case.

| Class | Images | Description |
|---|---|---|
| `Colddrink_Cans` | ~432 | Aluminium/steel beverage cans, various brands, crushed/intact |
| `Plastic_Bottles` | ~497 | PET plastic bottles, various sizes, empty/filled |

**Preprocessing applied:**
- Resize to `256 × 256` pixels
- Normalize pixel values to `[0, 1]`
- Data augmentation (rotation, flip, brightness) during training

---

## 🧠 Model Architecture

The model (`potatoes.h5`) is a **Convolutional Neural Network (CNN)** built with Keras/TensorFlow:

- **Input:** `256 × 256 × 3` (RGB image)
- **Architecture:** Sequential CNN with Conv2D → MaxPooling → Dropout → Dense layers
- **Output:** Softmax over 2 classes (`Colddrink_Cans`, `Plastic_Bottles`)
- **Loss:** Categorical Crossentropy
- **Optimizer:** Adam

> See `Untitled.ipynb` for the full training pipeline and architecture definition.

---

## ⚙️ Installation

### Prerequisites

- Python 3.10+
- pip

### 1. Clone the repository

```bash
git clone https://github.com/shivdev79/Recyclable-Material-Classification-Model.git
cd Recyclable-Material-Classification-Model
```

### 2. Install dependencies

```bash
pip install tensorflow flask pillow numpy
```

> **Note:** TensorFlow will also pull in its own NumPy and other dependencies automatically.

### 3. Verify the model file exists

```
potatoes.h5   ← must be present in the project root
```

If you need to retrain, run all cells in `Untitled.ipynb`.

---

## 🚀 Usage

### Web UI (Recommended)

```bash
python app.py
```

Then open your browser at → **http://localhost:5000**

The web UI allows you to:
1. Drag & drop or browse for an image
2. Click **Classify Waste**
3. See the predicted class, confidence %, per-class probabilities, and a recycling tip

---

### Command Line Interface

Classify a single image directly from the terminal:

```bash
python frontend.py --model potatoes.h5 --image /path/to/image.jpg
```

**Optional flags:**

| Flag | Description | Default |
|---|---|---|
| `--model` | Path to the `.h5` model file | `potatoes.h5` |
| `--image` | Path to an image file | *(required)* |
| `--labels` | Comma-separated class names | `Colddrink_Cans,Plastic_Bottles` |
| `--gui` | Open Tkinter file-chooser dialog | `False` |

**Example output:**
```
Image: my_can.jpg
Predicted class: Colddrink_Cans (0)
Confidence: 97.43%
Probabilities:
  [0] 0.9743
  [1] 0.0257
```

---

### GUI Mode

```bash
python frontend.py --gui
```

Opens a file dialog to select the model (if not found) and then the image. After classification, displays a popup with the result.

---

## 🔌 API Reference

The Flask app exposes one endpoint:

### `POST /predict`

Classify an uploaded image.

**Request:**
- `Content-Type: multipart/form-data`
- Field: `image` — the image file (JPG, PNG, BMP, GIF)

**Response (JSON):**

```json
{
  "predicted_index": 0,
  "predicted_label": "Colddrink_Cans",
  "confidence": 97.43,
  "probabilities": [0.9743, 0.0257],
  "class_names": ["Colddrink_Cans", "Plastic_Bottles"],
  "meta": {
    "icon": "🥫",
    "color": "#f97316",
    "tip": "Rinse and crush before recycling. Remove the pull-tab if possible.",
    "points": 10
  }
}
```

**cURL example:**
```bash
curl -X POST http://localhost:5000/predict \
  -F "image=@/path/to/can.jpg"
```

---

## 🏋️ Training

To retrain the model from scratch:

1. Open `Untitled.ipynb` in Jupyter Notebook or VS Code.
2. Ensure `reverse_vending/` dataset is present.
3. Run all cells — the model will be saved as `potatoes.h5`.

Typical training config:
- **Epochs:** 20–50
- **Batch size:** 32
- **Validation split:** 20%

---

## 📊 Results

| Metric | Value |
|---|---|
| Training Accuracy | ~95%+ |
| Validation Accuracy | ~92%+ |
| Inference Time (CPU) | < 1 second |
| Model Size | ~10–50 MB |

> Exact metrics depend on your training run. Check the notebook output cells for your session's results.

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| **TensorFlow / Keras** | Model training and inference |
| **Flask** | Web server and REST API |
| **Pillow (PIL)** | Image loading and preprocessing |
| **NumPy** | Array operations |
| **Tkinter** | Optional desktop GUI |
| **HTML / CSS / JS** | Frontend web interface (glassmorphism UI) |

---

## 🤝 Contributing

Contributions are welcome! To contribute:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Commit your changes: `git commit -m "Add my feature"`
4. Push to the branch: `git push origin feature/my-feature`
5. Open a Pull Request

Please ensure your code follows existing patterns and includes docstrings.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

Made with ❤️ for a cleaner planet 🌍

</div>
