import argparse
import os
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox
except ImportError:
    tk = None


DEFAULT_IMAGE_SIZE = (256, 256)
DEFAULT_MODEL_PATH = "potatoes.h5"
DEFAULT_CLASS_NAMES = ["Colddrink_Cans", "Plastic_Bottles"]


def load_image(image_path: str, target_size=DEFAULT_IMAGE_SIZE):
    image = Image.open(image_path).convert("RGB")
    image = image.resize(target_size, Image.ANTIALIAS)
    return np.array(image, dtype=np.float32) / 255.0


def load_model(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    return tf.keras.models.load_model(model_path)


def predict_image(model, image_path: str, class_names=None):
    class_names = class_names or DEFAULT_CLASS_NAMES
    image_array = load_image(image_path)
    image_batch = np.expand_dims(image_array, axis=0)
    predictions = model.predict(image_batch)
    probabilities = predictions[0]

    index = int(np.argmax(probabilities))
    label = class_names[index] if index < len(class_names) else f"class_{index}"
    confidence = float(np.max(probabilities)) * 100.0

    return {
        "image_path": image_path,
        "predicted_index": index,
        "predicted_label": label,
        "confidence": confidence,
        "probabilities": probabilities.tolist(),
    }


def print_prediction(result):
    print(f"Image: {result['image_path']}")
    print(f"Predicted class: {result['predicted_label']} ({result['predicted_index']})")
    print(f"Confidence: {result['confidence']:.2f}%")
    print("Probabilities:")
    for idx, prob in enumerate(result["probabilities"]):
        print(f"  [{idx}] {prob:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Image classification frontend for a Keras model.")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Path to the saved Keras model file.")
    parser.add_argument("--image", help="Path to an image file to classify.")
    parser.add_argument(
        "--labels",
        help="Comma-separated class names in model output order. Example: Colddrink_Cans,Plastic_Bottles",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Open a simple file chooser GUI to select an image.",
    )
    return parser.parse_args()


def select_image_via_gui():
    if tk is None:
        raise RuntimeError("Tkinter is not available in this Python environment.")

    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="Select image to classify",
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.gif"), ("All files", "*")],
    )
    root.destroy()
    return file_path


def select_model_via_gui():
    if tk is None:
        raise RuntimeError("Tkinter is not available in this Python environment.")

    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="Select Keras model file",
        filetypes=[("Keras model files", "*.h5 *.keras"), ("All files", "*")],
    )
    root.destroy()
    return file_path


def main():
    args = parse_args()
    class_names = DEFAULT_CLASS_NAMES
    if args.labels:
        class_names = [label.strip() for label in args.labels.split(",") if label.strip()]

    model_path = args.model
    image_path = args.image

    if args.gui:
        if not model_path or not os.path.exists(model_path):
            model_path = select_model_via_gui()
            if not model_path:
                print("No model selected.")
                sys.exit(0)

        image_path = select_image_via_gui()
        if not image_path:
            print("No image selected.")
            sys.exit(0)
    else:
        if not image_path:
            print("Either --image or --gui must be provided.")
            sys.exit(1)

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")

    model = load_model(model_path)
    result = predict_image(model, image_path, class_names=class_names)
    print_prediction(result)

    if args.gui and tk is not None:
        messagebox.showinfo(
            "Prediction Result",
            f"Image: {result['image_path']}\nPredicted: {result['predicted_label']}\nConfidence: {result['confidence']:.2f}%",
        )


if __name__ == "__main__":
    main()
