from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


@st.cache_resource
def load_models():
    """Load the four trained Keras models."""

    filenames = {
        "cnn": "cnn_model.keras",
        "resnet": "resnet_model.keras",
        "vgg19": "vgg19_model.keras",
        "pneumonia": "vgg19_pneumonia_model.keras",
    }

    loaded_models = {}

    for name, filename in filenames.items():
        model_path = MODELS_DIR / filename

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        loaded_models[name] = tf.keras.models.load_model(
            model_path,
            compile=False
        )

    return loaded_models


def preprocess_image(image, size=(224, 224)):
    """Convert an uploaded image into a model input array."""

    if isinstance(image, Image.Image):
        img = image.convert("RGB")
    else:
        img = Image.open(image).convert("RGB")

    img = img.resize(size)

    array = np.asarray(img, dtype=np.float32)
    array = array / 255.0

    return np.expand_dims(array, axis=0)


def predict_model(model, image_array):
    """Run a model and return its raw output."""

    prediction = model.predict(image_array, verbose=0)

    return np.asarray(prediction).squeeze()


def get_model_predictions(models, image_array):
    """Run all four models on the uploaded X-ray."""

    results = {}

    for name in ("cnn", "resnet", "vgg19", "pneumonia"):
        results[name] = predict_model(
            models[name],
            image_array
        )

    return results
