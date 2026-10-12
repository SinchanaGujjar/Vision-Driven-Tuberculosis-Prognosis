from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from PIL import Image


BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
PROGNOSIS_DIR = BASE_DIR / "prognosis"

MODEL_PATHS = {
    "CNN": MODELS_DIR / "cnn_model.keras",
    "ResNet": MODELS_DIR / "resnet_model.keras",
    "VGG19": MODELS_DIR / "vgg19_model.keras",
    "Pneumonia": MODELS_DIR / "vgg19_pneumonia_model.keras",
}

SEVERITY_MODEL_PATH = (
    PROGNOSIS_DIR / "TB_4Class_Severity_Model.pkl"
)

_loaded_models = {}
_severity_package = None


def load_model(model_name):

    if model_name not in MODEL_PATHS:
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    if model_name not in _loaded_models:

        model_path = MODEL_PATHS[model_name]

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path}"
            )

        _loaded_models[model_name] = (
            tf.keras.models.load_model(
                str(model_path),
                compile=False
            )
        )

    return _loaded_models[model_name]



def prepare_image(image, model_name):
    """Prepare an image for the selected model."""

    if isinstance(image, (str, Path)):
        image = Image.open(image)

    image = image.convert("RGB")
    image = image.resize((224, 224))

    pixels = np.asarray(image, dtype=np.float32)

    if model_name == "VGG19":
        # Equivalent to standard Keras VGG19 preprocessing
        pixels = pixels[..., ::-1].copy()
        pixels[..., 0] -= 103.939
        pixels[..., 1] -= 116.779
        pixels[..., 2] -= 123.680
    else:
        pixels = pixels / 255.0

    return np.expand_dims(pixels, axis=0).astype(np.float32)



def run_image_model(model_name, image):

    model = load_model(model_name)

    processed_image = prepare_image(
        image,
        model_name
    )

    try:

        prediction = model(
            tf.convert_to_tensor(
                processed_image,
                dtype=tf.float32
            ),
            training=False
        )

        prediction = np.asarray(
            prediction
        )

        if prediction.size == 0:
            raise ValueError(
                "The model returned an empty prediction."
            )

        return float(
            prediction.reshape(-1)[0]
        )

    except Exception as error:

        raise RuntimeError(
            f"{model_name} prediction failed: "
            f"{type(error).__name__}: {error}"
        ) from error


def predict_image_models(image):

    results = {}

    model_names = [
        "CNN",
        "ResNet",
        "VGG19",
        "Pneumonia"
    ]

    for model_name in model_names:

        results[model_name] = run_image_model(
            model_name,
            image
        )

    return results



def load_severity_package():

    global _severity_package

    if _severity_package is None:

        if not SEVERITY_MODEL_PATH.exists():

            raise FileNotFoundError(
                "Severity model not found: "
                f"{SEVERITY_MODEL_PATH}"
            )

        _severity_package = joblib.load(
            SEVERITY_MODEL_PATH
        )

    return _severity_package



def predict_severity(patient_values):

    package = load_severity_package()

    model = package["model"]
    features = list(package["features"])
    label_encoder = package.get("label_encoder")

    # Map the interface's field names to the model's
    # exact feature names, including capitalization.
    aliases = {
        "BMI": "bmi",
        "HIV": "hiv",
    }

    normalized_values = dict(patient_values)

    for model_feature, form_feature in aliases.items():
        if model_feature in features:
            if form_feature in patient_values:
                normalized_values[model_feature] = (
                    patient_values[form_feature]
                )

    missing_features = [
        feature
        for feature in features
        if feature not in normalized_values
    ]

    if missing_features:
        raise ValueError(
            "Missing clinical features: "
            + ", ".join(missing_features)
        )

    patient = pd.DataFrame(
        [[normalized_values[feature] for feature in features]],
        columns=features
    )

    prediction = model.predict(patient)[0]

    if label_encoder is not None:
        try:
            severity_label = label_encoder.inverse_transform(
                [prediction]
            )[0]
        except (ValueError, TypeError):
            severity_label = prediction
    else:
        severity_label = prediction

    result = {
        "severity": str(severity_label)
    }

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(patient)[0]

        classes = getattr(
            model,
            "classes_",
            range(len(probabilities))
        )

        if label_encoder is not None:
            try:
                labels = label_encoder.inverse_transform(
                    np.asarray(classes, dtype=int)
                )
            except (ValueError, TypeError):
                labels = classes
        else:
            labels = classes

        result["probabilities"] = {
            str(label): float(probability)
            for label, probability in zip(
                labels,
                probabilities
            )
        }

    return result