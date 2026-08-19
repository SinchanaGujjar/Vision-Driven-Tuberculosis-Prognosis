# ============================================================
# TB PROGNOSIS / SEVERITY ASSESSMENT PIPELINE
# Teammate 1 - Prognosis Module
#
# IMPORTANT:
# - Does NOT retrain any model
# - Does NOT modify final_training.ipynb
# - Uses already-trained models from ../models/
# - Combines CNN + ResNet + VGG19 predictions
# ============================================================

import os
import numpy as np
import pandas as pd
from PIL import Image
import tensorflow as tf


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODELS_DIR = os.path.join(BASE_DIR, "models")

CNN_PATH = os.path.join(MODELS_DIR, "cnn_model.keras")
RESNET_PATH = os.path.join(MODELS_DIR, "resnet_model.keras")
VGG19_PATH = os.path.join(MODELS_DIR, "vgg19_model.keras")


# ============================================================
# 2. CONFIGURATION
# ============================================================

# Most of the models in this project use 224 x 224 input.
# The actual model input size is checked automatically below.
DEFAULT_IMAGE_SIZE = (224, 224)

# For binary classification:
# 0 = Normal
# 1 = TB
#
# This assumes the trained models use the conventional
# Normal/TB ordering.
TB_CLASS_INDEX = 1

# Model weights for ensemble.
#
# Start with equal weighting because prognosis should not
# arbitrarily favor one model.
CNN_WEIGHT = 1.0
RESNET_WEIGHT = 1.0
VGG19_WEIGHT = 1.0


# ============================================================
# 3. LOAD TRAINED MODELS
# ============================================================

def load_models():

    print("\nLoading trained models...")

    if not os.path.exists(CNN_PATH):
        raise FileNotFoundError(f"CNN model not found: {CNN_PATH}")

    if not os.path.exists(RESNET_PATH):
        raise FileNotFoundError(f"ResNet model not found: {RESNET_PATH}")

    if not os.path.exists(VGG19_PATH):
        raise FileNotFoundError(f"VGG19 model not found: {VGG19_PATH}")

    cnn_model = tf.keras.models.load_model(CNN_PATH)
    resnet_model = tf.keras.models.load_model(RESNET_PATH)
    vgg19_model = tf.keras.models.load_model(VGG19_PATH)

    print("CNN model loaded.")
    print("ResNet model loaded.")
    print("VGG19 model loaded.")

    return cnn_model, resnet_model, vgg19_model


# ============================================================
# 4. DETERMINE MODEL INPUT SIZE
# ============================================================

def get_model_image_size(model):

    input_shape = model.input_shape

    # Example:
    # (None, 224, 224, 3)

    if len(input_shape) != 4:
        raise ValueError(
            f"Unexpected model input shape: {input_shape}"
        )

    height = input_shape[1]
    width = input_shape[2]

    if height is None or width is None:
        return DEFAULT_IMAGE_SIZE

    return (int(width), int(height))


# ============================================================
# 5. IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image_path, model):

    if not os.path.exists(image_path):
        raise FileNotFoundError(
            f"X-ray image not found: {image_path}"
        )

    image_size = get_model_image_size(model)

    image = Image.open(image_path).convert("RGB")

    image = image.resize(image_size)

    image_array = np.asarray(image, dtype=np.float32)

    # Normalize pixel values to [0, 1].
    image_array = image_array / 255.0

    image_array = np.expand_dims(image_array, axis=0)

    return image_array


# ============================================================
# 6. EXTRACT TB PROBABILITY
# ============================================================

def extract_tb_probability(raw_prediction):

    prediction = np.asarray(raw_prediction)

    # Remove unnecessary dimensions.
    prediction = np.squeeze(prediction)

    # --------------------------------------------------------
    # CASE 1:
    # Binary sigmoid output
    #
    # Example:
    # [[0.87]]
    # --------------------------------------------------------

    if prediction.ndim == 0:

        value = float(prediction)

        if not 0 <= value <= 1:
            raise ValueError(
                f"Invalid binary prediction: {value}"
            )

        return value

    # --------------------------------------------------------
    # CASE 2:
    # Binary output represented as [probability]
    # --------------------------------------------------------

    if prediction.ndim == 1 and len(prediction) == 1:

        value = float(prediction[0])

        if not 0 <= value <= 1:
            raise ValueError(
                f"Invalid binary prediction: {value}"
            )

        return value

    # --------------------------------------------------------
    # CASE 3:
    # Two-class softmax output
    #
    # Example:
    # [0.13, 0.87]
    #
    # Index 1 is treated as TB.
    # --------------------------------------------------------

    if prediction.ndim == 1 and len(prediction) == 2:

        probability_sum = np.sum(prediction)

        # If these are probabilities, use them directly.
        if np.isclose(probability_sum, 1.0, atol=0.05):

            return float(prediction[TB_CLASS_INDEX])

        # Otherwise convert logits to softmax.
        exp_values = np.exp(
            prediction - np.max(prediction)
        )

        probabilities = exp_values / np.sum(exp_values)

        return float(probabilities[TB_CLASS_INDEX])

    raise ValueError(
        f"Unsupported model output shape: {prediction.shape}"
    )


# ============================================================
# 7. GET INDIVIDUAL MODEL PREDICTION
# ============================================================

def predict_single_model(model, image_array):

    raw_prediction = model.predict(
        image_array,
        verbose=0
    )

    tb_probability = extract_tb_probability(raw_prediction)

    tb_probability = float(
        np.clip(tb_probability, 0.0, 1.0)
    )

    if tb_probability >= 0.5:
        prediction = "TB"
    else:
        prediction = "Normal"

    return prediction, tb_probability


# ============================================================
# 8. ENSEMBLE PREDICTION
# ============================================================

def calculate_ensemble_probability(
    cnn_probability,
    resnet_probability,
    vgg19_probability
):

    weighted_probability = (
        CNN_WEIGHT * cnn_probability
        + RESNET_WEIGHT * resnet_probability
        + VGG19_WEIGHT * vgg19_probability
    )

    total_weight = (
        CNN_WEIGHT
        + RESNET_WEIGHT
        + VGG19_WEIGHT
    )

    ensemble_probability = (
        weighted_probability / total_weight
    )

    return float(
        np.clip(ensemble_probability, 0.0, 1.0)
    )


# ============================================================
# 9. MODEL AGREEMENT
# ============================================================

def determine_model_agreement(
    cnn_prediction,
    resnet_prediction,
    vgg19_prediction
):

    predictions = [
        cnn_prediction,
        resnet_prediction,
        vgg19_prediction
    ]

    tb_votes = predictions.count("TB")
    normal_votes = predictions.count("Normal")

    if tb_votes == 3 or normal_votes == 3:
        return "High"

    if tb_votes == 2 or normal_votes == 2:
        return "Moderate"

    return "Low"


# ============================================================
# 10. SEVERITY ASSESSMENT
# ============================================================

def determine_severity(
    ensemble_probability,
    model_agreement
):

    # --------------------------------------------------------
    # NORMAL
    # --------------------------------------------------------

    if ensemble_probability < 0.50:

        if model_agreement == "High":
            return "Low"

        return "Low / Uncertain"


    # --------------------------------------------------------
    # TB RANGE
    # --------------------------------------------------------

    # High confidence TB
    if ensemble_probability >= 0.80:

        if model_agreement == "High":
            return "High"

        return "Moderate-High"

    # Moderate confidence TB
    elif ensemble_probability >= 0.65:

        return "Moderate"

    # Borderline TB
    else:

        return "Low-Moderate"


# ============================================================
# 11. PROGNOSIS INTERPRETATION
# ============================================================

def determine_prognosis(
    ensemble_probability,
    severity,
    model_agreement
):

    if ensemble_probability < 0.50:

        if model_agreement == "High":
            return (
                "Low AI-assessed TB likelihood. "
                "Clinical correlation is recommended."
            )

        return (
            "Low-to-uncertain AI-assessed TB likelihood. "
            "Further clinical evaluation is recommended."
        )

    if severity == "High":

        return (
            "High AI-assessed TB likelihood with strong "
            "model agreement. Prompt clinical evaluation "
            "is recommended."
        )

    if severity == "Moderate-High":

        return (
            "Moderate-to-high AI-assessed TB likelihood. "
            "Further clinical evaluation is recommended."
        )

    if severity == "Moderate":

        return (
            "Moderate AI-assessed TB likelihood. "
            "Additional clinical assessment is recommended."
        )

    return (
        "Borderline or low-confidence TB assessment. "
        "Further clinical evaluation is recommended."
    )


# ============================================================
# 12. COMPLETE PROGNOSIS PIPELINE
# ============================================================

def assess_prognosis(
    image_path,
    models=None
):

    print("\n" + "=" * 60)
    print("TB PROGNOSIS ASSESSMENT")
    print("=" * 60)

    # Load models only once if supplied.
    if models is None:
        models = load_models()

    cnn_model, resnet_model, vgg19_model = models

    # --------------------------------------------------------
    # PREPROCESS IMAGE
    # --------------------------------------------------------

    cnn_image = preprocess_image(
        image_path,
        cnn_model
    )

    resnet_image = preprocess_image(
        image_path,
        resnet_model
    )

    vgg19_image = preprocess_image(
        image_path,
        vgg19_model
    )

    # --------------------------------------------------------
    # MODEL PREDICTIONS
    # --------------------------------------------------------

    cnn_prediction, cnn_probability = predict_single_model(
        cnn_model,
        cnn_image
    )

    resnet_prediction, resnet_probability = predict_single_model(
        resnet_model,
        resnet_image
    )

    vgg19_prediction, vgg19_probability = predict_single_model(
        vgg19_model,
        vgg19_image
    )

    # --------------------------------------------------------
    # ENSEMBLE
    # --------------------------------------------------------

    ensemble_probability = calculate_ensemble_probability(
        cnn_probability,
        resnet_probability,
        vgg19_probability
    )

    # --------------------------------------------------------
    # AGREEMENT
    # --------------------------------------------------------

    model_agreement = determine_model_agreement(
        cnn_prediction,
        resnet_prediction,
        vgg19_prediction
    )

    # --------------------------------------------------------
    # FINAL PREDICTION
    # --------------------------------------------------------

    if ensemble_probability >= 0.50:
        final_prediction = "TB"
    else:
        final_prediction = "Normal"

    # --------------------------------------------------------
    # SEVERITY
    # --------------------------------------------------------

    severity = determine_severity(
        ensemble_probability,
        model_agreement
    )

    # --------------------------------------------------------
    # PROGNOSIS
    # --------------------------------------------------------

    prognosis = determine_prognosis(
        ensemble_probability,
        severity,
        model_agreement
    )

    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    result = {
        "image": os.path.basename(image_path),

        "cnn_prediction": cnn_prediction,
        "cnn_tb_probability": cnn_probability,

        "resnet_prediction": resnet_prediction,
        "resnet_tb_probability": resnet_probability,

        "vgg19_prediction": vgg19_prediction,
        "vgg19_tb_probability": vgg19_probability,

        "ensemble_tb_probability":
            ensemble_probability,

        "final_prediction":
            final_prediction,

        "model_agreement":
            model_agreement,

        "severity":
            severity,

        "prognosis":
            prognosis
    }

    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    print("\nIndividual Model Results")
    print("-" * 60)

    print(
        f"CNN     : {cnn_prediction:7s} "
        f"({cnn_probability * 100:.2f}%)"
    )

    print(
        f"ResNet  : {resnet_prediction:7s} "
        f"({resnet_probability * 100:.2f}%)"
    )

    print(
        f"VGG19   : {vgg19_prediction:7s} "
        f"({vgg19_probability * 100:.2f}%)"
    )

    print("\nFinal Assessment")
    print("-" * 60)

    print(
        f"Ensemble TB Probability : "
        f"{ensemble_probability * 100:.2f}%"
    )

    print(
        f"Final Prediction        : "
        f"{final_prediction}"
    )

    print(
        f"Model Agreement         : "
        f"{model_agreement}"
    )

    print(
        f"Severity                : "
        f"{severity}"
    )

    print(
        f"Prognosis               : "
        f"{prognosis}"
    )

    print("=" * 60)

    return result


# ============================================================
# 13. SAVE RESULT
# ============================================================

def save_result(result):

    results_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "results"
    )

    os.makedirs(
        results_dir,
        exist_ok=True
    )

    results_file = os.path.join(
        results_dir,
        "prognosis_results.csv"
    )

    dataframe = pd.DataFrame([result])

    if os.path.exists(results_file):

        dataframe.to_csv(
            results_file,
            mode="a",
            header=False,
            index=False
        )

    else:

        dataframe.to_csv(
            results_file,
            index=False
        )

    print(
        f"\nResult saved to:\n{results_file}"
    )


# ============================================================
# 14. MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    print("\nTB Prognosis Module")

    image_path = input(
        "\nEnter the path of the chest X-ray image: "
    ).strip()

    models = load_models()

    result = assess_prognosis(
        image_path,
        models
    )

    save_result(result)