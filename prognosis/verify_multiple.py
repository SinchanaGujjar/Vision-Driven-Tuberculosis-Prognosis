# ============================================================
# MULTIPLE IMAGE PROGNOSIS VERIFICATION
# Teammate 1 - Prognosis Module
#
# Uses the EXISTING trained models and prognosis pipeline.
# Does NOT retrain or modify any model.
# ============================================================

import os
import pandas as pd

from prognosis_pipeline import (
    load_models,
    assess_prognosis
)


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

TEST_IMAGE_DIR = os.path.join(
    BASE_DIR,
    "test_images"
)

RESULTS_DIR = os.path.join(
    os.path.dirname(
        os.path.abspath(__file__)
    ),
    "results"
)

RESULTS_FILE = os.path.join(
    RESULTS_DIR,
    "multiple_image_results.csv"
)


# ============================================================
# CHECK TEST IMAGE FOLDER
# ============================================================

if not os.path.exists(TEST_IMAGE_DIR):

    raise FileNotFoundError(
        f"\nTest image folder not found:\n"
        f"{TEST_IMAGE_DIR}\n\n"
        "Create the test_images folder and place "
        "X-ray images inside it."
    )


# ============================================================
# FIND X-RAY IMAGES
# ============================================================

valid_extensions = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp"
)

image_paths = []

for filename in sorted(
    os.listdir(TEST_IMAGE_DIR)
):

    if filename.lower().endswith(
        valid_extensions
    ):

        image_paths.append(
            os.path.join(
                TEST_IMAGE_DIR,
                filename
            )
        )


# ============================================================
# CHECK IMAGE COUNT
# ============================================================

if len(image_paths) == 0:

    raise FileNotFoundError(
        f"\nNo X-ray images found in:\n"
        f"{TEST_IMAGE_DIR}\n\n"
        "Add JPG, JPEG, PNG or BMP images."
    )


print("\n" + "=" * 60)
print("MULTIPLE IMAGE PROGNOSIS VERIFICATION")
print("=" * 60)

print(
    f"\nImages found: {len(image_paths)}"
)


# ============================================================
# LOAD EXISTING MODELS ONCE
# ============================================================

models = load_models()


# ============================================================
# RUN PROGNOSIS FOR EACH IMAGE
# ============================================================

results = []

for index, image_path in enumerate(
    image_paths,
    start=1
):

    print("\n")
    print(
        f"Processing image {index} "
        f"of {len(image_paths)}"
    )

    print(
        f"Image: {os.path.basename(image_path)}"
    )

    try:

        result = assess_prognosis(
            image_path,
            models
        )

        results.append(result)

    except Exception as error:

        print(
            f"\nERROR processing "
            f"{os.path.basename(image_path)}:"
        )

        print(error)


# ============================================================
# SAVE ALL RESULTS
# ============================================================

if len(results) == 0:

    raise RuntimeError(
        "\nNo images were processed successfully."
    )


os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)

dataframe = pd.DataFrame(results)

dataframe.to_csv(
    RESULTS_FILE,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("MULTIPLE IMAGE VERIFICATION SUMMARY")
print("=" * 60)

print(
    f"\nTotal images found     : "
    f"{len(image_paths)}"
)

print(
    f"Successfully processed : "
    f"{len(results)}"
)

print(
    f"Failed images           : "
    f"{len(image_paths) - len(results)}"
)


print("\nFinal Predictions")
print("-" * 60)

for result in results:

    print(
        f"{result['image']:30s} "
        f"-> {result['final_prediction']:7s}"
    )


print("\nResults saved to:")
print(RESULTS_FILE)

print("\nMultiple image verification completed successfully.")

print("=" * 60)