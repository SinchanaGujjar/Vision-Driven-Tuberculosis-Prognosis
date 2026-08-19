# ============================================================
# PROGNOSIS MODULE TEST
# ============================================================

import os

from prognosis_pipeline import (
    load_models,
    assess_prognosis,
    save_result
)


# ============================================================
# ENTER YOUR TEST X-RAY HERE
# ============================================================

IMAGE_PATH = r"C:\Users\hp\OneDrive\Desktop\Vision-Driven-Tuberculosis-Prognosis\prognosis\test_images"
# ============================================================
# CHECK IMAGE
# ============================================================

if not os.path.exists(IMAGE_PATH):

    raise FileNotFoundError(
        f"\nTest image not found:\n{IMAGE_PATH}\n\n"
        "Change IMAGE_PATH in test_prognosis.py "
        "to a valid X-ray path."
    )


# ============================================================
# LOAD MODELS
# ============================================================

models = load_models()


# ============================================================
# RUN PROGNOSIS
# ============================================================

result = assess_prognosis(
    IMAGE_PATH,
    models
)


# ============================================================
# SAVE RESULT
# ============================================================

save_result(result)


# ============================================================
# FINAL
# ============================================================

print("\nPrognosis test completed successfully.")