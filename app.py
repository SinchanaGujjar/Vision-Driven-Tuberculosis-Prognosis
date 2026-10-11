import streamlit as st
import numpy as np

from PIL import Image
from prognosis.prognosis_pipeline import (
    load_models,
    preprocess_image,
    get_model_predictions,
)


st.set_page_config(
    page_title="TB Prognosis Dashboard",
    page_icon="🩺",
    layout="wide",
)


st.title("🩺 Vision-Driven Tuberculosis Prognosis")
st.write(
    "Upload a chest X-ray to run the trained image models. "
    "This research prototype is not a medical diagnostic tool."
)

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a page",
    ["Dashboard", "About the Project"],
)


if page == "Dashboard":

    st.header("Chest X-ray Analysis")

    uploaded_file = st.file_uploader(
        "Upload a chest X-ray",
        type=["png", "jpg", "jpeg"],
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded chest X-ray",
            use_container_width=True,
        )

        if st.button("Analyze X-ray", type="primary"):

            try:
                with st.spinner("Loading models and analyzing image..."):

                    models = load_models()

                    image_array = preprocess_image(image)

                    predictions = get_model_predictions(
                        models,
                        image_array,
                    )

                st.success("All four models completed inference.")

                st.subheader("Model Outputs")

                model_labels = {
                    "cnn": "CNN — TB model",
                    "resnet": "ResNet — TB model",
                    "vgg19": "VGG19 — TB model",
                    "pneumonia": "VGG19 — Pneumonia model",
                }

                columns = st.columns(2)

                for index, (name, prediction) in enumerate(
                    predictions.items()
                ):
                    with columns[index % 2]:

                        st.markdown(
                            f"### {model_labels[name]}"
                        )

                        st.write("Raw model output:")

                        st.code(
                            np.array2string(
                                np.asarray(prediction),
                                precision=4,
                            )
                        )

                st.info(
                    "These are raw model outputs, not confirmed "
                    "diagnoses or calibrated confidence scores. "
                    "Class labels and preprocessing must be verified "
                    "before interpreting the results."
                )

            except Exception as error:
                st.error(
                    "The models could not complete the analysis."
                )

                st.code(str(error))


elif page == "About the Project":

    st.header("About the Project")

    st.write(
        """
        This project explores deep-learning models for chest X-ray
        analysis using CNN, ResNet, and VGG19 architectures.

        A separate VGG19 model is used for pneumonia-related
        image classification.

        The project also explores tuberculosis severity and
        treatment prognosis using separate clinical-data models.
        """
    )

    st.warning(
        "The severity and treatment-prognosis components require "
        "separate validation and appropriate patient data. "
        "Image-model outputs alone do not establish treatment outcomes."
    )

    st.write(
        "This application is intended for research and education, "
        "not for clinical decision-making."
    )
