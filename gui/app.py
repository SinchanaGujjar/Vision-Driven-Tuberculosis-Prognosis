import streamlit as st

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Vision-Driven Tuberculosis Prognosis",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# CUSTOM STYLING
# ---------------------------------------------------------
st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
        text-align: center;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        font-size: 18px;
        margin-bottom: 30px;
    }

    .section-title {
        font-size: 25px;
        font-weight: 600;
        margin-top: 20px;
        margin-bottom: 15px;
    }

    .result-card {
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #dddddd;
        margin-top: 15px;
    }

    .disclaimer {
        margin-top: 40px;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #dddddd;
        font-size: 13px;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
st.markdown(
    '<div class="main-title">Vision-Driven Tuberculosis Prognosis</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-assisted chest X-ray analysis for tuberculosis assessment'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
with st.sidebar:

    st.header("About the Project")

    st.write(
        """
        This system analyzes chest X-ray images using trained
        deep learning models and provides tuberculosis-related
        assessment and prognosis information.
        """
    )

    st.divider()

    st.subheader("Pipeline")

    st.write("1. Upload Chest X-ray")
    st.write("2. Image Preprocessing")
    st.write("3. TB Classification")
    st.write("4. Prognosis Assessment")
    st.write("5. Final Result")

# ---------------------------------------------------------
# IMAGE UPLOAD
# ---------------------------------------------------------
st.markdown(
    '<div class="section-title">Upload Chest X-ray</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose a chest X-ray image",
    type=["jpg", "jpeg", "png"]
)

# ---------------------------------------------------------
# IMAGE PREVIEW
# ---------------------------------------------------------
if uploaded_file is not None:

    st.success("Chest X-ray uploaded successfully.")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Uploaded X-ray")

        st.image(
            uploaded_file,
            caption="Uploaded Chest X-ray",
            use_container_width=True
        )

    with col2:

        st.subheader("Analysis")

        analyze_button = st.button(
            "🔍 Analyze X-ray",
            use_container_width=True
        )

        if analyze_button:

            st.info(
                "ML inference will be connected here "
                "after the prognosis pipeline is finalized."
            )

# ---------------------------------------------------------
# RESULTS SECTION
# ---------------------------------------------------------
st.divider()

st.markdown(
    '<div class="section-title">Analysis Results</div>',
    unsafe_allow_html=True
)

result_col1, result_col2, result_col3 = st.columns(3)

with result_col1:

    st.markdown(
        '<div class="result-card">'
        '<h4>TB Classification</h4>'
        '<p>Waiting for analysis...</p>'
        '</div>',
        unsafe_allow_html=True
    )

with result_col2:

    st.markdown(
        '<div class="result-card">'
        '<h4>Confidence</h4>'
        '<p>--</p>'
        '</div>',
        unsafe_allow_html=True
    )

with result_col3:

    st.markdown(
        '<div class="result-card">'
        '<h4>Prognosis / Severity</h4>'
        '<p>Waiting for analysis...</p>'
        '</div>',
        unsafe_allow_html=True
    )

# ---------------------------------------------------------
# FINAL ASSESSMENT
# ---------------------------------------------------------
st.markdown(
    '<div class="section-title">Final Assessment</div>',
    unsafe_allow_html=True
)

st.info(
    "Upload a chest X-ray and run the analysis to view "
    "the final assessment."
)

# ---------------------------------------------------------
# DISCLAIMER
# ---------------------------------------------------------
st.markdown(
    """
    <div class="disclaimer">
    <strong>Disclaimer:</strong>
    This application is developed for academic and research
    purposes. It is not intended to replace professional
    medical diagnosis, clinical evaluation, or treatment.
    </div>
    """,
    unsafe_allow_html=True
)
