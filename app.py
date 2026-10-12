from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

from PIL import Image

from prognosis.prognosis_pipeline import (
    predict_image_models,
    predict_severity,
)



st.set_page_config(
    page_title="VisionTB | AI Research Platform",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)



st.markdown(
    """
    <style>

    @import url(
        'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
    );

    :root {
        --navy: #101C2C;
        --navy-light: #192B40;
        --teal: #13B8A6;
        --teal-dark: #0D9488;
        --background: #F4F7FB;
        --surface: #FFFFFF;
        --text: #18263A;
        --muted: #718096;
        --border: #E3EAF2;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: var(--background);
        color: var(--text);
    }

    [data-testid="stHeader"] {
        background: rgba(244,247,251,0.95);
    }

    [data-testid="stSidebar"] {
        background: var(--navy);
        border-right: 1px solid #25364A;
    }

    [data-testid="stSidebar"] * {
        color: #E5EDF6;
    }

    [data-testid="stSidebar"] h1 {
        color: white !important;
        font-size: 1.5rem;
        font-weight: 800;
    }

    [data-testid="stSidebar"] hr {
        border-color: #34465B;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    h1, h2, h3 {
        color: var(--text) !important;
        letter-spacing: -0.5px;
    }

    p, li {
        color: #526176;
    }

    .brand {
        font-size: 1.65rem;
        font-weight: 800;
        letter-spacing: -1px;
        color: white;
        margin-bottom: 0.2rem;
    }

    .brand-caption {
        color: #A9BACD;
        font-size: 0.8rem;
        line-height: 1.5;
    }

    .hero {
        background: linear-gradient(
            120deg,
            #101C2C 0%,
            #183C52 65%,
            #126E70 100%
        );
        padding: 2.2rem 2.4rem;
        border-radius: 20px;
        margin-bottom: 1.5rem;
        box-shadow: 0 12px 35px rgba(16,28,44,0.12);
    }

    .hero-label {
        color: #7DE5D9;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    .hero h1 {
        color: white !important;
        font-size: clamp(2rem, 4vw, 3.1rem);
        font-weight: 800;
        margin: 0.7rem 0;
    }

    .hero p {
        color: #D5E5EF;
        max-width: 760px;
        font-size: 1rem;
        line-height: 1.8;
        margin-bottom: 0;
    }

    .section-label {
        color: var(--teal-dark);
        text-transform: uppercase;
        font-size: 0.72rem;
        letter-spacing: 1.7px;
        font-weight: 800;
        margin-bottom: 0.4rem;
    }

    .section-heading {
        font-size: 1.7rem;
        color: var(--text);
        font-weight: 800;
        margin-bottom: 0.4rem;
    }

    .section-description {
        color: var(--muted);
        font-size: 0.93rem;
        line-height: 1.7;
        margin-bottom: 1.4rem;
    }

    .metric-card {
        background: white;
        padding: 1.2rem;
        border: 1px solid var(--border);
        border-radius: 15px;
        min-height: 125px;
        box-shadow: 0 4px 15px rgba(20,40,70,0.025);
    }

    .metric-label {
        color: #718096;
        font-size: 0.78rem;
        font-weight: 600;
    }

    .metric-value {
        color: #14283D;
        font-size: 1.75rem;
        font-weight: 800;
        margin: 0.4rem 0;
    }

    .metric-caption {
        color: #8492A6;
        font-size: 0.75rem;
    }

    .model-card {
        background: white;
        border: 1px solid var(--border);
        border-radius: 15px;
        padding: 1.25rem;
        min-height: 165px;
        margin-bottom: 0.7rem;
    }

    .model-card h3 {
        font-size: 1.05rem;
        margin-top: 0.6rem;
        margin-bottom: 0.4rem;
    }

    .model-card p {
        font-size: 0.84rem;
        line-height: 1.6;
        margin-bottom: 0;
    }

    .model-icon {
        font-size: 1.5rem;
    }

    .status-pill {
        display: inline-block;
        padding: 0.35rem 0.7rem;
        border-radius: 30px;
        background: #DDF7F0;
        color: #087F6D;
        font-size: 0.72rem;
        font-weight: 700;
    }

    .notice {
        background: #FFF8E8;
        border: 1px solid #F5E2AE;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        color: #76551A;
        line-height: 1.7;
        margin: 0.8rem 0 1.3rem 0;
    }

    .info-panel {
        background: white;
        border: 1px solid var(--border);
        border-radius: 15px;
        padding: 1.4rem;
        margin-bottom: 1rem;
    }

    .info-panel h3 {
        margin-top: 0;
    }

    div.stButton > button {
        background: #0D9488;
        color: white;
        border: 1px solid #0D9488;
        border-radius: 10px;
        min-height: 45px;
        font-weight: 700;
        transition: 0.2s ease;
    }

    div.stButton > button:hover {
        background: #087F75;
        color: white;
        border-color: #087F75;
    }

    [data-testid="stMetric"] {
        background: white;
        border: 1px solid var(--border);
        border-radius: 13px;
        padding: 1rem;
    }

    [data-testid="stMetricLabel"] {
        color: #718096 !important;
    }

    [data-testid="stMetricValue"] {
        color: #14283D !important;
        font-weight: 800;
    }

    div[data-testid="stForm"] {
        background: white;
        border: 1px solid var(--border);
        border-radius: 15px;
        padding: 1.2rem;
    }

    [data-testid="stFileUploader"] {
        background: white;
        border: 1px dashed #B8C8D8;
        border-radius: 14px;
        padding: 0.6rem;
    }

    .footer {
        border-top: 1px solid var(--border);
        margin-top: 3rem;
        padding-top: 1rem;
        text-align: center;
        color: #8794A7;
        font-size: 0.76rem;
    }

    </style>
    """,
    unsafe_allow_html=True,
)




with st.sidebar:

    st.markdown(
        """
        <div class="brand">🫁 VisionTB</div>
        <div class="brand-caption">
            AI-powered tuberculosis research<br>
            Vision-driven analysis platform
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    st.divider()

    st.markdown("### WORKSPACE")

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "X-ray Analysis",
            "Severity Assessment",
            "Model Comparison",
            "About Project",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    st.markdown(
        """
        <div style="font-size:0.76rem;color:#A9BACD;line-height:1.8;">
        <b>PROJECT STATUS</b><br>
        Research prototype<br>
        Deep learning + ML<br><br>
        <b>MODELS</b><br>
        CNN · ResNet · VGG19
        </div>
        """,
        unsafe_allow_html=True,
    )



st.markdown(
    """
    <div class="hero">
        <div class="hero-label">MEDICAL AI · RESEARCH PLATFORM</div>
        <h1>VisionTB</h1>
        <p>
        Exploring deep-learning-based chest X-ray analysis
        and experimental clinical-feature-based tuberculosis
        severity assessment through an integrated research dashboard.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)



if page == "Overview":

    st.markdown(
        '<div class="section-label">WORKSPACE OVERVIEW</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-heading">Research Dashboard</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-description">'
        'Explore the available models, analyze chest X-rays, '
        'and review saved evaluation results.'
        '</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)

    overview_metrics = [
        (c1, "IMAGE MODELS", "04", "Saved model files configured"),
        (c2, "IMAGE INPUT", "224 × 224", "Model input dimensions"),
        (c3, "ANALYSIS", "Available", "Image inference workflow"),
        (c4, "SEVERITY", "Experimental", "Separate clinical-input model"),
    ]

    for column, label, value, caption in overview_metrics:

        with column:

            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                    <div class="metric-caption">{caption}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")

    st.markdown(
        '<div class="section-heading">Model Workspace</div>',
        unsafe_allow_html=True,
    )

    model_cards = [
        (
            "🧠",
            "CNN",
            "Convolutional Neural Network",
            "Deep-learning architecture for chest X-ray classification.",
        ),
        (
            "🔗",
            "ResNet",
            "Residual Neural Network",
            "Residual-learning architecture for image analysis.",
        ),
        (
            "🔬",
            "VGG19",
            "VGG19 Image Model",
            "Deep convolutional architecture used in image classification.",
        ),
        (
            "🫁",
            "Pneumonia",
            "Pneumonia Classification",
            "Separate VGG19 model configured for pneumonia-related classification.",
        ),
    ]

    columns = st.columns(4)

    for column, item in zip(columns, model_cards):

        icon, name, subtitle, description = item

        with column:

            st.markdown(
                f"""
                <div class="model-card">
                    <div class="model-icon">{icon}</div>
                    <h3>{name}</h3>
                    <p><b>{subtitle}</b></p>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")

    st.markdown(
        '<div class="section-heading">Research Workflow</div>',
        unsafe_allow_html=True,
    )

    workflow = st.columns(3)

    with workflow[0]:

        st.markdown(
            """
            <div class="info-panel">
                <h3>01 · Image Input</h3>
                <p>
                Upload a chest X-ray and review the image
                before running the configured models.
                </p>
                </div>
            """,
            unsafe_allow_html=True,
        )

    with workflow[1]:

        st.markdown(
            """
            <div class="info-panel">
                <h3>02 · Model Inference</h3>
                <p>
                Run the saved image models and inspect
                their raw output values.
                </p>
                </div>
            """,
            unsafe_allow_html=True,
        )

    with workflow[2]:

        st.markdown(
            """
            <div class="info-panel">
                <h3>03 · Research Evaluation</h3>
                <p>
                Review available evaluation metrics and
                explore the separate severity-model workflow.
                </p>
                </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="notice">
        <b>Research limitation:</b> The severity model uses synthetic
        patient data and is not clinically validated. Image-model outputs
        also require verification of their class mappings and preprocessing.
        This application is not intended for medical diagnosis.
        </div>
        """,
        unsafe_allow_html=True,
    )



elif page == "X-ray Analysis":

    st.markdown(
        '<div class="section-label">IMAGE INTELLIGENCE</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-heading">Chest X-ray Analysis</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-description">'
        'Upload an image, preview the input, and run the configured models.'
        '</div>',
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Upload chest X-ray",
        type=["png", "jpg", "jpeg"],
        key="professional_xray_upload",
    )

    if uploaded_file is not None:

        try:

            image = Image.open(
                uploaded_file
            ).convert("RGB")

            left, right = st.columns(
                [1.15, 0.85]
            )

            with left:

                st.markdown(
                    '<div class="section-heading">Image Preview</div>',
                    unsafe_allow_html=True,
                )

                st.image(
                    image,
                    use_container_width=True,
                )

            with right:

                st.markdown(
                    '<div class="section-heading">Input Details</div>',
                    unsafe_allow_html=True,
                )

                st.markdown(
                    f"""
                    <div class="info-panel">
                        <p><b>Filename</b><br>{uploaded_file.name}</p>
                        <p><b>Dimensions</b><br>
                        {image.width} × {image.height} pixels</p>
                        <p><b>Image format</b><br>
                        {uploaded_file.type or "Unknown"}</p>
                        <span class="status-pill">IMAGE LOADED</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.write("")

                analyze = st.button(
                    "Run Image Analysis",
                    type="primary",
                    use_container_width=True,
                )

            if analyze:

                try:

                    with st.spinner(
                        "Loading models and running inference..."
                    ):

                        results = predict_image_models(
                            image
                        )

                    st.success(
                        "Inference completed successfully."
                    )

                    st.markdown(
                        '<div class="section-heading">'
                        'Model Output Summary</div>',
                        unsafe_allow_html=True,
                    )

                    columns = st.columns(
                        len(results)
                    )

                    for column, (
                        model_name,
                        value,
                    ) in zip(
                        columns,
                        results.items(),
                    ):

                        with column:

                            st.metric(
                                label=model_name,
                                value=f"{value:.4f}",
                            )

                    chart_df = pd.DataFrame(
                        {
                            "Model": list(results.keys()),
                            "Raw output": list(results.values()),
                        }
                    )

                    st.write("")

                    st.markdown(
                        '<div class="section-heading">'
                        'Output Visualization</div>',
                        unsafe_allow_html=True,
                    )

                    fig = px.bar(
                        chart_df,
                        x="Model",
                        y="Raw output",
                        text="Raw output",
                        color="Model",
                        title="Raw model outputs",
                        template="plotly_white",
                    )

                    fig.update_traces(
                        texttemplate="%{text:.4f}",
                        textposition="outside",
                    )

                    fig.update_layout(
                        showlegend=False,
                        yaxis_title="Raw output value",
                        xaxis_title="",
                        margin=dict(
                            l=15,
                            r=15,
                            t=55,
                            b=15,
                        ),
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True,
                    )

                    st.markdown(
                        """
                        <div class="notice">
                        <b>Interpretation:</b> These values are raw model
                        outputs. They must not automatically be interpreted
                        as TB or pneumonia probabilities. Verify each model's
                        output mapping and calibration before drawing conclusions.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                except Exception as error:

                    st.error(
                        "Image analysis failed."
                    )

                    st.code(
                        f"{type(error).__name__}: {error}"
                    )

        except Exception as error:

            st.error(
                f"Could not open the uploaded image: {error}"
            )




elif page == "Severity Assessment":

    st.markdown(
        '<div class="section-label">CLINICAL FEATURE WORKSPACE</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-heading">'
        'Experimental Severity Assessment</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-description">'
        'Enter clinical features for the separate saved severity model. '
        'These features are not extracted automatically from the X-ray.'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="notice">
        <b>Important limitation:</b> This model was trained using synthetic
        patient data. Its outputs are experimental and are not clinically
        validated. Do not use them to make diagnosis or treatment decisions.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("professional_severity_form"):

        st.markdown(
            "### Patient characteristics"
        )

        c1, c2, c3 = st.columns(3)

        with c1:

            age = st.number_input(
                "Age (years)",
                min_value=0,
                max_value=120,
                value=30,
            )

            bmi = st.number_input(
                "BMI",
                min_value=0.0,
                max_value=100.0,
                value=0.0,
                step=0.1,
            )

        with c2:

            sex = st.selectbox(
                "Sex code",
                [0, 1],
                help="Confirm the coding used in the training dataset.",
            )

            cough_duration_days = st.number_input(
                "Cough duration (days)",
                min_value=0,
                max_value=1000,
                value=0,
            )

        with c3:

            smoking = st.selectbox(
                "Smoking indicator",
                [0, 1],
            )

            diabetes = st.selectbox(
                "Diabetes indicator",
                [0, 1],
            )

        st.divider()

        st.markdown(
            "### Clinical indicators"
        )

        c1, c2, c3 = st.columns(3)

        with c1:

            fever = st.selectbox(
                "Fever",
                [0, 1],
            )

            weight_loss = st.selectbox(
                "Weight loss",
                [0, 1],
            )

        with c2:

            night_sweats = st.selectbox(
                "Night sweats",
                [0, 1],
            )

            cavity = st.selectbox(
                "Cavity indicator",
                [0, 1],
            )

        with c3:

            pleural_effusion = st.selectbox(
                "Pleural effusion",
                [0, 1],
            )

            hiv = st.selectbox(
                "HIV indicator",
                [0, 1],
            )

        st.divider()

        st.markdown(
            "### Imaging-related clinical features"
        )

        c1, c2 = st.columns(2)

        with c1:

            infiltration_score = st.number_input(
                "Infiltration score",
                min_value=0.0,
                max_value=100.0,
                value=0.0,
                step=0.1,
            )

        with c2:

            lung_involvement_percent = st.number_input(
                "Lung involvement (%)",
                min_value=0.0,
                max_value=100.0,
                value=0.0,
                step=1.0,
            )

        submitted = st.form_submit_button(
            "Generate Experimental Assessment",
            type="primary",
            use_container_width=True,
        )

    if submitted:

        patient_values = {
            "age": age,
            "sex": sex,
            "bmi": bmi,
            "BMI": bmi,
            "cough_duration_days": cough_duration_days,
            "fever": fever,
            "weight_loss": weight_loss,
            "night_sweats": night_sweats,
            "cavity": cavity,
            "infiltration_score": infiltration_score,
            "pleural_effusion": pleural_effusion,
            "lung_involvement_percent": lung_involvement_percent,
            "hiv": hiv,
            "HIV": hiv,
            "diabetes": diabetes,
            "smoking": smoking,
        }

        try:

            with st.spinner(
                "Running the severity model..."
            ):

                result = predict_severity(
                    patient_values
                )

            st.divider()

            st.markdown(
                '<div class="section-heading">'
                'Assessment Output</div>',
                unsafe_allow_html=True,
            )

            st.markdown(
                """
                <div class="notice">
                This is a research-model output, not a validated
                medical assessment.
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                f"""
                <div class="info-panel">
                    <div class="section-label">
                    MODEL-PREDICTED CLASS</div>
                    <h2>{result["severity"]}</h2>
                    <p>
                    Generated from the clinical features entered above.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if result.get("probabilities"):

                st.markdown(
                    "### Model class scores"
                )

                probability_df = pd.DataFrame(
                    {
                        "Class": list(
                            result["probabilities"].keys()
                        ),
                        "Score": list(
                            result["probabilities"].values()
                        ),
                    }
                )

                fig = px.bar(
                    probability_df,
                    x="Class",
                    y="Score",
                    color="Class",
                    title="Model output by class",
                    template="plotly_white",
                )

                fig.update_layout(
                    showlegend=False,
                    yaxis_title="Model score",
                    xaxis_title="",
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                )

        except Exception as error:

            st.error(
                "Severity assessment failed."
            )

            st.code(
                f"{type(error).__name__}: {error}"
            )



elif page == "Model Comparison":

    st.markdown(
        '<div class="section-label">PERFORMANCE EVALUATION</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-heading">'
        'Model Performance Comparison</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-description">'
        'Review the evaluation metrics available in your project files.'
        '</div>',
        unsafe_allow_html=True,
    )

    BASE_DIR = Path(__file__).resolve().parent

    evaluation_file = (
        BASE_DIR
        / "Final_Evaluation"
        / "VGG19_Metrics.csv"
    )

    severity_metrics_file = (
        BASE_DIR
        / "prognosis"
        / "TB_Severity_Final_Metrics.csv"
    )

    metric_col1, metric_col2 = st.columns(2)

    with metric_col1:

        st.markdown(
            """
            <div class="info-panel">
                <h3>🧠 Image Classification</h3>
                <p>
                Evaluation metrics for the VGG19 image model.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with metric_col2:

        st.markdown(
            """
            <div class="info-panel">
                <h3>🫁 Severity Model</h3>
                <p>
                Saved evaluation results for the separate
                clinical-feature-based severity model.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if evaluation_file.exists():

        try:

            metrics_df = pd.read_csv(
                evaluation_file
            )

            st.markdown(
                "### VGG19 evaluation results"
            )

            st.dataframe(
                metrics_df,
                use_container_width=True,
                hide_index=True,
            )

            numeric_columns = metrics_df.select_dtypes(
                include="number"
            ).columns.tolist()

            if numeric_columns:

                chart_df = metrics_df.copy()

                st.markdown(
                    "### Metric visualization"
                )

                st.dataframe(
                    chart_df[numeric_columns],
                    use_container_width=True,
                    hide_index=True,
                )

        except Exception as error:

            st.warning(
                f"Could not read the VGG19 metrics file: {error}"
            )

    else:

        st.warning(
            "VGG19_Metrics.csv was not found in Final_Evaluation."
        )

    st.divider()

    if severity_metrics_file.exists():

        try:

            severity_df = pd.read_csv(
                severity_metrics_file
            )

            st.markdown(
                "### Severity-model evaluation results"
            )

            st.dataframe(
                severity_df,
                use_container_width=True,
                hide_index=True,
            )

        except Exception as error:

            st.warning(
                f"Could not read severity metrics: {error}"
            )

    else:

        st.info(
            "Severity-model metrics file is unavailable at the configured path."
        )

    st.markdown(
        """
        <div class="notice">
        <b>Research interpretation:</b> Evaluation metrics must be interpreted
        in the context of their datasets, target definitions, test splits,
        and class balance. The severity model was trained using synthetic
        patient data. Its performance does not establish clinical validity.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        "### Model architecture overview"
    )

    architecture_df = pd.DataFrame(
        [
            {
                "Model": "CNN",
                "Architecture": "Convolutional Neural Network",
                "Task": "Chest X-ray classification",
            },
            {
                "Model": "ResNet",
                "Architecture": "Residual Neural Network",
                "Task": "Chest X-ray classification",
            },
            {
                "Model": "VGG19",
                "Architecture": "VGG19",
                "Task": "Chest X-ray classification",
            },
            {
                "Model": "Pneumonia",
                "Architecture": "VGG19-based model",
                "Task": "Pneumonia classification",
            },
        ]
    )

    st.dataframe(
        architecture_df,
        use_container_width=True,
        hide_index=True,
    )



elif page == "About Project":

    st.markdown(
        '<div class="section-label">PROJECT DOCUMENTATION</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-heading">'
        'About VisionTB</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-description">'
        'An academic project exploring computer vision and machine learning '
        'for tuberculosis-related research.'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="info-panel">
            <h3>Project Overview</h3>
            <p>
            VisionTB combines saved deep-learning image models with a
            separate clinical-feature-based severity model. The interface
            supports image upload, model inference, and review of saved
            evaluation results.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)

    with left:

        st.markdown(
            """
            <div class="info-panel">
                <h3>Technical Components</h3>
                <ul>
                    <li>Convolutional Neural Network</li>
                    <li>Residual Neural Network</li>
                    <li>VGG19 image classification</li>
                    <li>Separate pneumonia model</li>
                    <li>Clinical-feature-based severity model</li>
                    <li>Interactive Streamlit dashboard</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:

        st.markdown(
            """
            <div class="info-panel">
                <h3>Research Limitations</h3>
                <ul>
                    <li>Severity model trained on synthetic patient data.</li>
                    <li>Clinical features are not extracted automatically from X-rays.</li>
                    <li>Image-model label mappings require verification.</li>
                    <li>Model outputs are not clinically validated probabilities.</li>
                    <li>The application is not a medical diagnostic device.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


st.markdown(
    """
    <div class="footer">
        <b>VisionTB</b> · AI Research Platform<br>
        Academic research prototype · Not intended for diagnosis
        or treatment decisions
    </div>
    """,
    unsafe_allow_html=True,
)