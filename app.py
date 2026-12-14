import streamlit as st
import pandas as pd
import plotly.express as px

from classical_model import predict_flood
from quantum_model import predict_quantum


# PAGE CONFIGURATION
st.set_page_config(
    page_title="AQUASENSE | Flood Monitoring",
    page_icon="🌊",
    layout="wide"
)


# SIMPLE WEBSITE STYLING
st.markdown("""
<style>

.stApp {
    background-color: #F7F9FA;
}

h1, h2, h3 {
    color: #173B55;
}

.stButton>button {
    background-color: #176B70;
    color: white;
    border-radius: 6px;
    border: none;
    padding: 10px 22px;
}

.stButton>button:hover {
    background-color: #12565A;
    color: white;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 15px;
    border-radius: 8px;
    border: 1px solid #E5EAED;
}

</style>
""", unsafe_allow_html=True)


# PROJECT HEADING
st.title("🌊 AQUASENSE")

st.subheader("AI-Powered Flood Monitoring and Prediction")

st.markdown(
    "**A project by Himaja, Meghna Nagaraj and Ananya**"
)

st.caption(
    "An experimental flood-risk classification system "
    "using Artificial Intelligence and Quantum Computing."
)

st.divider()


# SIDEBAR
st.sidebar.title("AQUASENSE")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Flood Prediction", "Quantum Analysis", "About Project"]
)


# DASHBOARD
if page == "Dashboard":

    st.header("Project Dashboard")

    st.write(
        "Welcome to AQUASENSE. This platform explores "
        "flood-risk classification using machine learning "
        "and quantum machine learning."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("AI Model", "Random Forest")
    col2.metric("Quantum Model", "QSVC")
    col3.metric("Hardware", "Not Required")

    st.subheader("System Overview")

    st.info(
        "The system analyses rainfall, water level and "
        "water-level rise rate to classify flood risk."
    )

    st.subheader("Project Technologies")

    st.write("""
    - Python
    - Streamlit
    - Scikit-learn
    - Qiskit
    - Pandas
    - Plotly
    """)


# FLOOD PREDICTION
elif page == "Flood Prediction":

    st.header("Flood Risk Prediction")

    st.write(
        "Enter environmental values to estimate the flood-risk category."
    )

    col1, col2 = st.columns(2)

    with col1:
        rainfall = st.number_input(
            "Rainfall (mm)",
            min_value=0.0,
            max_value=500.0,
            value=50.0
        )

        water_level = st.number_input(
            "Water Level (metres)",
            min_value=0.0,
            max_value=10.0,
            value=1.9
        )

    with col2:
        rise_rate = st.number_input(
            "Water Level Rise Rate (cm/hour)",
            min_value=0.0,
            max_value=100.0,
            value=8.0
        )

    if st.button("Predict Flood Risk"):

        try:
            ai_result = predict_flood(
                rainfall,
                water_level,
                rise_rate
            )

            quantum_result = predict_quantum(
                rainfall,
                water_level,
                rise_rate
            )

            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("### Classical AI")
                st.success(f"Risk Category: {ai_result}")

            with col2:
                st.markdown("### Quantum AI")
                st.info(f"Risk Category: {quantum_result}")

            if ai_result == quantum_result:
                st.write("Both models produced the same classification.")
            else:
                st.warning(
                    "The models produced different classifications."
                )

            st.caption(
                "Experimental predictions based on a small synthetic "
                "dataset. Not validated for real-world flood warnings."
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")


# QUANTUM ANALYSIS
elif page == "Quantum Analysis":

    st.header("Quantum Computing Analysis")

    st.write(
        "AQUASENSE uses Qiskit's Quantum Support Vector Classifier "
        "to experiment with quantum machine learning."
    )

    st.subheader("Quantum Model")

    st.write("""
    - Quantum Feature Map: ZZFeatureMap
    - Quantum Kernel: Fidelity Quantum Kernel
    - Classifier: QSVC
    - Execution: Quantum simulator
    """)

    st.info(
        "The quantum classifier is trained using the same "
        "educational flood dataset as the classical model."
    )

    st.subheader("Why Quantum Computing?")

    st.write(
        "Quantum feature maps allow classical input data to be "
        "encoded into quantum states. The quantum kernel can "
        "then be used for classification."
    )


# ABOUT PROJECT
elif page == "About Project":

    st.header("About AQUASENSE")

    st.write("""
    AQUASENSE is an educational project exploring how
    Artificial Intelligence and Quantum Computing can
    be applied to flood-risk classification.

    The project combines a classical machine-learning
    model with a quantum machine-learning experiment.
    """)

    st.subheader("Project Objectives")

    st.write("""
    1. Explore flood-risk classification.
    2. Implement a Random Forest model.
    3. Integrate Qiskit for quantum classification.
    4. Compare classical and quantum model outputs.
    5. Present the results through a simple website.
    """)

    st.subheader("Developed by")

    st.write("""
    **Himaja**

    **Meghna Nagaraj**

    **Ananya**
    """)

    st.caption("AQUASENSE | Academic Project")