import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import textwrap

# ---------------------------------------------------------
# Page setup
# ---------------------------------------------------------
st.set_page_config(
    page_title="Student Depression Prediction",
    page_icon="🧠",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE_DIR / "Decision Tree.pkl")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    original_columns = joblib.load(BASE_DIR / "columns.pkl")
    return model, scaler, original_columns

st.title("🧠 Student Depression Prediction")
st.write(
    "Enter the student's information below and select **Predict**. "
    "This tool is an educational machine-learning demonstration, not a medical diagnosis.")

# ---------------------------------------------------------
# Developer Profile
# ---------------------------------------------------------


# ---------------------------------------------------------
# Developer Profile
# ---------------------------------------------------------


st.html("""
<style>
.developer-card {
    background: linear-gradient(135deg, #172554, #263b59);
    padding: 24px;
    border-radius: 16px;
    color: white;
    margin: 20px 0;
    border: 1px solid #475569;
}
.developer-card h2 {
    color: white;
    margin-bottom: 5px;
}
.developer-card h3 {
    color: white;
}
.developer-card p {
    color: #dbeafe;
}
.profile-links a {
    display: inline-block;
    color: white !important;
    text-decoration: none;
    padding: 9px 16px;
    margin: 5px 8px 0 0;
    border: 1px solid #93c5fd;
    border-radius: 8px;
    font-weight: 600;
}
.profile-links a:hover {
    background: #334155;
}
</style>

<div class="developer-card">
    <h2>👨‍💻 Developed by Shariq Ahmed</h2>

    <p>
        Python Developer | Data Scientist |
        Machine Learning | Deep Learning
    </p>

    <hr style="border-color:#64748b;">

    <h3>About the Creator</h3>

    <p>
        I designed and developed this Student Depression
        Prediction project using Python, Machine Learning,
        Pandas, Scikit-learn and Streamlit, with the support
        of AI-assisted development tools.
        This project is for educational purposes only,
        not medical diagnosis.
    </p>

    <p>
        My goal is to apply data science and machine learning
        to real-world problems and continuously improve
        my technical skills.
    </p>

    <div class="profile-links">
        <a href="https://github.com/Shariqqqq"
           target="_blank" rel="noopener noreferrer">
           🐙 GitHub Profile
        </a>

        <a href="https://www.linkedin.com/in/shariq-ahmed0/"
           target="_blank" rel="noopener noreferrer">
           💼 LinkedIn Profile
        </a>
    </div>
</div>
""")

# Exact raw input columns saved in the user's columns.pkl
EXPECTED_RAW_COLUMNS = [
    "Gender", "Age", "Family_background", "Relationship_status",
    "Marital_status", "Living_style", "Current_semester", "CGPA",
    "friend_circle", "Health_condition", "Cost_without_study", "Home_division"
]

# Exact one-hot encoded feature names and order found in scaler.pkl.
FEATURE_NAMES = [
    "Age", "CGPA", "Cost_without_study", "Gender_Male",
    "Family_background_Middle class", "Family_background_Rich class",
    "Relationship_status_In a Relationship", "Relationship_status_Single",
    "Marital_status_Separated", "Marital_status_Unmarried",
    "Living_style_Family",
    "Current_semester_1", "Current_semester_2", "Current_semester_3",
    "Current_semester_4", "Current_semester_5", "Current_semester_6",
    "Current_semester_7", "Current_semester_8", "Current_semester_9",
    "Current_semester_10", "Current_semester_11", "Current_semester_12",
    "Current_semester_13", "friend_circle_Yes",
    "Health_condition_Critical", "Health_condition_Good",
    "Health_condition_Normal",
    "Home_division_Chittagong", "Home_division_Dhaka",
    "Home_division_Khulna", "Home_division_Mymensingh",
    "Home_division_Rajshahi", "Home_division_Rangpur",
    "Home_division_Sylhet"
]

try:
    model, scaler, original_columns = load_artifacts()
except Exception as exc:
    st.error(f"Could not load model files: {exc}")
    st.info(
        "Keep app.py, Decision Tree.pkl, scaler.pkl and columns.pkl "
        "together in the same project folder."
    )
    st.stop()

# Validate saved artifacts against the exact features used during training.
if list(original_columns) != EXPECTED_RAW_COLUMNS:
    st.error("columns.pkl does not match the expected original input columns.")
    st.stop()

if not hasattr(scaler, "feature_names_in_"):
    st.error("The saved scaler does not contain feature names. Please check the training artifacts.")
    st.stop()

if list(scaler.feature_names_in_) != FEATURE_NAMES:
    st.error("The feature order in scaler.pkl differs from the app. Prediction stopped to prevent incorrect results.")
    st.stop()

if getattr(model, "n_features_in_", None) != len(FEATURE_NAMES):
    st.error(
        f"Model expects {getattr(model, 'n_features_in_', 'unknown')} features, "
        f"but the app prepares {len(FEATURE_NAMES)}."
    )
    st.stop()

# ---------------------------------------------------------
# Input form - categories match the notebook's get_dummies()
# with drop_first=True.
# ---------------------------------------------------------
with st.form("student_prediction_form"):
    st.subheader("Personal and academic information")
    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        age = st.number_input("Age", min_value=17, max_value=28, value=22, step=1)
        family = st.selectbox(
            "Family background",
            ["Lower Middle class", "Middle class", "Rich class"]
        )
        relationship = st.selectbox(
            "Relationship status",
            ["Complicated", "In a Relationship", "Single"]
        )

    with col2:
        marital = st.selectbox(
            "Marital status",
            ["Married", "Separated", "Unmarried"]
        )
        living = st.selectbox("Living style", ["Bachelor", "Family"])
        semester = st.selectbox("Current semester", list(range(0, 14)), index=5)
        cgpa = st.number_input(
            "CGPA", min_value=2.25, max_value=4.0, value=3.40,
            step=0.01, format="%.2f"
        )

    with col3:
        friends = st.selectbox("Friend circle", ["No", "Yes"])
        health = st.selectbox(
            "Health condition",
            ["Abnormal", "Critical", "Good", "Normal"]
        )
        cost = st.number_input(
            "Cost without study", min_value=0, max_value=32000,
            value=10000, step=100
        )
        division = st.selectbox(
            "Home division",
            [
                "Barisal", "Chittagong", "Dhaka", "Khulna",
                "Mymensingh", "Rajshahi", "Rangpur", "Sylhet"
            ]
        )

    submitted = st.form_submit_button("Predict", use_container_width=True)

if submitted:
    # Start with the exact saved scaler feature order. This is the same
    # reference-category logic produced by pandas.get_dummies(drop_first=True).
    row = {name: 0 for name in FEATURE_NAMES}

    # Numeric inputs
    row["Age"] = age
    row["CGPA"] = cgpa
    row["Cost_without_study"] = cost

    # One-hot inputs: the first/reference category in each group stays all-zero.
    if gender == "Male":
        row["Gender_Male"] = 1

    if family == "Middle class":
        row["Family_background_Middle class"] = 1
    elif family == "Rich class":
        row["Family_background_Rich class"] = 1

    if relationship == "In a Relationship":
        row["Relationship_status_In a Relationship"] = 1
    elif relationship == "Single":
        row["Relationship_status_Single"] = 1

    if marital == "Separated":
        row["Marital_status_Separated"] = 1
    elif marital == "Unmarried":
        row["Marital_status_Unmarried"] = 1

    if living == "Family":
        row["Living_style_Family"] = 1

    if semester != 0:
        row[f"Current_semester_{semester}"] = 1

    if friends == "Yes":
        row["friend_circle_Yes"] = 1

    if health == "Critical":
        row["Health_condition_Critical"] = 1
    elif health == "Good":
        row["Health_condition_Good"] = 1
    elif health == "Normal":
        row["Health_condition_Normal"] = 1

    if division != "Barisal":
        row[f"Home_division_{division}"] = 1

    # Preserve the exact feature order used when fitting the scaler/model.
    input_df = pd.DataFrame([row], columns=FEATURE_NAMES)

    try:
        scaled_input = scaler.transform(input_df)
        prediction = int(model.predict(scaled_input)[0])

        st.divider()
        st.subheader("Prediction result")

        if prediction == 1:
            st.error("Model prediction: Depression = Yes")
        else:
            st.success("Model prediction: Depression = No")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(scaled_input)[0]
            class_to_probability = {
                int(label): float(prob)
                for label, prob in zip(model.classes_, probabilities)
            }
            yes_probability = class_to_probability.get(1, 0.0)
            no_probability = class_to_probability.get(0, 0.0)

            left, right = st.columns(2)
            left.metric("Model score — Yes", f"{yes_probability * 100:.1f}%")
            right.metric("Model score — No", f"{no_probability * 100:.1f}%")
            st.caption(
                "These percentages are model scores, not a clinical assessment "
                "or a measure of an individual's actual mental-health status."
            )

    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

st.divider()
st.caption(
    "For learning and demonstration only. This prediction cannot diagnose depression "
    "or replace assessment by a qualified mental-health professional."
)
