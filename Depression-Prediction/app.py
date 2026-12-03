
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# -------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------
st.set_page_config(
    page_title="Depression Analysis",
    page_icon="🧠",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

# -------------------------------------------------
# LOAD TRAINED MODEL FILES
# -------------------------------------------------
@st.cache_resource
def load_files():
    model = joblib.load(BASE_DIR / "Decision Tree.pkl")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    columns = joblib.load(BASE_DIR / "columns.pkl")

    return model, scaler, columns


st.title("🧠 Depression Analysis")
st.subheader("Student Depression Prediction")

st.write(
    "Enter your details below to get a prediction "
    "from the trained Machine Learning model."
)

try:
    model, scaler, columns = load_files()

except Exception as e:
    st.error(f"Unable to load model files: {e}")
    st.stop()


# -------------------------------------------------
# FEATURE VALIDATION
# -------------------------------------------------
if not hasattr(scaler, "feature_names_in_"):
    st.error(
        "Scaler does not contain feature names. "
        "Check how the scaler was trained."
    )
    st.stop()

feature_names = list(scaler.feature_names_in_)

if len(feature_names) != model.n_features_in_:
    st.error("Model and scaler feature mismatch.")
    st.stop()

required_features = [
    "Age",
    "CGPA",
    "Cost_without_study"
]

missing_features = [
    col for col in required_features
    if col not in feature_names
]

if missing_features:
    st.error(f"Missing model features: {missing_features}")
    st.stop()


# -------------------------------------------------
# CATEGORY ENCODING
# -------------------------------------------------
category_columns = {

    "Gender": {
        "Male": "Gender_Male"
    },

    "Family_background": {
        "Middle class": "Family_background_Middle class",
        "Rich class": "Family_background_Rich class",
        "Poor class": "Family_background_Poor class"
    },

    "Relationship_status": {
        "In a Relationship":
            "Relationship_status_In a Relationship",
        "Single": "Relationship_status_Single"
    },

    "Marital_status": {
        "Separated": "Marital_status_Separated",
        "Unmarried": "Marital_status_Unmarried",
        "Married": "Marital_status_Married"
    },

    "Living_style": {
        "Family": "Living_style_Family",
        "Bachleor": "Living_style_Bachleor"
    },

    "friend_circle": {
        "Yes": "friend_circle_Yes",
        "No": "friend_circle_No"
    },

    "Health_condition": {
        "Critical": "Health_condition_Critical",
        "Good": "Health_condition_Good",
        "Normal": "Health_condition_Normal"
    },

    "Home_division": {
        "Chittagong": "Home_division_Chittagong",
        "Dhaka": "Home_division_Dhaka",
        "Khulna": "Home_division_Khulna",
        "Mymensingh": "Home_division_Mymensingh",
        "Rajshahi": "Home_division_Rajshahi",
        "Rangpur": "Home_division_Rangpur",
        "Sylhet": "Home_division_Sylhet"
    }
}


def add_category(row, field, value):

    feature = category_columns.get(field, {}).get(value)

    # Reference category remains zero
    if feature is None:
        return

    if feature not in row:
        raise ValueError(
            f"{feature} not found in trained model features."
        )

    row[feature] = 1


# -------------------------------------------------
# USER INPUT FORM
# -------------------------------------------------
with st.form("student_input_form"):

    st.subheader("Personal and Academic Information")

    c1, c2, c3 = st.columns(3)

    with c1:

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        age = st.number_input(
            "Age",
            min_value=10,
            max_value=100,
            value=21
        )

        family = st.selectbox(
            "Family Background",
            ["Middle class", "Poor class", "Rich class"]
        )

        relationship = st.selectbox(
            "Relationship Status",
            ["In a Relationship", "Single", "Committed"]
        )

    with c2:

        marital = st.selectbox(
            "Marital Status",
            ["Separated", "Married", "Unmarried"]
        )

        living = st.selectbox(
            "Living Style",
            ["Family", "Bachleor"]
        )

        semester = st.selectbox(
            "Current Semester",
            list(range(1, 14))
        )

        cgpa = st.number_input(
            "CGPA",
            min_value=0.0,
            max_value=10.0,
            value=3.0,
            step=0.01,
            format="%.2f"
        )

    with c3:

        friends = st.selectbox(
            "Friend Circle",
            ["No", "Yes"]
        )

        health = st.selectbox(
            "Health Condition",
            ["Critical", "Good", "Normal"]
        )

        cost = st.number_input(
            "Cost Without Study",
            min_value=0.0,
            value=0.0,
            step=100.0
        )

        division = st.selectbox(
            "Home Division",
            [
                "Chittagong",
                "Dhaka",
                "Khulna",
                "Mymensingh",
                "Rajshahi",
                "Rangpur",
                "Sylhet"
            ]
        )

    submitted = st.form_submit_button(
        "Predict",
        use_container_width=True
    )


# -------------------------------------------------
# MODEL PREDICTION
# -------------------------------------------------
if submitted:

    try:

        # Initialize all model features with zero
        input_row = {
            feature: 0 for feature in feature_names
        }

        # Numerical features
        input_row["Age"] = age
        input_row["CGPA"] = cgpa
        input_row["Cost_without_study"] = cost

        # Categorical selections
        selections = {
            "Gender": gender,
            "Family_background": family,
            "Relationship_status": relationship,
            "Marital_status": marital,
            "Living_style": living,
            "friend_circle": friends,
            "Health_condition": health,
            "Home_division": division
        }

        for field, value in selections.items():
            add_category(input_row, field, value)

        # Semester feature
        semester_feature = f"Current_semester_{semester}"

        if semester_feature not in input_row:
            raise ValueError(
                f"{semester_feature} is missing from scaler features."
            )

        input_row[semester_feature] = 1

        # Create DataFrame in exact training feature order
        input_df = pd.DataFrame(
            [input_row],
            columns=feature_names
        )

        # Apply saved scaler
        scaled_data = scaler.transform(input_df)

        # Prediction
        prediction = model.predict(scaled_data)[0]

        st.divider()
        st.subheader("Depression Prediction Result")

        if prediction == 1:
            st.error("⚠️ Prediction: Depressed")

        elif prediction == 0:
            st.success("✅ Prediction: Not Depressed")

        else:
            st.warning(f"Model returned: {prediction}")

        st.caption(
            "This is an educational machine learning prediction, "
            "not a medical diagnosis."
        )

    except Exception as e:

        st.error(f"Prediction Error: {e}")
