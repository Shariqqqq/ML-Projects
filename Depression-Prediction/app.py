import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ---------------------------------------------------------
# FILES: Keep all 3 .pkl files in the same folder as app.py
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_files():
    model = joblib.load(BASE_DIR / "Decision Tree.pkl")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    columns = joblib.load(BASE_DIR / "columns.pkl")
    return model, scaler, columns

st.set_page_config(
    page_title="Depression Analysis",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Depression Analysis")
st.markdown("### Student Depression Prediction")
st.write(
    "Enter the details below and click **Predict** to get the output from "
    "the trained Decision Tree model."
)

try:
    model, scaler, columns = load_files()
except Exception as e:
    st.error(f"Unable to load model files: {e}")
    st.info(
        "Check that app.py, Decision Tree.pkl, scaler.pkl and columns.pkl "
        "are all in the same folder. Use the supplied requirements.txt."
    )
    st.stop()

# Confirm that the model and scaler match.
feature_names = list(scaler.feature_names_in_)
if len(feature_names) != model.n_features_in_:
    st.error(
        f"Model/scaler mismatch: model expects {model.n_features_in_} "
        f"features but scaler has {len(feature_names)}."
    )
    st.stop()

# The uploaded columns.pkl contains these 12 original columns.
expected_columns = [
    "Gender", "Age", "Family_background", "Relationship_status",
    "Marital_status", "Living_style", "Current_semester", "CGPA",
    "friend_circle", "Health_condition", "Cost_without_study", "Home_division"
]
if list(columns) != expected_columns:
    st.warning(
        "The columns.pkl column order differs from the expected order. "
        "The app will still use the scaler's saved feature order."
    )

# One-hot columns present in scaler.pkl. The reference option means all-zero
# for that category group; its real-world category name must be checked
# against the original training dataset/preprocessing code.
category_columns = {
    "Gender": {
        "Male": "Gender_Male",
        "Female": "Gender_Female"
    },
    "Family_background": {
        "Middle class": "Family_background_Middle class",
        "Rich class": "Family_background_Rich class",
        "Poor class": "Family_background_Poor class"
    },
    "Relationship_status": {
        "In a Relationship": "Relationship_status_In a Relationship",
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

def add_category(row, field, selected_value):
    """Set the matching one-hot feature to 1; reference category stays 0."""
    feature = category_columns.get(field, {}).get(selected_value)
    if feature:
        if feature not in row:
            raise ValueError(f"Feature '{feature}' is not present in scaler.pkl")
        row[feature] = 1

with st.form("student_input_form"):
    st.subheader("Personal and academic information")
    c1, c2, c3 = st.columns(3)

    with c1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        age = st.number_input("Age", min_value=10, max_value=100, value=21, step=1)
        family = st.selectbox(
            "Family background",
            ["Middle class", "Poor class", "Rich class"]
        )
        relationship = st.selectbox(
            "Relationship status",
            [ "In a Relationship", "Single", "Committed"]
        )

    with c2:
        marital = st.selectbox(
            "Marital status",
            ["Separated", "Married", "Unmarried"]
        )
        living = st.selectbox(
            "Living style",
            ["Family", "Bachleor"]
        )
        semester = st.selectbox("Current semester", list(range(1, 14)))
        cgpa = st.number_input(
            "CGPA", min_value=0.0, max_value=10.0, value=3.0,
            step=0.01, format="%.2f"
        )

    with c3:
        friends = st.selectbox("Friend circle", ["No", "Yes"])
        health = st.selectbox(
            "Health condition",
            ["Critical", "Good", "Normal"]
        )
        cost = st.number_input(
            "Cost without study", min_value=0.0, value=0.0, step=100.0
        )
        division = st.selectbox(
            "Home division",
            [
                "Chittagong", "Dhaka", "Khulna", "Mymensingh",
                "Rajshahi", "Rangpur", "Sylhet"
            ]
        )

    submitted = st.form_submit_button("Predict", use_container_width=True)


if submitted:
    try:
        input_row = {feature: 0 for feature in feature_names}

        input_row["Age"] = age
        input_row["CGPA"] = cgpa
        input_row["Cost_without_study"] = cost

        selections = {
            "Gender": "Male" if gender == "Male" else "Female",
            "Family_background": family,
            "Relationship_status": relationship,
            "Marital_status": marital,
            "Living_style": living,
            "friend_circle": "Yes" if friends == "Yes" else "No",
            "Health_condition": health,
            "Home_division": division
        }

        for field, value in selections.items():
            add_category(input_row, field, value)

        semester_feature = f"Current_semester_{semester}"
        input_row[semester_feature] = 1

        input_df = pd.DataFrame(
            [[input_row[name] for name in feature_names]],
            columns=feature_names
        )

        scaled_data = scaler.transform(input_df)

        prediction = model.predict(scaled_data)[0]

        st.divider()
        st.subheader("Depression Analysis Result")

        if prediction == 1:
            st.error("Depressed")
        else:
            st.success("Not Depressed")

    except Exception as e:
        st.error(f"Prediction Error: {e}")


