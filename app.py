import streamlit as st
import pandas as pd
import joblib

FEATURES = ["pclass", "sex", "age", "fare"]

# Load the trained model
@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


# App title
st.title("🚢 Titanic Survival Prediction")

st.write(
    "Enter passenger details below to predict "
    "the estimated chance of survival."
)

# Passenger inputs
pclass = st.selectbox("Passenger Class", [1, 2, 3])

sex = st.radio("Sex", ["Female", "Male"])

age = st.slider("Age", 1, 80, 30)

fare = st.slider("Fare", 0, 500, 30)

# Prediction button
if st.button("Predict Survival"):

    try:
        model = load_model()

        passenger = pd.DataFrame(
            [[pclass, 1 if sex == "Female" else 0, age, fare]],
            columns=FEATURES
        )

        prediction = model.predict(passenger)[0]

        probability = model.predict_proba(passenger)[0][1]

        st.metric(
            "Estimated Survival Probability",
            f"{probability:.1%}"
        )

        if prediction == 1:
            st.success("The model predicts that the passenger may have survived.")
        else:
            st.warning("The model predicts that the passenger may not have survived.")

    except FileNotFoundError:
        st.error("Model file is missing. Please check model.joblib.")

st.caption(
    "Educational project using the historical Titanic dataset. "
    "Predictions are not historical facts or advice."
)