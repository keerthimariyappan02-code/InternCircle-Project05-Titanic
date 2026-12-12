
      import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Titanic Survival Prediction")

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.title("🚢 Titanic Survival Prediction")
st.write("Predict the survival chance of a Titanic passenger.")

pclass = st.selectbox("Ticket Class", [1, 2, 3])
sex = st.radio("Sex", ["Female", "Male"])
age = st.slider("Age", 1, 80, 30)
fare = st.slider("Fare", 0, 500, 30)

if st.button("Predict Survival"):
    try:
        model = load_model()

        passenger = pd.DataFrame(
            [[pclass, age, fare, 1 if sex == "Male" else 0]],
            columns=["pclass", "age", "fare", "sex_male"]
        )

        chance = model.predict_proba(passenger)[0][1]

        st.metric("Survival Probability", f"{chance:.1%}")

        if chance >= 0.5:
            st.success("Higher predicted chance of survival!")
        else:
            st.warning("Lower predicted chance of survival.")

        st.caption("Educational project using the Titanic dataset.")

    except FileNotFoundError:
        st.error("Model file is missing. Please add model.joblib.")