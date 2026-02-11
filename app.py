import streamlit as st
import pickle
import numpy as np
from src.recommendation import generate_recommendation

model = pickle.load(open("model.pkl", "rb"))

st.title("🎓 AI-Powered Virtual Teaching Assistant")
st.write("Enter student details to predict performance.")

studytime = st.slider("Study Time (1-4)", 1, 4)
absences = st.number_input("Absences", 0, 50)
G1 = st.slider("First Grade (0-20)", 0, 20)
G2 = st.slider("Second Grade (0-20)", 0, 20)

avg_previous = (G1 + G2) / 2
study_efficiency = avg_previous / (studytime + 1)
high_absence = 1 if absences > 10 else 0

input_data = np.array([[studytime, absences, G1, G2,
                        avg_previous, study_efficiency,
                        high_absence]])

if st.button("Predict Performance"):

    prediction = model.predict(input_data)[0]

    performance_map = {
        0: "Weak",
        1: "Average",
        2: "Good",
        3: "Excellent"
    }

    st.subheader(f"Predicted Performance: {performance_map[prediction]}")

    recommendations = generate_recommendation(
        studytime, absences, avg_previous, prediction
    )

    st.subheader("Recommendations:")
    for rec in recommendations:
        st.write("•", rec)
