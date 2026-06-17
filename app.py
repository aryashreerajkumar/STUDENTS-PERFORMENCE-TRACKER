import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("student_data.csv")

# Features and target
X = data[['Attendance', 'StudyHours', 'AssignmentScore', 'PreviousMarks']]
y = data['FinalMarks']

# Train model
model = LinearRegression()
model.fit(X, y)

# Streamlit UI
st.title("Student Performance Tracker")

attendance = st.number_input("Attendance", min_value=0, max_value=100, value=80)
hours = st.number_input("Study Hours", min_value=0, max_value=24, value=3)
assignment = st.number_input("Assignment Score", min_value=0, max_value=100, value=75)
previous = st.number_input("Previous Marks", min_value=0, max_value=100, value=70)

if st.button("Predict"):
    result = model.predict([[attendance, hours, assignment, previous]])

    st.success(f"Predicted Marks: {result[0]:.2f}")

    if result[0] >= 85:
        st.write("Performance: Excellent")
    elif result[0] >= 70:
        st.write("Performance: Good")
    elif result[0] >= 50:
        st.write("Performance: Average")
    else:
        st.write("Performance: Needs Improvement")