import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Student Academic Risk Prediction", page_icon="🎓", layout="wide")
st.title("🎓 Student Attendance and Academic Risk Prediction")
st.write("Machine Learning Mini Project | Random Forest Classifier")

@st.cache_data
def load_data():
    return pd.read_csv("student_data.csv")

data = load_data()
features = ["Attendance", "Assignment_Marks", "Internal_Marks", "Previous_Marks"]
X = data[features]
y = data["Risk_Level"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
accuracy = accuracy_score(y_test, model.predict(X_test))

m1, m2, m3 = st.columns(3)
m1.metric("Total Students", len(data))
m2.metric("Model Accuracy", f"{accuracy * 100:.1f}%")
m3.metric("Algorithm", "Random Forest")

st.subheader("Student Dataset")
st.dataframe(data, use_container_width=True)

st.subheader("Predict Academic Risk")
with st.form("prediction_form"):
    c1, c2 = st.columns(2)
    with c1:
        attendance = st.slider("Attendance (%)", 0, 100, 75)
        assignment = st.slider("Assignment Marks", 0, 100, 70)
    with c2:
        internal = st.slider("Internal Marks", 0, 100, 65)
        previous = st.slider("Previous Exam Marks", 0, 100, 60)
    submitted = st.form_submit_button("Predict Risk")

if submitted:
    student = pd.DataFrame([[attendance, assignment, internal, previous]], columns=features)
    prediction = model.predict(student)[0]
    probabilities = model.predict_proba(student)[0]
    st.markdown("### Prediction Result")
    if prediction == "High Risk":
        st.error("High Risk – Student may need immediate academic support.")
    elif prediction == "Medium Risk":
        st.warning("Medium Risk – Student may need monitoring and guidance.")
    else:
        st.success("Low Risk – Student is currently performing well.")
    st.write("Prediction confidence:")
    st.write(f"{max(probabilities) * 100:.1f}%")

st.subheader("Risk Category Summary")
st.bar_chart(data["Risk_Level"].value_counts())
st.caption("Educational demonstration only. Predictions depend on the sample training dataset.")
