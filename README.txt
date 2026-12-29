# Student Attendance and Academic Risk Prediction System

## Requirements
- Python 3.10 or later
- Internet connection for the first package installation

## Quick Run (Windows)
1. Extract the ZIP file.
2. Open Command Prompt in the extracted project folder.
3. Install packages:

   `py -3.13 -m pip install -r requirements.txt`

4. Run the application:

   `py -3.13 -m streamlit run app.py`

5. A browser tab opens with the project.

## Dataset columns
- Attendance: attendance percentage
- Assignment_Marks: assignment score (0-100)
- Internal_Marks: internal assessment score (0-100)
- Previous_Marks: previous exam score (0-100)
- Risk_Level: training label (Low Risk / Medium Risk / High Risk)

## Algorithm
RandomForestClassifier from scikit-learn. The app trains the model using an 80/20 train-test split and displays test accuracy.

## Note
The included CSV is a generated sample dataset for demonstration. Replace it with institution-approved, anonymized student data before any real evaluation. The prediction is an academic support indicator, not a definitive judgement about a student.
