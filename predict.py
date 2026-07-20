import pandas as pd
import joblib

# Load the trained model
model = joblib.load("student_pass_model.pkl")

# New student data  

student = pd.DataFrame(
    {
        "Hours" : [5],
        "Attendance" : [80],
        "PreviousMarks" : [75]
    }
)

# Make prediction
prediction = model.predict(student)

if prediction[0] == 1:
    print("prediction: PASS")
else:
    print("prediction: FAIL")    
