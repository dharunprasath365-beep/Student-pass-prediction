import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import joblib
data =pd.read_csv("dataset/student.csv")

print("Original Dataset:")
print(data)

data["Pass"] = data["Pass"].map({
    "Yes": 1,
    "No": 0
})

print("\nAfter Converting Pass Column:")
print(data)

X = data[["Hours","Attendance","PreviousMarks"]]

Y = data["Pass"]

print("\nFeature (X):")
print(X)

print("\nTarget (Y):")
print(Y)

X_train,X_test,Y_train,Y_test = train_test_split(
    X,
    Y,
    test_size = 0.2,
    random_state = 42
)

print("\nTraining Features:")
print(X_train)

print("\nTesting Features:")
print(X_test)

print("\nTraining Target:")
print(Y_train)

print("\nTesting Target:")
print(Y_test)

# Create the Decision Tree Classifier model

model = DecisionTreeClassifier(random_state = 42)

# Train the model

model.fit(X_train,Y_train)

print("\nModel Trained Successfully!")

# Predict using the test data

Y_pred = model.predict(X_test)

print("\nActual Values:")
print(Y_test.values)

print("\nPredicted Values:")
print(Y_pred)

accuracy = accuracy_score(Y_test,Y_pred)

print(f"\nAccuracy:{accuracy * 100:.2f}%")

joblib.dump(model,"student_pass_model.pkl")

print("\nModel saved as 'student_pass_model.pkl'")