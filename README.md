# MACHINE-LEARNING-PROJECT-
"""
STUDENT MARKS PREDICTION SYSTEM
Group 1 | Roll Nos. 1, 2

Install dependencies:
    python -m pip install pandas matplotlib scikit-learn

Run:
    python student_marks_prediction.py

Dataset:
    student_marks.csv (included in this project)

Note:
    The included CSV contains illustrative/sample academic data.
    Replace it with authorised real data for a real evaluation.
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load the dataset
data = pd.read_csv("student_marks.csv")

# 2. Select input features and target
features = [
    "Study_Hours",
    "Attendance_Percentage",
    "Previous_Performance",
    "Extra_Activity"
]
X = data[features]
y = data["Final_Marks"]

# 3. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 4. Create and train the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Predict marks for test data
y_pred = model.predict(X_test)

# 6. Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("\n===== STUDENT MARKS PREDICTION SYSTEM =====")
print("Training records:", len(X_train))
print("Testing records :", len(X_test))
print(f"MAE  : {mae:.2f}")
print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R2   : {r2:.3f}")

# 7. Display actual and predicted marks
comparison = pd.DataFrame({
    "Actual_Marks": y_test.values,
    "Predicted_Marks": y_pred.round(2)
})
print("\nActual vs Predicted Marks:")
print(comparison.to_string(index=False))

# 8. Take student details and predict marks
print("\nEnter details to predict a student's marks:")
try:
    study_hours = float(input("Study hours per day: "))
    attendance = float(input("Attendance percentage (0-100): "))
    previous = float(input("Previous performance (0-100): "))
    extra = int(input("Extra activity (1 = Yes, 0 = No): "))

    if not (0 <= attendance <= 100 and 0 <= previous <= 100):
        raise ValueError("Attendance and previous performance must be between 0 and 100.")
    if study_hours < 0 or extra not in (0, 1):
        raise ValueError("Study hours must be non-negative and extra activity must be 0 or 1.")

    new_student = pd.DataFrame([{
        "Study_Hours": study_hours,
        "Attendance_Percentage": attendance,
        "Previous_Performance": previous,
        "Extra_Activity": extra
    }])
    predicted_marks = model.predict(new_student)[0]
    predicted_marks = max(0, min(100, predicted_marks))
    print(f"\nPredicted final marks: {predicted_marks:.2f} / 100")
except ValueError as error:
    print("Invalid input:", error)

# 9. Plot actual marks against predicted marks
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")
plt.title("Actual vs Predicted Student Marks")
plt.grid(True)
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=150)
plt.show()

# 10. Plot feature importance-like coefficients from linear regression
plt.figure(figsize=(8, 5))
plt.bar(features, model.coef_)
plt.xlabel("Input Features")
plt.ylabel("Learned Coefficient")
plt.title("Linear Regression Model Coefficients")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig("model_coefficients.png", dpi=150)
plt.show()

