import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import joblib

# Load data
data = pd.read_excel("Employees.xlsx")

# Features and target
x = data[["Years", "Job Rate"]]
y = data["Annual Salary"]

print(data.columns)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# Train model
lr = LinearRegression()
lr.fit(X_train, y_train)

# Prediction
predslr = lr.predict(X_test)

# Error
mae = mean_absolute_error(y_test, predslr)
print("Mean Absolute Error:", mae)

# Save model
joblib.dump(lr, "linearmodel.pkl")

print("Model saved successfully!")