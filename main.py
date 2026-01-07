# Import necessary libraries
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Generate a small dataset for testing
np.random.seed(42)
X = np.random.rand(100, 1) * 10  # Feature: random numbers between 0 and 10
y = 2.5 * X + np.random.randn(100, 1) * 2  # Target: linear relationship with noise

# Convert to a DataFrame
data = pd.DataFrame(data=np.hstack((X, y)), columns=["Feature", "Target"])

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(data[["Feature"]], data["Target"], test_size=0.2, random_state=42)

# Create a Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions and calculate the mean squared error
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)

print(f"Mean Squared Error of the model: {mse:.2f}")
