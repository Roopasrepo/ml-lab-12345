# Roll number: 12345
# Lab: Machine Learning
# Experiment: 4
# Saved on: 30 Dec 2026, 2:47 pm

import numpy as np

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression

from sklearn.metrics import mean_squared_error, r2_score

# Sample dataset

X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).reshape(-1, 1)

y = np.array([2, 4, 5, 4, 5, 7, 8, 8, 10, 12])

# Split dataset into training and testing data

X_train, X_test, y_train, y_test = train_test_split(

X, y, test_size=0.2, random_state=42

)

# Create Linear Regression model

model = LinearRegression()

# Train the model

model.fit(X_train, y_train)

# Predict test data

y_pred = model.predict(X_test)

# Display results

print("Intercept:", model.intercept_)

print("Slope:", model.coef_[0])

print("Mean Squared Error:", mean_squared_error(y_test, y_pred))

print("R2 Score:", r2_score(y_test, y_pred))

# Visualization

plt.scatter(X, y, color="blue", label="Actual Data")

plt.plot(

X,

model.predict(X),

color="red",

label="Regression Line"

)

plt.title("Simple Linear Regression")

plt.xlabel("X (Independent Variable)")

plt.ylabel("Y (Dependent Variable)")

plt.legend()

plt.show()

