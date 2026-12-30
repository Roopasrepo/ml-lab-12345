# Roll number: 12345
# Lab: Machine Learning
# Experiment: 5
# Saved on: 30 Dec 2026, 2:51 pm

import numpy as np

import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression

from sklearn.metrics import mean_squared_error, r2_score

# Dataset

data = {

"Size_sqft": [1500, 1700, 1800, 2400, 3000, 3500, 2200, 2800, 3200, 4000],

"Bedrooms": [3, 4, 3, 5, 4, 5, 3, 4, 5, 6],

"Age_years": [10, 15, 20, 5, 8, 3, 12, 7, 6, 2],

"Price": [400000, 450000, 420000, 600000, 700000,

800000, 500000, 650000, 750000, 900000]

}

# Create DataFrame

df = pd.DataFrame(data)

print(df)

# Features and target

X = df[["Size_sqft", "Bedrooms", "Age_years"]]

y = df["Price"]

# Split dataset

X_train, X_test, y_train, y_test = train_test_split(

X, y,

test_size=0.3,

random_state=42

)

# Create model

model = LinearRegression()

# Train model

model.fit(X_train, y_train)

# Prediction

y_pred = model.predict(X_test)

# Evaluation

print("\nIntercept:", model.intercept_)

print("Coefficients:", model.coef_)

print("Mean Squared Error:", mean_squared_error(y_test, y_pred))

print("R2 Score:", r2_score(y_test, y_pred))

# Predict new house price

new_house = pd.DataFrame({

"Size_sqft": [2000],

"Bedrooms": [4],

"Age_years": [10]

})

prediction = model.predict(new_house)

print("\nPredicted House Price: $", round(prediction[0], 2))

