# Roll number: 12345
# Lab: Machine Learning
# Experiment: 3
# Saved on: 30 Dec 2026, 2:45 pm

# Pandas

import pandas as pd

# Load data

data = {

'Name': ['Alice', 'Bob', 'Charlie'],

'Age': [25, 30, 35],

'Score': [85, 90, 95]

}

df = pd.DataFrame(data)

# Basic operations

print(df.describe()) # Summary statistics

print(df['Age'].mean()) # Mean age

df['Score'] += 5 # Add 5 to all scores

print(df)

# Matplotlib

import matplotlib.pyplot as plt

# Example data

x = [1, 2, 3, 4, 5]

y = [2, 4, 6, 8, 10]

# Create a line plot

plt.plot(x, y, label="Linear Growth", color="blue", marker="o")

plt.title("Example Plot")

plt.xlabel("X-axis")

plt.ylabel("Y-axis")

plt.legend()

plt.show()

