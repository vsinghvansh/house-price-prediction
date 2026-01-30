# house-price-prediction
Its a model of code in which it predict the price of the houses.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

#load the data and inspect the data (for null value)

df = pd.read_csv("/Users/vanshsingh/Desktop/html/House_Price_Data.csv")

# Display first 5 rows
print("\nFirst 5 rows of the dataset:")
print(df.head())

# Check for null values
print("\nNull Value Check:")
print(df.isnull().sum())

# Drop nulls if any (Standard practice)
df.dropna(inplace=True)

# step 2: define features (x) and target (y) 

x = df[['Square_Feet']]
y = df['Price']

# step 3: train test

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(X_train, y_train)

# step 4: prediction and evaluation 

y_pred = lr.predict(X_test)

# Calculate Accuracy (R2 Score) and Error (MSE)
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print(f"\nR2 Score (Accuracy): {r2}")
print(f"Mean Squared Error: {mse}")

# Show formula (y = mx + c)
m = lr.coef_[0]
c = lr.intercept_
print(f"Formula: Price = {m:.2f} * Square_Feet + {c:.2f}")

# step 5: visual of the result 

plt.figure(figsize=(10, 6))

# Plot the actual data points (Scatter plot)
sns.scatterplot(x='Square_Feet', y='Price', data=df, color='blue', label='Actual Data', s=100)

# Plot the regression line (The prediction line)
plt.plot(X_test, y_pred, color='red', linewidth=3, label='Regression Line (Prediction)')

plt.title('House Price Prediction (Linear Regression)')
plt.xlabel('Square Feet')
plt.ylabel('Price ($)')
plt.legend()
plt.grid(True)
plt.show()

#after completion 
print("done plotting")
