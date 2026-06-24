import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

data = {
    'Hours': [2.5, 5.1, 3.2, 8.5, 3.5, 1.5, 9.2, 5.5, 8.3, 2.7,
              7.7, 5.9, 4.5, 3.3, 1.1, 8.9, 2.5, 1.9, 6.1, 7.4,
              2.7, 4.8, 3.8, 6.9, 7.8],
    'Score': [21, 47, 27, 75, 30, 20, 88, 60, 81, 25,
              85, 62, 41, 42, 17, 95, 30, 24, 67, 69,
              30, 54, 35, 76, 86]
}

df = pd.DataFrame(data)

X = df[['Hours']]
y = df['Score']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

print("--- TASK 2 OUTPUT ---")
print("Model trained successfully!")
print(f"Training data size: {len(X_train)} samples")
print(f"Testing data size: {len(X_test)} samples")

print("\nModel Parameters:")
print(f"Slope (Coefficient): {model.coef_[0]:.2f}")
print(f"Intercept: {model.intercept_:.2f}")