from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

iris = load_iris()

X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

knn = KNeighborsClassifier(n_neighbors=3)

knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

accuracy = knn.score(X_test, y_test)

print("--- KNN CLASSIFICATION OUTPUT ---")
print("Model trained successfully!")
print(f"Training data size: {len(X_train)} samples")
print(f"Testing data size: {len(X_test)} samples")
print(f"Test Accuracy: {accuracy * 100:.2f}%")

sample = [[5.1, 3.5, 1.4, 0.2]]
prediction = knn.predict(sample)

print("Predicted Class:", prediction[0])
print("Flower Name:", iris.target_names[prediction[0]])