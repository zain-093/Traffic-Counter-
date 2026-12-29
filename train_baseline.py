
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# AI assisted - ChatGPT - 28 December 2026

# Load extracted HOG features and labels
X = np.load("features/X_features.npy")
y = np.load("features/y_labels.npy")

print("Feature dataset shape:", X.shape)
print("Labels shape:", y.shape)

# Divide data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# Create baseline SVM model
model = make_pipeline(
    StandardScaler(),
    LinearSVC(random_state=42, max_iter=10000)
)

# Train the model
print("\nTraining baseline SVM model...")
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\n========== BASELINE MODEL RESULTS ==========")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save trained model
joblib.dump(model, "models/baseline_svm.pkl")

print("\nModel saved: models/baseline_svm.pkl")
print("============================================")
