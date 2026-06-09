# Disease Prediction from Medical Data
# CodeAlpha Machine Learning Internship
# Author: Your Name

import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Create results folder
os.makedirs("results", exist_ok=True)

print("=" * 60)
print("DISEASE PREDICTION USING MACHINE LEARNING")
print("=" * 60)

# Load dataset
data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

print("\nDataset Shape:", X.shape)
print("Target Classes:", data.target_names)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Feature Scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=5000),
    "Support Vector Machine": SVC(),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
}

best_model = None
best_accuracy = 0
best_name = ""

print("\nTraining Models...\n")

for name, model in models.items():

    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, predictions)

    print(f"{name}")
    print("-" * 40)
    print(f"Accuracy: {accuracy:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print()

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_name = name

print("=" * 60)
print(f"Best Model: {best_name}")
print(f"Best Accuracy: {best_accuracy:.4f}")
print("=" * 60)

# Confusion Matrix
best_predictions = best_model.predict(X_test_scaled)

cm = confusion_matrix(y_test, best_predictions)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=data.target_names
)

disp.plot()

plt.title(f"Confusion Matrix - {best_name}")
plt.savefig("results/confusion_matrix.png")
plt.show()

print("\nConfusion matrix saved in results folder.")