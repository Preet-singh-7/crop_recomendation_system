"""
Crop Recommendation - Model Training
Run this FIRST to train and save the model.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# ── 1. Load Dataset ──────────────────────────────────────────────────────────
df = pd.read_csv("Crop_recommendation.csv")
print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Crops: {sorted(df['label'].unique().tolist())}\n")

# ── 2. Prepare Features & Labels ─────────────────────────────────────────────
X = df.drop("label", axis=1)   # N, P, K, temperature, humidity, ph, rainfall
y = df["label"]

# ── 3. Train / Test Split ─────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)


# ── 4. Train Random Forest ────────────────────────────────────────────────────
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ── 5. Evaluate ───────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"✅ Model Accuracy: {acc * 100:.2f}%\n")
print(classification_report(y_test, y_pred))

# ── 6. Save Model ─────────────────────────────────────────────────────────────
joblib.dump(model, "crop_model.pkl")
print("✅ Model saved as crop_model.pkl")
