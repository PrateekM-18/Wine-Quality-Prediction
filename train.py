# -*- coding: utf-8 -*-
"""
Created on Sun Oct 18 14:49:07 2026

@author: Prateek
"""

import matplotlib

matplotlib.use("Agg")


import joblib
import sklearn
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# Project Directory
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"


print("Wine Quality Prediction project started!")


red_df = pd.read_csv(DATA_DIR / "winequality-red.csv", sep=";")

white_df = pd.read_csv(DATA_DIR / "winequality-white.csv", sep=";")


#RED WINE DATASET

print("RED WINE DATASET")
print("Shape:", red_df.shape)
print(red_df.head())
print("\nMissing values:")
print(red_df.isnull().sum())
print("\nQuality distribution:")
print(red_df["quality"].value_counts().sort_index())

#WHITE WINE DATASET

print("\nWHITE WINE DATASET")
print("\nShape:", white_df.shape)
print(white_df.head())
print("\nQuality distribution:")
print(white_df["quality"].value_counts().sort_index())



# Begin with red wine for our first model
df = red_df.copy()

# ==========================================
# DATA CLEANING BEFORE MODEL TRAINING
# ==========================================

# Check duplicate records
print("\nDuplicate records before cleaning:", df.duplicated().sum())

# Remove exact duplicate rows
df = df.drop_duplicates().reset_index(drop=True)

print("Dataset shape after removing duplicates:", df.shape)
print("Duplicate records after cleaning:", df.duplicated().sum())

print("\nDataset loaded. Ready for EDA!")



# ==========================================
# DATASET OVERVIEW
# ==========================================

print("\nDataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nStatistical summary:")
print(df.describe().round(2))

print("\nMissing values:")
print(df.isnull().sum().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())



# Quality score distribution
plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="quality")

plt.title("Distribution of Red Wine Quality")
plt.xlabel("Quality Score")
plt.ylabel("Number of Wine Samples")
plt.tight_layout()
plt.show()



# Correlation heatmap
plt.figure(figsize=(12, 8))

correlation = df.corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Heatmap - Red Wine Dataset")
plt.tight_layout()
plt.show()

# Features most correlated with quality
print("\nCorrelation with quality:")
print(
    correlation["quality"]
    .drop("quality")
    .sort_values(ascending=False)
)



# Alcohol vs quality
plt.figure(figsize=(8, 5))

sns.boxplot(data=df, x="quality", y="alcohol")

plt.title("Alcohol Content vs Wine Quality")
plt.tight_layout()
plt.show()

# Volatile acidity vs quality
plt.figure(figsize=(8, 5))

sns.boxplot(data=df, x="quality", y="volatile acidity")

plt.title("Volatile Acidity vs Wine Quality")
plt.tight_layout()
plt.show()


#Preparing data for ML


# ==========================================
# DATA CLEANING BEFORE MODEL TRAINING
# ==========================================

# Check duplicate records
print("\nDuplicate records before cleaning:", df.duplicated().sum())

# Remove exact duplicate rows
df = df.drop_duplicates().reset_index(drop=True)

print("Dataset shape after removing duplicates:", df.shape)
print("Duplicate records after cleaning:", df.duplicated().sum())


# ==========================================
# PREPARING DATA FOR REGRESSION
# ==========================================

# Input features
X = df.drop(columns=["quality"])

# Target variable
y = df["quality"]

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])
print("Number of features:", X_train.shape[1])



# ==========================================
# STEP 4: LINEAR REGRESSION MODEL
# ==========================================

from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Create the model
lr_model = LinearRegression()

# Train the model
lr_model.fit(X_train, y_train)

print("\nLinear Regression Model Trained Successfully!")

# Predict quality on test data
lr_predictions = lr_model.predict(X_test)

# Evaluate the model
lr_mae = mean_absolute_error(y_test, lr_predictions)

lr_mse = mean_squared_error(y_test, lr_predictions)

lr_rmse = np.sqrt(lr_mse)

lr_r2 = r2_score(y_test, lr_predictions)

# Display results
print("\n===== LINEAR REGRESSION RESULTS =====")

print("MAE:", round(lr_mae, 4))
print("MSE:", round(lr_mse, 4))
print("RMSE:", round(lr_rmse, 4))
print("R2 Score:", round(lr_r2, 4))

# Compare actual and predicted values
results = pd.DataFrame({
    "Actual Quality": y_test.values,
    "Predicted Quality": lr_predictions
})

print("\nSample Predictions:")
print(results.head(10))




# Actual vs Predicted Plot

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    lr_predictions,
    alpha=0.6
)

# Ideal prediction line
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)

plt.xlabel("Actual Wine Quality")
plt.ylabel("Predicted Wine Quality")

plt.title("Linear Regression: Actual vs Predicted")

plt.tight_layout()
plt.show()


## RANDOM FOREST MODEL


# Step 1: Import Random Forest
from sklearn.ensemble import RandomForestRegressor

# Step 2: Create the model
rf_model = RandomForestRegressor(
    n_estimators = 100,
    random_state = 42,
    n_jobs = 1
)

# Step 3: Train the model
rf_model.fit(X_train, y_train)

print("\nRandom Forest Model Trained Successfully!")

# Step 4: Make predictions
rf_predictions = rf_model.predict(X_test)

# Step 5: Evaluate the model
rf_mae = mean_absolute_error(y_test, rf_predictions)
rf_mse = mean_squared_error(y_test, rf_predictions)
rf_rmse = np.sqrt(rf_mse)
rf_r2 = r2_score(y_test, rf_predictions)

print("\n===== RANDOM FOREST RESULTS =====")
print("MAE:", round(rf_mae, 4))
print("MSE:", round(rf_mse, 4))
print("RMSE:", round(rf_rmse, 4))
print("R2 Score:", round(rf_r2, 4))



comparison = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "MAE": [lr_mae, rf_mae],
    "RMSE": [lr_rmse, rf_rmse],
    "R2 Score": [lr_r2, rf_r2]
})

print("\n===== MODEL COMPARISON =====")
print(comparison.round(4))


# Step 1: Create quality categories

def categorize_quality(score):
    if score <= 5:
        return "Low"
    elif score == 6:
        return "Medium"
    else:
        return "High"

# Step 2: Convert numerical quality into categories
y_class = df["quality"].apply(categorize_quality)

# Check how many wines belong to each category

print("\n===== QUALITY CATEGORY DISTRIBUTION =====")
print(y_class.value_counts()) 


# ==========================================
# STEP 5: CLASSIFICATION MODELS
# ==========================================

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("\n====================================")
print("       CLASSIFICATION MODELS")
print("====================================")

# STEP 1: Prepare input and target

X_class = df.drop(columns=["quality"])
y_class = df["quality"].apply(categorize_quality)

# STEP 2: Split the dataset

X_train_class, X_test_class, y_train_class, y_test_class = train_test_split(
    X_class,
    y_class,
    test_size=0.20,
    random_state=42,
    stratify=y_class
)

print("\nClassification training samples:", X_train_class.shape[0])
print("Classification testing samples:", X_test_class.shape[0])

# STEP 3: Define classification models

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators = 100,
        random_state = 42,
        n_jobs = 1,
        class_weight = "balanced"
    ),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(class_weight="balanced"))
    ])
}

# STEP 4: Train and evaluate models

classification_results = []

for name, model in models.items():

    print(f"\nTraining {name}...")

    # Train model
    model.fit(X_train_class, y_train_class)

    # Make predictions
    predictions = model.predict(X_test_class)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test_class, predictions)

    precision = precision_score(
        y_test_class, predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test_class, predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test_class, predictions,
        average="weighted",
        zero_division=0
    )

    # Store results
    classification_results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print(f"{name} trained successfully!")

    print("\nClassification Report:")
    print(classification_report(
        y_test_class,
        predictions,
        zero_division=0
    ))

# STEP 5: Compare all classification models

classification_comparison = pd.DataFrame(classification_results)

print("\n====================================")
print("    CLASSIFICATION MODEL COMPARISON")
print("====================================")

print(
    classification_comparison
    .sort_values(by="F1 Score", ascending=False)
    .round(4)
    .to_string(index=False)
)


# ==========================================
# STEP 6: FEATURE IMPORTANCE ANALYSIS
# ==========================================

print("\n====================================")
print("       FEATURE IMPORTANCE")
print("====================================")

# REGRESSION FEATURE IMPORTANCE

regression_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

regression_importance = regression_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n===== REGRESSION FEATURE IMPORTANCE =====")
print(regression_importance.to_string(index=False))

# Plot regression feature importance

plt.figure(figsize=(10, 6))

sns.barplot(
    data=regression_importance,
    x="Importance",
    y="Feature"
)

plt.title("Feature Importance - Random Forest Regression")
plt.xlabel("Importance Score")
plt.ylabel("Chemical Properties")
plt.tight_layout()
plt.show()


# CLASSIFICATION FEATURE IMPORTANCE

rf_classifier = models["Random Forest"]

classification_importance = pd.DataFrame({
    "Feature": X_class.columns,
    "Importance": rf_classifier.feature_importances_
})

classification_importance = classification_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n===== CLASSIFICATION FEATURE IMPORTANCE =====")
print(classification_importance.to_string(index=False))

# Plot classification feature importance

plt.figure(figsize=(10, 6))

sns.barplot(
    data=classification_importance,
    x="Importance",
    y="Feature"
)

plt.title("Feature Importance - Random Forest Classification")
plt.xlabel("Importance Score")
plt.ylabel("Chemical Properties")
plt.tight_layout()
plt.show()

print("\nFeature importance analysis completed!")


# ==========================================
# STEP 7: SAVE TRAINED MODELS
# ==========================================

import joblib
import json

# Create models directory
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# Save regression model
joblib.dump(
    rf_model,
    MODEL_DIR / "rf_regressor.pkl"
)

# Save classification model
joblib.dump(
    models["Random Forest"],
    MODEL_DIR / "rf_classifier.pkl"
)

# Save feature names
joblib.dump(
    list(X.columns),
    MODEL_DIR / "feature_names.pkl"
)

# Create outputs directory if it doesn't exist
(BASE_DIR / "outputs").mkdir(exist_ok=True)

# Save model performance
metrics = {
    "regression": {
        "MAE": float(rf_mae),
        "MSE": float(rf_mse),
        "RMSE": float(rf_rmse),
        "R2": float(rf_r2)
    },
    "classification": (
        classification_comparison.to_dict(orient="records")
    )
}

with open(BASE_DIR / "outputs" / "model_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("Models and metrics saved successfully!")
