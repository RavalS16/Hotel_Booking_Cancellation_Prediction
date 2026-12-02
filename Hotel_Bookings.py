
# Import libraries

import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Load dataset

df = pd.read_csv("E:/ML/hotel_bookings.csv")

print("Dataset Loaded Successfully")
print("Shape:", df.shape)

# Remove duplicate records

df = df.drop_duplicates()

# Remove rows with missing target

df = df.dropna(subset=["is_canceled"])

# Select useful features available for prediction

features = [
    "hotel",
    "lead_time",
    "arrival_date_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "meal",
    "market_segment",
    "distribution_channel",
    "is_repeated_guest",
    "previous_cancellations",
    "deposit_type",
    "customer_type",
    "adr",
    "total_of_special_requests"
]

X = df[features]
y = df["is_canceled"]

# Separate numerical and categorical columns

numeric_columns = [
    "lead_time",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "is_repeated_guest",
    "previous_cancellations",
    "adr",
    "total_of_special_requests"
]

categorical_columns = [
    "hotel",
    "arrival_date_month",
    "meal",
    "market_segment",
    "distribution_channel",
    "deposit_type",
    "customer_type"
]

# Numerical preprocessing

numeric_process = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", MinMaxScaler())
])

# Categorical preprocessing

categorical_process = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing

preprocessor = ColumnTransformer([
    ("num", numeric_process, numeric_columns),
    ("cat", categorical_process, categorical_columns)
])

# Split data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Classification models

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC(random_state=42),
    "SGD Classifier": SGDClassifier(
        random_state=42,
        max_iter=1000
    )
}

# Train and evaluate all models

results = []
best_score = -1
best_model = None
best_model_name = ""

for name, algorithm in models.items():

    print("\nTraining:", name)

    model = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", algorithm)
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

    if f1 > best_score:
        best_score = f1
        best_model = model
        best_model_name = name

# Save model results

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

os.makedirs("Models", exist_ok=True)

results_df.to_csv(
    "Models/model_results.csv",
    index=False
)

# Save best model

joblib.dump(
    best_model,
    "Models/best_model.pkl"
)

# Save feature names

joblib.dump(
    features,
    "Models/features.pkl"
)

print("\nMODEL COMPARISON")
print(results_df)

print("\nBEST MODEL:", best_model_name)
print("BEST F1 SCORE:", best_score)

print("\nBest model saved successfully!")
