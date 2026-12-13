import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix
)

from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# =====================================================
# Load Dataset
# =====================================================

print("Loading dataset...")

df = pd.read_csv("data/creditcard.csv")

# =====================================================
# Handle Missing Values
# =====================================================

print("Missing values before cleaning:",
      df.isnull().sum().sum())

df = df.dropna()

print("Missing values after cleaning:",
      df.isnull().sum().sum())

# =====================================================
# Scale Amount Feature
# =====================================================

scaler = StandardScaler()

df["Amount"] = scaler.fit_transform(df[["Amount"]])

# =====================================================
# Features and Target
# =====================================================

X = df.drop("Class", axis=1)

y = df["Class"]

# =====================================================
# Apply SMOTE
# =====================================================

print("Applying SMOTE...")

smote = SMOTE(random_state=42)

X_resampled, y_resampled = smote.fit_resample(X, y)

print("Class Distribution After SMOTE")

print(y_resampled.value_counts())

# =====================================================
# Train / Validation / Test Split
# =====================================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X_resampled,
    y_resampled,
    test_size=0.30,
    random_state=42,
    stratify=y_resampled
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("Training Shape:", X_train.shape)
print("Validation Shape:", X_val.shape)
print("Testing Shape:", X_test.shape)

# =====================================================
# XGBoost Model
# =====================================================

xgb = XGBClassifier(
    random_state=42,
    eval_metric="logloss"
)

# =====================================================
# Hyperparameter Tuning
# =====================================================

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [4, 6, 8],
    "learning_rate": [0.01, 0.1, 0.2]
}

search = RandomizedSearchCV(
    estimator=xgb,
    param_distributions=param_grid,
    n_iter=5,
    scoring="f1",
    cv=3,
    verbose=1,
    n_jobs=-1,
    random_state=42
)

print("Running Hyperparameter Search...")

search.fit(X_train, y_train)

best_model = search.best_estimator_

print("Best Parameters:")

print(search.best_params_)

# =====================================================
# Evaluate Model
# =====================================================

predictions = best_model.predict(X_test)

probabilities = best_model.predict_proba(X_test)[:, 1]

print("\nClassification Report\n")

print(classification_report(
    y_test,
    predictions
))

print("\nConfusion Matrix\n")

print(confusion_matrix(
    y_test,
    predictions
))

roc_auc = roc_auc_score(
    y_test,
    probabilities
)

print("\nROC-AUC Score:", roc_auc)

# =====================================================
# Save Artifacts
# =====================================================

joblib.dump(
    best_model,
    "model/xgb_model.pkl"
)

joblib.dump(
    scaler,
    "model/scaler.pkl"
)

print("\nModel saved successfully!")
