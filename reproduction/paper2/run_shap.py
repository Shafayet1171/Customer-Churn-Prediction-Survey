"""
P19 SHAP explainability
Uses the same preprocessing, SMOTE and XGBoost pipeline
as p19/run_p19.py.
Run from project root:
    python p19/run_shap.py
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bigml_59c28831336c6604c800002a.csv"
OUT = ROOT / "results"
FIGURES = ROOT / "figures"

OUT.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

print("Loading P19 dataset...")

df = pd.read_csv(DATA)

y = (
    df.pop("churn")
    .astype(str)
    .str.strip()
    .str.lower()
    .map({"true": 1, "false": 0})
)

if y.isna().any():
    raise ValueError("Unexpected target labels.")

X = df.drop(columns=["phone number"], errors="ignore")

cat = X.select_dtypes(include=["object"]).columns.tolist()
num = [c for c in X.columns if c not in cat]

prep = ColumnTransformer([
    ("cat", Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore"))
    ]), cat),

    ("num", Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ]), num)
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Building the same pipeline as run_p19.py...")

model = XGBClassifier(
    max_depth=4,
    learning_rate=0.1,
    n_estimators=100,
    subsample=0.8,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

pipe = ImbPipeline([
    ("prep", prep),
    ("smote", SMOTE(random_state=42)),
    ("model", model)
])

print("Training XGBoost pipeline...")
pipe.fit(X_train, y_train)

predictions = pipe.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
f1 = f1_score(y_test, predictions, zero_division=0)

print(f"XGBoost accuracy: {accuracy:.4f}")
print(f"XGBoost F1-score: {f1:.4f}")

print("\nChecking against the P19 reproduction result...")

p19_results = pd.read_csv(OUT / "p19_results.csv")
expected = p19_results.loc[
    p19_results["model"] == "xgb"
].iloc[0]

print(f"Original P19 accuracy: {expected['accuracy']:.4f}")
print(f"Original P19 F1-score: {expected['f1']:.4f}")

if (
    abs(accuracy - expected["accuracy"]) < 1e-10
    and abs(f1 - expected["f1"]) < 1e-10
):
    print("Performance matches the original P19 reproduction.")
else:
    print("WARNING: Performance does not exactly match.")
    print("Investigate before treating this as the same fitted result.")

print("\nPreparing SHAP analysis...")

fitted_prep = pipe.named_steps["prep"]
fitted_model = pipe.named_steps["model"]

X_test_processed = fitted_prep.transform(X_test)
feature_names = fitted_prep.get_feature_names_out()

print("Calculating SHAP values...")

explainer = shap.TreeExplainer(fitted_model)
shap_values = explainer.shap_values(X_test_processed)

if isinstance(shap_values, list):
    shap_values = shap_values[1]

shap_values = np.asarray(shap_values)

if shap_values.ndim == 3:
    shap_values = shap_values[:, :, 1]

importance = np.mean(np.abs(shap_values), axis=0)

importance_df = pd.DataFrame({
    "feature": feature_names,
    "mean_absolute_shap_value": importance
}).sort_values(
    "mean_absolute_shap_value",
    ascending=False
)

importance_path = OUT / "shap_feature_importance.csv"
importance_df.to_csv(importance_path, index=False)

print("Saved:", importance_path)

# SHAP summary plot
plt.figure()

shap.summary_plot(
    shap_values,
    X_test_processed.toarray()
    if hasattr(X_test_processed, "toarray")
    else X_test_processed,
    feature_names=feature_names,
    show=False,
    max_display=20
)

plt.tight_layout()
plt.savefig(
    FIGURES / "shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("Saved:", FIGURES / "shap_summary.png")

# SHAP bar plot
plt.figure()

shap.summary_plot(
    shap_values,
    X_test_processed.toarray()
    if hasattr(X_test_processed, "toarray")
    else X_test_processed,
    feature_names=feature_names,
    plot_type="bar",
    show=False,
    max_display=20
)

plt.tight_layout()
plt.savefig(
    FIGURES / "shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("Saved:", FIGURES / "shap_feature_importance.png")

print("\nSHAP analysis completed.")
print("\nTop 10 important features:")
print(importance_df.head(10).to_string(index=False))