"""
P01 reproduction: Chong et al. (2023)
Run from the project root: python p01/run_p01.py
"""
from pathlib import Path
import json, time, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna(subset=["TotalCharges"]).copy()
y = (df.pop("Churn").astype(str).str.strip().str.lower() == "yes").astype(int)
X = df.drop(columns=["customerID"], errors="ignore")

# Paper-selected 15 features (feature names explicitly listed in the article).
selected = ["SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
            "MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies", "PaymentMethod",
            "MonthlyCharges", "TotalCharges"]
X = X[selected]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=0, stratify=y
)

cat = X.select_dtypes(include=["object"]).columns.tolist()
num = [c for c in X.columns if c not in cat]
prep = ColumnTransformer([
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), num)
])

models = {
    "KNN_k20": KNeighborsClassifier(n_neighbors=20),
    "SVM_poly": SVC(kernel="poly", degree=3, probability=True, random_state=0),
    "RandomForest": RandomForestClassifier(n_estimators=1000, random_state=50,
        max_features="sqrt", oob_score=True, n_jobs=-1, max_leaf_nodes=30),
    "LogisticRegression": LogisticRegression(random_state=0, max_iter=2000),
    "XGBoost": XGBClassifier(learning_rate=0.3, max_depth=3, eval_metric="logloss",
        random_state=0, n_jobs=-1),
    "AdaBoost": AdaBoostClassifier(n_estimators=50, learning_rate=1.0, random_state=0)
}
rows = []
for name, model in models.items():
    pipe = Pipeline([("prep", prep), ("model", model)])
    start = time.perf_counter()
    pipe.fit(X_train, y_train)
    elapsed = time.perf_counter() - start
    pred = pipe.predict(X_test)
    try:
        score = pipe.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, score)
    except Exception:
        auc = float("nan")
    rows.append({
        "model": name, "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0), "roc_auc": auc,
        "fit_seconds": elapsed, "confusion_matrix_tn_fp_fn_tp":
            json.dumps(confusion_matrix(y_test, pred).ravel().tolist())
    })
    print(f"{name}: accuracy={rows[-1]['accuracy']:.4f}, F1={rows[-1]['f1']:.4f}")
pd.DataFrame(rows).to_csv(OUT / "p01_results.csv", index=False)
print("Saved:", OUT / "p01_results.csv")
print("Note: paper's feature-selection section is described separately; this run uses the 15 features listed by the authors.")
