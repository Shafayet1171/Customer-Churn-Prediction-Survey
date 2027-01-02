"""
P19 reproduction: Rasool et al. (2025)
Run from project root: python p19/run_p19.py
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
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bigml_59c28831336c6604c800002a.csv"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA)
target_col = "churn"
y = df.pop(target_col).astype(str).str.strip().str.lower().map({"true": 1, "false": 0})
if y.isna().any():
    raise ValueError("Unexpected target labels in churn column.")
X = df.drop(columns=["phone number"], errors="ignore")
cat = X.select_dtypes(include=["object"]).columns.tolist()
num = [c for c in X.columns if c not in cat]
prep = ColumnTransformer([
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), num)
])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

base = [
    ("dt", DecisionTreeClassifier(max_depth=4, criterion="gini", random_state=42)),
    ("rf", RandomForestClassifier(n_estimators=100, max_depth=5, bootstrap=True, random_state=42, n_jobs=-1)),
    ("et", ExtraTreesClassifier(n_estimators=100, max_depth=None, criterion="gini", random_state=42, n_jobs=-1)),
    ("gb", GradientBoostingClassifier(learning_rate=0.1, n_estimators=100, max_depth=3, random_state=42)),
    ("xgb", XGBClassifier(max_depth=4, learning_rate=0.1, n_estimators=100,
                          subsample=0.8, eval_metric="logloss", random_state=42, n_jobs=-1))
]
models = {name: model for name, model in base}
models["SoftVoting"] = VotingClassifier(estimators=base, voting="soft")
models["HardVoting"] = VotingClassifier(estimators=base, voting="hard")
models["Stacking"] = StackingClassifier(
    estimators=base, final_estimator=LogisticRegression(max_iter=2000),
    cv=5, stack_method="predict_proba", n_jobs=-1
)

# SMOTE is inside each pipeline, so it is fitted only on the training fold.
rows = []
for name, model in models.items():
    pipe = ImbPipeline([
        ("prep", prep),
        ("smote", SMOTE(random_state=42)),
        ("model", model)
    ])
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
pd.DataFrame(rows).to_csv(OUT / "p19_results.csv", index=False)
print("Saved:", OUT / "p19_results.csv")
print("Implementation choices: split seed 42 and LogisticRegression meta-learner are explicit reproducibility choices where the article does not fully specify them.")
