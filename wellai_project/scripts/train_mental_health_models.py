from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "mental_health"


def train_student():
    df = pd.read_csv(DATA / "students_mental_health_survey.csv")
    features = [
        "Age", "Course", "Gender", "CGPA", "Sleep_Quality", "Physical_Activity",
        "Diet_Quality", "Social_Support", "Relationship_Status", "Substance_Use",
        "Counseling_Service_Use", "Family_History", "Chronic_Illness",
        "Financial_Stress", "Extracurricular_Involvement", "Semester_Credit_Load",
        "Residence_Type",
    ]
    X = df[features].copy()
    y = (df["Stress_Level"] >= 4).astype(int)

    numeric = [c for c in features if pd.api.types.is_numeric_dtype(X[c])]
    categorical = [c for c in features if c not in numeric]
    preprocess = ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    model = Pipeline([
        ("pre", preprocess),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    metrics = {
        "rows": int(len(df)),
        "target": "Elevated stress (Stress_Level >= 4; research/demo threshold)",
        "positive_rate": round(float(y.mean()), 3),
        "accuracy": round(float(accuracy_score(y_test, pred)), 3),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y_test, pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y_test, pred, zero_division=0)), 3),
        "roc_auc": round(float(roc_auc_score(y_test, prob)), 3),
        "model": "LogisticRegression",
        "note": "Research/demo model. Predicts a dataset-defined elevated stress pattern, not a clinical diagnosis.",
    }
    joblib.dump(model, DATA / "student_stress_model.joblib")
    return metrics


def train_teacher():
    df = pd.read_excel(DATA / "OSF_DIB II.xlsx", sheet_name="Data")
    df = df.rename(columns={"Employment Sataus": "Employment Status"})
    features = ["Age", "Teaching Level", "Sex", "Domicile", "Employment Status", "STR_Mean"]
    X = df[features].copy()
    y = df["TSWB_Mean"].copy()
    keep = y.notna()
    X, y = X.loc[keep], y.loc[keep]

    model = Pipeline([
        ("pre", Pipeline([("impute", SimpleImputer(strategy="median"))])),
        ("reg", RandomForestRegressor(
            n_estimators=300, min_samples_leaf=8, random_state=42, n_jobs=-1
        )),
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "rows": int(len(df)),
        "target": "Teacher Subjective Well-being mean (TSWB_Mean, 1–4)",
        "model": "RandomForestRegressor",
        "mae": round(float(mean_absolute_error(y_test, pred)), 3),
        "rmse": round(float(mean_squared_error(y_test, pred) ** 0.5), 3),
        "r2": round(float(r2_score(y_test, pred)), 3),
        "note": "Research/demo model. The dataset is Indonesian and should not be treated as a diagnostic or India-specific clinical model.",
    }
    joblib.dump(model, DATA / "teacher_wellbeing_model.joblib")
    return metrics


if __name__ == "__main__":
    metrics = {"student": train_student(), "teacher": train_teacher()}
    (DATA / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
