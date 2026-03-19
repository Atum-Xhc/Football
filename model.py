"""
model.py
--------
Klasyfikator przewidujący wynik meczu (H/D/A)
na podstawie statystyk z pierwszej połowy / cech przed meczem.

Używa: scikit-learn — Random Forest + porównanie z Logistic Regression.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)
import warnings
warnings.filterwarnings("ignore")

# Cechy używane do trenowania modelu
FEATURE_COLS = [
    "home_shots", "away_shots",
    "home_shots_on_target", "away_shots_on_target",
    "home_possession",
    "home_corners", "away_corners",
    "home_fouls", "away_fouls",
    "home_yellow", "away_yellow",
    "home_red", "away_red",
]

TARGET_COL = "result"


def prepare_model_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Wybiera cechy i target. Usuwa wiersze z brakami.
    Zwraca (X, y).
    """
    available = [c for c in FEATURE_COLS if c in df.columns]
    missing = set(FEATURE_COLS) - set(available)
    if missing:
        print(f"[model] Brak kolumn: {missing} — zostaną pominięte.")

    data = df[available + [TARGET_COL]].dropna()
    X = data[available]
    y = data[TARGET_COL]
    print(f"[model] Dane do trenowania: {len(X)} meczów, {len(available)} cech.")
    print(f"[model] Rozkład klas: {y.value_counts().to_dict()}")
    return X, y


def train_and_evaluate(df: pd.DataFrame) -> dict:
    """
    Trenuje RandomForest i LogisticRegression, porównuje wyniki.
    Zwraca słownik z modelami i metrykami.
    """
    X, y = prepare_model_data(df)

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # ── Random Forest ────────────────────────────────────────────────────
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=8,
        min_samples_leaf=5, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_acc  = accuracy_score(y_test, rf_pred)
    rf_cv   = cross_val_score(rf, X, y_enc, cv=5, scoring="accuracy").mean()

    # ── Logistic Regression ───────────────────────────────────────────────
    lr = LogisticRegression(max_iter=500, random_state=42, C=1.0)
    lr.fit(X_train_sc, y_train)
    lr_pred = lr.predict(X_test_sc)
    lr_acc  = accuracy_score(y_test, lr_pred)
    lr_cv   = cross_val_score(lr, X_train_sc, y_train, cv=5, scoring="accuracy").mean()

    print("\n" + "=" * 55)
    print("  WYNIKI MODELI")
    print("=" * 55)
    print(f"  Random Forest     — accuracy: {rf_acc:.3f}  | CV-5: {rf_cv:.3f}")
    print(f"  Logistic Regr.    — accuracy: {lr_acc:.3f}  | CV-5: {lr_cv:.3f}")
    print("=" * 55)

    print("\n── Raport klasyfikacji (Random Forest) ──")
    print(classification_report(y_test, rf_pred,
                                 target_names=le.classes_))

    # ── Feature importance ────────────────────────────────────────────────
    fi = pd.DataFrame({
        "feature": X.columns,
        "importance": rf.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    fi["importance"] = fi["importance"].round(4)

    print("\n── Ważność cech (Random Forest) ──")
    print(fi.to_string(index=False))

    return {
        "rf_model": rf,
        "lr_model": lr,
        "scaler": scaler,
        "label_encoder": le,
        "feature_cols": list(X.columns),
        "rf_accuracy": rf_acc,
        "lr_accuracy": lr_acc,
        "rf_cv": rf_cv,
        "lr_cv": lr_cv,
        "feature_importance": fi,
        "confusion_matrix_rf": confusion_matrix(y_test, rf_pred),
        "classes": le.classes_,
        "X_test": X_test,
        "y_test": y_test,
        "rf_pred": rf_pred,
    }


def predict_match(model_data: dict,
                  home_shots: int, away_shots: int,
                  home_shots_ot: int, away_shots_ot: int,
                  home_poss: float = 50.0,
                  home_corners: int = 5, away_corners: int = 4,
                  home_fouls: int = 11, away_fouls: int = 12,
                  home_yellow: int = 1, away_yellow: int = 2,
                  home_red: int = 0, away_red: int = 0) -> str:
    """
    Przewiduje wynik meczu na podstawie wpisanych statystyk.
    Zwraca: 'H' (wygrana gospodarzy), 'D' (remis), 'A' (wygrana gości).
    """
    rf = model_data["rf_model"]
    le = model_data["label_encoder"]
    cols = model_data["feature_cols"]

    sample = pd.DataFrame([{
        "home_shots": home_shots,
        "away_shots": away_shots,
        "home_shots_on_target": home_shots_ot,
        "away_shots_on_target": away_shots_ot,
        "home_possession": home_poss,
        "home_corners": home_corners,
        "away_corners": away_corners,
        "home_fouls": home_fouls,
        "away_fouls": away_fouls,
        "home_yellow": home_yellow,
        "away_yellow": away_yellow,
        "home_red": home_red,
        "away_red": away_red,
    }])[cols]

    pred_enc = rf.predict(sample)[0]
    proba = rf.predict_proba(sample)[0]
    pred_label = le.inverse_transform([pred_enc])[0]

    print(f"\n[predict] Przewidywany wynik: {pred_label}")
    for cls, p in zip(le.classes_, proba):
        print(f"  P({cls}) = {p:.1%}")
    return pred_label
