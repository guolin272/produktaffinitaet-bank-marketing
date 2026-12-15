"""Produktaffinitätsmodell: Schließt ein Kunde eine Festgeldanlage ab?

Ausführen:  python src/modell.py
Vorher einmal:  python src/daten_laden.py  (oder bank-full.csv manuell nach data/ legen)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# ---------------------------------------------------------------------------
# 1. Daten verstehen
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_DIR / "bank-full.csv", sep=";")

print("Form (Zeilen, Spalten):", df.shape)
print(df.head())
print("\nAnteil yes / no:")
print(df["y"].value_counts(normalize=True))


# ---------------------------------------------------------------------------
# 2. Aufbereitung
# ---------------------------------------------------------------------------
# Zielvariable: yes -> 1, no -> 0
df["y"] = df["y"].map({"yes": 1, "no": 0})

# duration entfernen: Die Gesprächsdauer kennt man erst NACH dem Anruf -> Data Leakage
df = df.drop(columns=["duration"])

# Merkmale (X) und Ziel (y) trennen
X = df.drop(columns=["y"])
y = df["y"]

# Text-Spalten in 0/1-Spalten umwandeln (One-Hot-Encoding)
X = pd.get_dummies(X, drop_first=True)

# Train/Test-Split: 80/20, Anteil "yes" in beiden Teilen gleich (stratify)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("\nForm X nach One-Hot-Encoding:", X.shape)
print("Anteil yes in Train:", round(y_train.mean(), 3))
print("Anteil yes in Test: ", round(y_test.mean(), 3))


# ---------------------------------------------------------------------------
# 3. Baseline: Logistische Regression
# ---------------------------------------------------------------------------
# Skalieren: fit NUR auf Trainingsdaten, dann auf beide anwenden (sonst Data Leakage)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

logreg = LogisticRegression(max_iter=1000)
logreg.fit(X_train_s, y_train)

# Wahrscheinlichkeit für "yes" = Affinitäts-Score
p_logreg = logreg.predict_proba(X_test_s)[:, 1]
y_pred_logreg = (p_logreg >= 0.5).astype(int)

print("\n--- Logistische Regression ---")
print("Accuracy:", round(accuracy_score(y_test, y_pred_logreg), 3))
print("ROC-AUC: ", round(roc_auc_score(y_test, p_logreg), 3))
print("Zum Vergleich - immer 'no' sagen:", round(1 - y_test.mean(), 3))


# ---------------------------------------------------------------------------
# 4. Random Forest und XGBoost (Bäume brauchen keine Skalierung)
# ---------------------------------------------------------------------------
# Random Forest: viele Bäume parallel, Mehrheitsentscheid (Bagging)
rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                            random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
p_rf = rf.predict_proba(X_test)[:, 1]

# XGBoost: Bäume nacheinander, jeder korrigiert die Fehler der vorherigen (Boosting)
xgb = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                    random_state=42, eval_metric="logloss")
xgb.fit(X_train, y_train)
p_xgb = xgb.predict_proba(X_test)[:, 1]

print("\n--- Vergleich ROC-AUC (Testdaten) ---")
print("Logistische Regression:", round(roc_auc_score(y_test, p_logreg), 3))
print("Random Forest:         ", round(roc_auc_score(y_test, p_rf), 3))
print("XGBoost:               ", round(roc_auc_score(y_test, p_xgb), 3))


# ---------------------------------------------------------------------------
# 5. Bewertung aus Business-Sicht: Top 10 % nach Score
# ---------------------------------------------------------------------------
def top_k_kennzahlen(y_true, scores, anteil=0.10):
    n = int(len(scores) * anteil)                  # Anzahl Kunden in den Top 10 %
    top_idx = np.argsort(scores)[::-1][:n]         # Kunden mit höchstem Score
    treffer = y_true.values[top_idx]               # Haben diese Kunden gekauft?
    precision_top = treffer.mean()                 # Abschlussquote in den Top 10 %
    recall_top = treffer.sum() / y_true.sum()      # Anteil aller Käufer, die wir erwischen
    lift = precision_top / y_true.mean()           # Wie viel besser als zufällig?
    return precision_top, recall_top, lift


print("\n--- Top 10 % nach Score ---")
print(f"{'Modell':<24}{'Quote':>8}{'Recall':>9}{'Lift':>7}")
for name, p in [("Logistische Regression", p_logreg),
                ("Random Forest", p_rf),
                ("XGBoost", p_xgb)]:
    prec, rec, lift = top_k_kennzahlen(y_test, p)
    print(f"{name:<24}{prec:>8.1%}{rec:>9.1%}{lift:>7.2f}")


# ---------------------------------------------------------------------------
# 6. Interpretation: Welche Merkmale sind am wichtigsten?
# ---------------------------------------------------------------------------
# Achtung: Feature Importance zeigt WIE wichtig ein Merkmal ist, nicht in welche Richtung es wirkt
wichtigkeit = pd.Series(xgb.feature_importances_, index=X.columns)
print("\n--- Top 10 wichtigste Merkmale (XGBoost) ---")
print(wichtigkeit.sort_values(ascending=False).head(10).round(3))


# ---------------------------------------------------------------------------
# 7. Cross-Validation: Ist der Unterschied zwischen den Modellen echt?
# ---------------------------------------------------------------------------
# Nur auf den Trainingsdaten, der Testteil bleibt unberührt.
# Pipeline: Der Scaler wird in jedem Durchlauf neu nur auf den Trainingsteilen gelernt.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

modelle = {
    "Logistische Regression": make_pipeline(StandardScaler(),
                                            LogisticRegression(max_iter=1000)),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                            random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                             random_state=42, eval_metric="logloss"),
}

print("\n--- 5-fache Cross-Validation (ROC-AUC) ---")
for name, modell in modelle.items():
    scores = cross_val_score(modell, X_train, y_train, cv=cv, scoring="roc_auc")
    print(f"{name:<24}{scores.mean():.3f} ± {scores.std():.3f}   "
          f"(einzeln: {np.round(scores, 3)})")
