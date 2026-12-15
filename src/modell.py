"""Produktaffinitätsmodell: Schließt ein Kunde eine Festgeldanlage ab?

Ausführen:  python src/modell.py
Vorher einmal:  python src/daten_laden.py
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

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
# TODO: numerische Merkmale skalieren (StandardScaler: fit nur auf X_train!)
# TODO: LogisticRegression trainieren und Wahrscheinlichkeiten auf X_test vorhersagen


# ---------------------------------------------------------------------------
# 4. Random Forest und XGBoost
# ---------------------------------------------------------------------------
# TODO: RandomForestClassifier trainieren
# TODO: XGBClassifier trainieren


# ---------------------------------------------------------------------------
# 5. Bewertung
# ---------------------------------------------------------------------------
# TODO: Accuracy, ROC-AUC, Precision, Recall je Modell
# TODO: Lift im Top-10 %: Abschlussquote der 10 % Kunden mit höchstem Score
#       geteilt durch die durchschnittliche Abschlussquote


# ---------------------------------------------------------------------------
# 6. Interpretation
# ---------------------------------------------------------------------------
# TODO: Feature Importance des besten Modells ausgeben (Top 10)
