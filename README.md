# Produktaffinitätsmodell – Bank Marketing

Vorhersage, ob ein Bankkunde ein Produkt (Festgeldanlage) abschließt – ein klassisches **Produktaffinitätsmodell**, wie es im Banking-Marketing eingesetzt wird, um Kunden gezielt anzusprechen.

## Ziel

- Ein Modell bauen, das für jeden Kunden eine **Abschlusswahrscheinlichkeit** (Affinitäts-Score) ausgibt
- **Logistische Regression** (Baseline), **Random Forest** und **XGBoost** vergleichen
- Bewertung, die zu **unausgeglichenen Klassen** passt (AUC, Precision/Recall, Lift) statt nur Accuracy
- Herausfinden, **welche Merkmale** die Abschlusswahrscheinlichkeit treiben (Feature Importance)

## Datensatz

UCI *Bank Marketing* – Direktmarketing-Kampagnen (Telefonanrufe) einer portugiesischen Bank, ca. 45.000 Kunden, 16 Merkmale.
Zielvariable `y`: Hat der Kunde eine Festgeldanlage abgeschlossen? (`yes` / `no`)

> Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

Download-Anleitung: siehe [`data/README.md`](data/README.md).

## Vorgehen

- [ ] **1. Daten verstehen** – Struktur, Verteilung der Zielvariable, erste Auffälligkeiten
- [ ] **2. Aufbereitung** – Kategorien kodieren, Train/Test-Split, `duration` entfernen (Data Leakage)
- [ ] **3. Baseline** – Logistische Regression
- [ ] **4. Modelle** – Random Forest und XGBoost
- [ ] **5. Bewertung** – Accuracy vs. AUC vs. Precision/Recall, Lift im Top-10 %
- [ ] **6. Interpretation** – Feature Importance, Modellempfehlung

## Ergebnisse

*Folgt nach der Umsetzung.*

| Modell | AUC | Precision | Recall | Lift Top-10 % |
|---|---|---|---|---|
| Logistische Regression | | | | |
| Random Forest | | | | |
| XGBoost | | | | |

## Projektstruktur

```
├── data/                  # Rohdaten (nicht im Repo, siehe data/README.md)
├── src/
│   ├── daten_laden.py     # lädt den Datensatz nach data/
│   └── modell.py          # Aufbereitung, Modelle, Bewertung
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/daten_laden.py        # einmalig: Datensatz herunterladen
python src/modell.py
```
