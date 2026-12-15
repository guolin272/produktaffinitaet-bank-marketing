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

- [x] **1. Daten verstehen** – Struktur, Verteilung der Zielvariable, erste Auffälligkeiten
- [x] **2. Aufbereitung** – One-Hot-Encoding, stratifizierter Train/Test-Split (80/20), `duration` entfernt (Data Leakage)
- [x] **3. Baseline** – Logistische Regression
- [x] **4. Modelle** – Random Forest und XGBoost
- [x] **5. Bewertung** – Accuracy vs. ROC-AUC, Abschlussquote, Recall und Lift im Top-10 %
- [x] **6. Interpretation** – Feature Importance
- [x] **7. Absicherung** – 5-fache stratifizierte Cross-Validation

## Ergebnisse

**Ausgangslage:** Nur **11,7 %** der Kunden schließen ab. Ein Modell, das immer „no“ sagt, erreicht bereits **88,3 % Accuracy** – Accuracy ist hier also kaum aussagekräftig. Die logistische Regression kommt auf 89,4 % Accuracy, nur 1,1 Prozentpunkte darüber. Bewertet wird deshalb mit ROC-AUC und Business-Kennzahlen.

| Modell | ROC-AUC (Test) | ROC-AUC (5-fach CV) | Abschlussquote Top-10 % | Recall Top-10 % | Lift Top-10 % |
|---|---|---|---|---|---|
| Logistische Regression | 0,772 | 0,763 ± 0,003 | 49,3 % | 42,2 % | 4,22 |
| Random Forest | 0,800 | 0,793 ± 0,004 | 50,2 % | 42,9 % | 4,29 |
| **XGBoost** | **0,807** | **0,798 ± 0,002** | **53,1 %** | **45,4 %** | **4,54** |

*Top-10 %: die 10 % Kunden mit dem höchsten Affinitäts-Score. Lift = Abschlussquote in dieser Gruppe ÷ durchschnittliche Abschlussquote (11,7 %).*

**Übersetzt ins Business:** Pro 1.000 Anrufen bei den Top-10-%-Kunden ergeben sich mit XGBoost rund 531 Abschlüsse statt rund 117 bei zufälliger Auswahl – und mit nur 10 % der Anrufe werden 45 % aller Käufer erreicht.

### Wichtigste Merkmale (XGBoost)

| Merkmal | Importance | Einordnung |
|---|---|---|
| `poutcome_success` | 0,338 | Abschluss bei früherer Kampagne – fachlich plausibel, stärkster Treiber |
| `contact_unknown` | 0,076 | Kontaktweg unbekannt – eher Datenqualität als Kundeneigenschaft, kritisch prüfen |
| `month_mar`, `month_jun`, `month_sep`, `month_oct` … | 0,03–0,07 | Starke Saisonalität – beschreibt eher die Kampagne als den Kunden |
| `housing_yes`, `loan_yes` | 0,057 / 0,024 | Bestehende Kredite – plausibel, da Geld bereits gebunden |

Feature Importance zeigt, *wie wichtig* ein Merkmal ist, nicht *in welche Richtung* es wirkt.

## Fazit

**Empfehlung: XGBoost.** Es liegt bei allen Kennzahlen vorne und in allen fünf Cross-Validation-Durchläufen vor Random Forest. Der Vorsprung ist allerdings klein (≈ 0,005 AUC); wenn Erklärbarkeit oder einfache Wartung wichtiger sind, ist Random Forest eine gleichwertige Alternative. Die logistische Regression ist deutlich schwächer (≈ 0,03 AUC Abstand).

**Erkenntnisse**

- Bei unausgeglichenen Klassen täuscht Accuracy – ROC-AUC und Lift sagen mehr aus.
- `duration` musste wegen **Data Leakage** raus: Die Gesprächsdauer ist erst nach dem Anruf bekannt, ein Modell damit wäre in der Praxis unbrauchbar.
- Der Testsplit lag leicht über der Cross-Validation (0,807 vs. 0,798) – die CV-Werte sind die verlässlichere Schätzung.

**Nächste Schritte**

- Prüfen, ob Kontaktmonat und `contact_unknown` im Modell bleiben sollten (Kampagnen- statt Kundenmerkmale)
- SHAP-Werte, um die Wirkungsrichtung der Merkmale zu sehen
- Hyperparameter-Tuning und Kalibrierung der Wahrscheinlichkeiten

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
