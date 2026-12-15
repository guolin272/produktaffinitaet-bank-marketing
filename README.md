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
- [x] **8. Musteranalyse** – Abschlussquote nach Kundengruppen
- [x] **9. Ausreißer** – Winsorizing (1./99. Perzentil) im Vergleich
- [x] **10. Weitere Modelle** – LightGBM und einzelner Entscheidungsbaum
- [x] **11. Dashboard** – Streamlit-Dashboard mit den wichtigsten Erkenntnissen

## Ergebnisse

**Ausgangslage:** Nur **11,7 %** der Kunden schließen ab. Ein Modell, das immer „no“ sagt, erreicht bereits **88,3 % Accuracy** – Accuracy ist hier also kaum aussagekräftig. Die logistische Regression kommt auf 89,4 % Accuracy, nur 1,1 Prozentpunkte darüber. Bewertet wird deshalb mit ROC-AUC und Business-Kennzahlen.

| Modell | ROC-AUC (Test) | ROC-AUC (5-fach CV) | Abschlussquote Top-10 % | Recall Top-10 % | Lift Top-10 % |
|---|---|---|---|---|---|
| Entscheidungsbaum (Tiefe 4) | 0,695 | 0,681 ± 0,027 | 38,4 % | 32,8 % | 3,28 |
| Logistische Regression | 0,772 | 0,763 ± 0,003 | 49,3 % | 42,2 % | 4,22 |
| Random Forest | 0,800 | 0,793 ± 0,004 | 50,2 % | 42,9 % | 4,29 |
| LightGBM | 0,808 | 0,796 ± 0,003 | 51,9 % | 44,3 % | 4,43 |
| **XGBoost** | 0,807 | **0,798 ± 0,002** | **53,1 %** | **45,4 %** | **4,54** |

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

## Musteranalyse: Wer schließt ab?

Durchschnittliche Abschlussquote: **11,7 %**

| Gruppe | Abschlussquote | Kunden |
|---|---|---|
| Frühere Kampagne erfolgreich (`poutcome = success`) | **64,7 %** | 1.511 |
| Alter über 65 | **42,6 %** | 751 |
| Studenten | **28,7 %** | 938 |
| Alter 18–25 | 24,0 % | 1.336 |
| Rentner | 22,8 % | 2.264 |
| Kontakt im März / Dezember / September / Oktober | 44–52 % | je < 750 |
| Erster Anruf der Kampagne | 14,6 % | 17.544 |
| Ohne Baukredit | 16,7 % | 20.081 |
| Mit Baukredit | 7,7 % | 25.130 |
| Arbeiter (`blue-collar`) | 7,3 % | 9.732 |
| Kontakt im Mai | 6,7 % | 13.766 |
| Mehr als 10 Anrufe | **3,9 %** | 1.196 |

**Erkenntnisse für das Marketing**

- **Frühere Käufer** sind mit Abstand die beste Zielgruppe – mehr als fünfmal so hohe Quote wie der Durchschnitt.
- **Junge (18–25) und ältere Kunden (über 65)** sowie Studenten und Rentner schließen überdurchschnittlich oft ab; die mittleren Altersgruppen (36–55) am seltensten (9,4 %).
- **Mehr Anrufe bringen nichts:** Die Quote sinkt mit jedem weiteren Anruf, ab mehr als 10 Anrufen auf 3,9 %.
- **Gebundenes Geld bremst:** Kunden mit Baukredit schließen nur halb so oft ab.
- Die Monate mit hoher Quote (März, September, Oktober, Dezember) hatten **sehr wenige Kontakte**; im Mai wurde am meisten angerufen, mit der niedrigsten Quote. Das spricht eher für einen Kampagnen- als einen Kundeneffekt.

## Ausreißer

Extreme Werte gibt es vor allem beim Kontostand (bis 102.127 €, 99. Perzentil 13.165 €), bei der Anzahl der Anrufe (bis 63, 99. Perzentil 16) und bei früheren Kontakten (bis 275, 99. Perzentil 9). Getestet wurde **Winsorizing** auf das 1./99. Perzentil, mit Grenzen, die nur auf den Trainingsdaten gelernt werden.

| Modell | ohne | mit Winsorizing |
|---|---|---|
| Logistische Regression | 0,763 ± 0,003 | 0,764 ± 0,004 |
| XGBoost | 0,798 ± 0,002 | 0,797 ± 0,002 |

**Ergebnis:** kein messbarer Unterschied – beide Änderungen liegen innerhalb der Streuung. Baummodelle sind robust gegen Ausreißer, und die Extremwerte sind echte Kundendaten, keine Fehler. Beibehalten wird deshalb die einfachere Variante ohne Winsorizing.

## Fazit

**Empfehlung: XGBoost.** Es hat die beste Cross-Validation-AUC und die besten Business-Kennzahlen im Top-10 % (Abschlussquote, Recall, Lift). **LightGBM** ist praktisch gleichauf – auf dem Testsplit sogar minimal vorne (0,808 vs. 0,807), in der Cross-Validation knapp dahinter; der Unterschied liegt innerhalb der Streuung. Random Forest folgt kurz dahinter. Wenn Erklärbarkeit oder einfache Wartung wichtiger sind, sind LightGBM oder Random Forest gleichwertige Alternativen. Die logistische Regression ist deutlich schwächer (≈ 0,03 AUC Abstand).

Der **einzelne Entscheidungsbaum** ist am schwächsten und schwankt stark zwischen den Durchläufen (± 0,027 statt ± 0,003). Das zeigt, warum Ensembles aus vielen Bäumen besser und stabiler sind. Dafür ist er komplett als Regeln lesbar und erreicht immer noch den dreifachen Lift gegenüber zufälligen Anrufen.

**Erkenntnisse**

- Bei unausgeglichenen Klassen täuscht Accuracy – ROC-AUC und Lift sagen mehr aus.
- `duration` musste wegen **Data Leakage** raus: Die Gesprächsdauer ist erst nach dem Anruf bekannt, ein Modell damit wäre in der Praxis unbrauchbar.
- Der Testsplit lag leicht über der Cross-Validation (z. B. XGBoost 0,807 vs. 0,798) – die CV-Werte sind die verlässlichere Schätzung. Auf dem Testsplit allein hätte LightGBM knapp gewonnen.

**Nächste Schritte**

- Prüfen, ob Kontaktmonat und `contact_unknown` im Modell bleiben sollten (Kampagnen- statt Kundenmerkmale)
- SHAP-Werte, um die Wirkungsrichtung der Merkmale zu sehen
- CatBoost testen (verarbeitet Kategorien direkt, ohne One-Hot-Encoding)
- Hyperparameter-Tuning und Kalibrierung der Wahrscheinlichkeiten

## Projektstruktur

```
├── data/                  # Rohdaten (nicht im Repo, siehe data/README.md)
├── src/
│   ├── daten_laden.py     # lädt den Datensatz nach data/
│   └── modell.py          # Musteranalyse, Aufbereitung, Modelle, Bewertung
├── dashboard/
│   └── app.py             # Streamlit-Dashboard
├── ergebnisse/            # von modell.py erzeugt, vom Dashboard gelesen
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/daten_laden.py        # einmalig: Datensatz herunterladen
python src/modell.py             # Analyse, Modelle, Ergebnisse speichern
streamlit run dashboard/app.py   # Dashboard im Browser öffnen
```
