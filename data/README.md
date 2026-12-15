# Daten

Die Rohdaten liegen nicht im Repository.

**Automatisch:** `python src/daten_laden.py`

**Manuell:**

1. Auf https://archive.ics.uci.edu/dataset/222/bank+marketing die ZIP-Datei herunterladen
2. Entpacken – darin liegt `bank.zip`, darin `bank-full.csv`
3. `bank-full.csv` in diesen Ordner (`data/`) legen

Hinweis: Die Datei ist mit **Semikolon** getrennt:

```python
df = pd.read_csv("data/bank-full.csv", sep=";")
```
