"""Lädt den UCI-Datensatz "Bank Marketing" herunter und legt bank-full.csv in data/ ab.

Einmal ausführen:  python src/daten_laden.py
"""

import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main():
    DATA_DIR.mkdir(exist_ok=True)
    ziel = DATA_DIR / "bank-full.csv"

    if ziel.exists():
        print(f"Schon vorhanden: {ziel}")
        return

    print("Lade Datensatz herunter ...")
    with urllib.request.urlopen(URL) as antwort:
        aussen = zipfile.ZipFile(io.BytesIO(antwort.read()))

    # Im Download steckt nochmal bank.zip, darin bank-full.csv
    innen = zipfile.ZipFile(io.BytesIO(aussen.read("bank.zip")))
    innen.extract("bank-full.csv", DATA_DIR)

    print(f"Fertig: {ziel}")


if __name__ == "__main__":
    main()
