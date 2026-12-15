"""Dashboard: Produktaffinitätsmodell Bank Marketing

Starten:  streamlit run dashboard/app.py
Vorher:   python src/modell.py   (erzeugt die Dateien in ergebnisse/)
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ERGEBNIS_DIR = ROOT / "ergebnisse"

# Farben: ein Akzent für das Wichtige, Grau für den Rest
AKZENT = "#257de0"
ZWEITE = "#f47230"
DRITTE = "#00b894"
GRAU = "#b4b4b4"
GRAU_DUNKEL = "#666666"

st.set_page_config(page_title="Produktaffinität – Bank Marketing", layout="wide")


# ---------------------------------------------------------------------------
# Daten laden
# ---------------------------------------------------------------------------
@st.cache_data
def lade_daten():
    df = pd.read_csv(DATA_DIR / "bank-full.csv", sep=";")
    df["Abschluss"] = df["y"].eq("yes").astype(int)
    df["Altersgruppe"] = pd.cut(df["age"], bins=[17, 25, 35, 45, 55, 65, 100],
                                labels=["18-25", "26-35", "36-45", "46-55", "56-65", "über 65"])
    df["Anrufe"] = pd.cut(df["campaign"], bins=[0, 1, 2, 3, 5, 10, 100],
                          labels=["1", "2", "3", "4-5", "6-10", "über 10"])
    return df


@st.cache_data
def lade_ergebnisse():
    return (pd.read_csv(ERGEBNIS_DIR / "modellvergleich.csv"),
            pd.read_csv(ERGEBNIS_DIR / "gain_kurve.csv"),
            pd.read_csv(ERGEBNIS_DIR / "feature_importance.csv"))


if not (DATA_DIR / "bank-full.csv").exists():
    st.error("data/bank-full.csv fehlt – siehe data/README.md.")
    st.stop()
if not (ERGEBNIS_DIR / "modellvergleich.csv").exists():
    st.error("Noch keine Modellergebnisse – bitte zuerst `python src/modell.py` ausführen.")
    st.stop()

df = lade_daten()
vergleich, gain, wichtigkeit = lade_ergebnisse()
durchschnitt = df["Abschluss"].mean()
bestes = vergleich.sort_values("AUC_CV", ascending=False).iloc[0]


def quote_nach(spalte):
    """Kunden und Abschlussquote je Gruppe."""
    return (df.groupby(spalte, observed=True)["Abschluss"]
            .agg(Kunden="size", Abschlussquote="mean")
            .reset_index())


def p(x):
    return f"{x:.0%}".replace("%", " %")


def zahl(x):
    return f"{x:.1f}".replace(".", ",")


# ---------------------------------------------------------------------------
# Kopf und Kennzahlen
# ---------------------------------------------------------------------------
st.title("Produktaffinität: Wer schließt eine Festgeldanlage ab?")
st.caption("UCI Bank Marketing (Moro et al., 2014) · Direktmarketing einer portugiesischen Bank · "
           "Vorbereitungsprojekt")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Kunden", f"{len(df):,}".replace(",", "."))
k2.metric("Abschlussquote gesamt", f"{durchschnitt * 100:.1f} %".replace(".", ","))
k3.metric(f"Bestes Modell (AUC {bestes['AUC_CV']:.3f})".replace(".", ","), bestes["Modell"])
k4.metric("Lift in den Top 10 %", f"{zahl(bestes['Lift_Top10'])}×")
k5.metric("Käufer erreicht mit 10 % der Anrufe", p(bestes["Recall_Top10"]))


# ---------------------------------------------------------------------------
# Wichtigste Erkenntnisse (aus den Daten berechnet)
# ---------------------------------------------------------------------------
poutcome = quote_nach("poutcome").set_index("poutcome")["Abschlussquote"]
beruf = quote_nach("job").sort_values("Abschlussquote", ascending=False)
alter = quote_nach("Altersgruppe").set_index("Altersgruppe")["Abschlussquote"]
anrufe = quote_nach("Anrufe").set_index("Anrufe")["Abschlussquote"]
kredit = quote_nach("housing").set_index("housing")["Abschlussquote"]



st.subheader("Wichtigste Erkenntnisse")
st.markdown(f"""
- **Frühere Käufer sind die beste Zielgruppe:** Wer bei der letzten Kampagne abgeschlossen hat,
  schließt zu **{p(poutcome.get('success', 0))}** wieder ab, rund {zahl(poutcome.get('success', 0) / durchschnitt)}-mal so oft
  wie der Durchschnitt ({p(durchschnitt)}).
- **Jung und Alt:** Kunden **über 65** ({p(alter.get('über 65', 0))}) und **18–25** ({p(alter.get('18-25', 0))})
  sowie **{beruf.iloc[0]['job']}** ({p(beruf.iloc[0]['Abschlussquote'])}) und
  **{beruf.iloc[1]['job']}** ({p(beruf.iloc[1]['Abschlussquote'])}) schließen deutlich häufiger ab.
- **Mehr Anrufe helfen nicht:** Beim ersten Anruf liegt die Quote bei {p(anrufe.get('1', 0))},
  ab über 10 Anrufen nur noch bei {p(anrufe.get('über 10', 0))}.
- **Gebundenes Geld bremst:** Mit Baukredit {p(kredit.get('yes', 0))}, ohne {p(kredit.get('no', 0))}.
- **Das Modell lohnt sich:** Mit dem Modell {bestes['Modell']} erreicht man mit 10 % der Anrufe
  **{p(bestes['Recall_Top10'])} aller Käufer**, rund {zahl(bestes['Lift_Top10'])}-mal so effizient wie zufällig.
""")

st.divider()


# ---------------------------------------------------------------------------
# Musteranalyse
# ---------------------------------------------------------------------------
st.subheader("Musteranalyse: Abschlussquote nach Kundengruppen")

merkmale = {
    "Ergebnis der früheren Kampagne": ("poutcome", True),
    "Beruf": ("job", True),
    "Altersgruppe": ("Altersgruppe", False),
    "Anzahl Anrufe in dieser Kampagne": ("Anrufe", False),
    "Kontaktmonat": ("month", True),
    "Baukredit": ("housing", True),
    "Privatkredit": ("loan", True),
}
auswahl = st.selectbox("Merkmal", list(merkmale))
spalte, sortieren = merkmale[auswahl]
tabelle = quote_nach(spalte)
if sortieren:
    tabelle = tabelle.sort_values("Abschlussquote", ascending=False)
tabelle[spalte] = tabelle[spalte].astype(str)

fig = go.Figure(go.Bar(
    x=tabelle[spalte], y=tabelle["Abschlussquote"] * 100,
    marker=dict(color=[AKZENT if q > durchschnitt else GRAU for q in tabelle["Abschlussquote"]],
                cornerradius=4),
    customdata=tabelle["Kunden"],
    hovertemplate="<b>%{x}</b><br>Abschlussquote: %{y:.1f} %<br>Kunden: %{customdata:,}<extra></extra>",
))
fig.add_hline(y=durchschnitt * 100, line_dash="dash", line_color=GRAU_DUNKEL, line_width=1,
              annotation_text=f"Durchschnitt {durchschnitt * 100:.1f} %".replace(".", ","), annotation_position="top right")
fig.update_layout(yaxis_title="Abschlussquote (%)", xaxis_title=None, height=380,
                  margin=dict(t=30, b=10), bargap=0.3)
st.plotly_chart(fig, width="stretch")
st.caption("Blau = über dem Durchschnitt, grau = darunter.")

with st.expander("Tabelle anzeigen"):
    st.dataframe(tabelle.assign(Abschlussquote=(tabelle["Abschlussquote"] * 100).round(1))
                 .rename(columns={"Abschlussquote": "Abschlussquote (%)"}),
                 hide_index=True, width="stretch")

st.divider()


# ---------------------------------------------------------------------------
# Modellvergleich und Gain-Kurve
# ---------------------------------------------------------------------------
links, rechts = st.columns(2)

with links:
    st.subheader("Modellvergleich")
    v = vergleich.sort_values("AUC_CV")
    fig = go.Figure(go.Bar(
        x=v["AUC_CV"], y=v["Modell"], orientation="h",
        marker=dict(color=[AKZENT if m == bestes["Modell"] else GRAU for m in v["Modell"]],
                    cornerradius=4),
        text=v["AUC_CV"].map(lambda a: f"{a:.3f}".replace(".", ",")),
        textposition="inside", insidetextanchor="end",
        textfont=dict(color=["#ffffff" if m == bestes["Modell"] else "#191919" for m in v["Modell"]]),
        customdata=v["AUC_CV_Std"],
        hovertemplate="<b>%{y}</b><br>ROC-AUC (CV): %{x:.3f} ± %{customdata:.3f}<extra></extra>",
    ))
    fig.update_layout(xaxis=dict(title="ROC-AUC (5-fache Cross-Validation)", range=[0.5, 0.85]),
                      height=340, margin=dict(t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("0,5 = Zufall, 1,0 = perfekt. Die Streuung über die 5 Durchläufe steht in der Tabelle unten.")

with rechts:
    st.subheader("Gain-Kurve: Wie viele Käufer erreicht man?")
    linien = [(bestes["Modell"], AKZENT)]
    for name, farbe in [("Logistische Regression", ZWEITE), ("Entscheidungsbaum", DRITTE)]:
        if name != bestes["Modell"] and name in gain.columns:
            linien.append((name, farbe))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=gain["Anteil_kontaktiert"], y=gain["Anteil_kontaktiert"],
                             name="Zufällig anrufen", mode="lines",
                             line=dict(color=GRAU, dash="dash", width=2)))
    for name, farbe in linien:
        fig.add_trace(go.Scatter(x=gain["Anteil_kontaktiert"], y=gain[name], name=name,
                                 mode="lines", line=dict(color=farbe, width=2)))
    fig.add_vline(x=10, line_color=GRAU, line_width=1)
    fig.update_layout(xaxis_title="Angerufene Kunden (beste x % nach Score)",
                      yaxis_title="Erreichte Käufer (%)", height=340, margin=dict(t=10, b=10),
                      hovermode="x unified", legend=dict(orientation="h", y=-0.25))
    fig.update_traces(hovertemplate="%{y:.0f} %")
    st.plotly_chart(fig, width="stretch")
    st.caption("Je weiter die Kurve über der gestrichelten Linie liegt, desto besser sortiert das Modell.")

with st.expander("Alle Kennzahlen als Tabelle"):
    t = vergleich.sort_values("AUC_CV", ascending=False).copy()
    for c in ["Quote_Top10", "Recall_Top10"]:
        t[c] = (t[c] * 100).round(1)
    st.dataframe(t.round(3).rename(columns={
        "AUC_Test": "AUC Test", "AUC_CV": "AUC CV", "AUC_CV_Std": "± Streuung",
        "Quote_Top10": "Abschlussquote Top 10 % (%)", "Recall_Top10": "Recall Top 10 % (%)",
        "Lift_Top10": "Lift Top 10 %"}), hide_index=True, width="stretch")

st.divider()


# ---------------------------------------------------------------------------
# Feature Importance und Methodik
# ---------------------------------------------------------------------------
links, rechts = st.columns([3, 2])

with links:
    st.subheader("Wichtigste Merkmale (XGBoost)")
    w = wichtigkeit.head(10).sort_values("Wichtigkeit")
    fig = px.bar(w, x="Wichtigkeit", y="Merkmal", orientation="h")
    fig.update_traces(marker_color=AKZENT, marker_cornerradius=4,
                      hovertemplate="<b>%{y}</b><br>Wichtigkeit: %{x:.3f}<extra></extra>")
    fig.update_layout(height=380, margin=dict(t=10, b=10), yaxis_title=None)
    st.plotly_chart(fig, width="stretch")
    st.caption("Zeigt, wie stark sich das Modell auf ein Merkmal stützt – nicht, in welche Richtung es wirkt.")

with rechts:
    st.subheader("Methodik und Einordnung")
    st.markdown("""
- **Kein Data Leakage:** Die Gesprächsdauer wurde entfernt, weil sie erst *nach* dem Anruf bekannt ist.
- **Accuracy täuscht:** „Immer nein“ hätte schon 88 % Accuracy. Bewertet wird deshalb mit ROC-AUC und Lift.
- **Absicherung:** 5-fache stratifizierte Cross-Validation auf den Trainingsdaten, Testdaten unberührt.
- **Ausreißer:** Winsorizing (1./99. Perzentil) brachte keinen messbaren Unterschied – die Extremwerte
  sind echte Kundendaten, Baummodelle sind robust dagegen.
- **Kritisch prüfen:** Kontaktmonat und „Kontaktweg unbekannt“ beschreiben eher die Kampagne bzw.
  die Datenqualität als den Kunden.
""")
