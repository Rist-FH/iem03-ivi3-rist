"""
Erzeugt die Datenquellen für das Tableau-Dashboard (HBSC_Bewegung_Alkohol.twb).

Die Logik entspricht 1:1 der Datentransformation aus Template_DataExploration.ipynb
(Aufgabe 7). Das Notebook selbst wird nicht verändert.

Aufruf (aus dem Projektordner):
    python3 Tableau/prepare_tableau_data.py

Ausgabe in Tableau/Data/:
    hbsc_tableau.csv       aggregierte Personendaten (Welle x Land x Geschlecht x Alter x
                           Bewegungstage x Betrunkenheitsstufe) mit Fallzahl n  -> F1, F2, F3
    hbsc_trend.csv         F4: 30 Länder mit vollständiger Zeitreihe + Ø aller Länder
    hbsc_overview.csv      Aufgabe 3/4: Größe des Datensatzes je Welle
    hbsc_availability.csv  Aufgabe 4: welche Variable gibt es in welcher Welle
    hbsc_attributes.csv    Aufgabe 8: Attributtypen, Klassen, Wertebereiche
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "Tableau" / "Data"
OUT.mkdir(parents=True, exist_ok=True)

FILES = {2001: "data/HBSC2001OAed1.0_F4.csv",
         2006: "data/HBSC2006OAed1.0_F1.csv",
         2010: "data/HBSC2010OAed1.0_F4.csv",
         2014: "data/HBSC2014OAed1.1_F1.csv",
         2018: "data/HBSC2018OAed1.1.csv"}

# Deutsche Namen wie im Notebook; englischer Name für die Kartendarstellung in Tableau
# (Teilregionen werden für die Karte dem Staat zugeordnet).
COUNTRIES = {
    8000: ('Albanien', 'Albania'), 31000: ('Aserbaidschan', 'Azerbaijan'),
    40000: ('Österreich', 'Austria'), 51000: ('Armenien', 'Armenia'),
    56001: ('Belgien (flämisch)', 'Belgium'), 56002: ('Belgien (französisch)', 'Belgium'),
    100000: ('Bulgarien', 'Bulgaria'), 124000: ('Kanada', 'Canada'),
    191000: ('Kroatien', 'Croatia'), 203000: ('Tschechien', 'Czech Republic'),
    208000: ('Dänemark', 'Denmark'), 233000: ('Estland', 'Estonia'),
    246000: ('Finnland', 'Finland'), 250000: ('Frankreich', 'France'),
    268000: ('Georgien', 'Georgia'), 276000: ('Deutschland', 'Germany'),
    300000: ('Griechenland', 'Greece'), 304000: ('Grönland', 'Greenland'),
    348000: ('Ungarn', 'Hungary'), 352000: ('Island', 'Iceland'),
    372000: ('Irland', 'Ireland'), 376000: ('Israel', 'Israel'),
    380000: ('Italien', 'Italy'), 398000: ('Kasachstan', 'Kazakhstan'),
    428000: ('Lettland', 'Latvia'), 440000: ('Litauen', 'Lithuania'),
    442000: ('Luxemburg', 'Luxembourg'), 470000: ('Malta', 'Malta'),
    498000: ('Moldau', 'Moldova'), 528000: ('Niederlande', 'Netherlands'),
    578000: ('Norwegen', 'Norway'), 616000: ('Polen', 'Poland'),
    620000: ('Portugal', 'Portugal'), 642000: ('Rumänien', 'Romania'),
    643000: ('Russland', 'Russia'), 688000: ('Serbien', 'Serbia'),
    703000: ('Slowakei', 'Slovakia'), 705000: ('Slowenien', 'Slovenia'),
    724000: ('Spanien', 'Spain'), 752000: ('Schweden', 'Sweden'),
    756000: ('Schweiz', 'Switzerland'), 792000: ('Türkei', 'Turkey'),
    804000: ('Ukraine', 'Ukraine'), 807000: ('Nordmazedonien', 'North Macedonia'),
    826001: ('England', 'United Kingdom'), 826002: ('Schottland', 'United Kingdom'),
    826003: ('Wales', 'United Kingdom'), 840000: ('USA', 'United States'),
}
DRUNK_LABELS = {1: '1 = nie', 2: '2 = einmal', 3: '3 = 2-3-mal', 4: '4 = 4-10-mal', 5: '5 = mehr als 10-mal'}


def to_numeric_safe(col):
    numeric = pd.to_numeric(col.astype(str).str.strip().str.replace(',', '.', regex=False), errors='coerce')
    return numeric.replace(-99, np.nan)


# ---------------------------------------------------------------- 1) Laden
raw = {}
for year, path in FILES.items():
    df = pd.read_csv(ROOT / path, sep=";" if year == 2018 else ",", encoding="utf-8-sig", low_memory=False)
    df.columns = df.columns.str.lower()
    raw[year] = df
    print(f"geladen {year}: {df.shape}")

# ---------------------------------------------------------------- 3/4) Übersicht + Verfügbarkeit
column_map = ["physact60", "drunk", "drink30d", "alc30d_2", "alcltm", "alcofreq", "sampleweights", "weight"]
avail_rows = []
for y, d in raw.items():
    for v in column_map:
        avail_rows.append({"variable": v, "wave": str(y), "verfuegbar": "ja" if v in d.columns else "nein"})
    avail_rows.append({"variable": "drunk (2018: drunkltm)", "wave": str(y),
                       "verfuegbar": "ja" if ("drunk" in d.columns or "drunkltm" in d.columns) else "nein"})
pd.DataFrame(avail_rows).to_csv(OUT / "hbsc_availability.csv", index=False)

# ---------------------------------------------------------------- 7) Transformation (wie Notebook)
parts = []
for wave, data in raw.items():
    alcohol_col = 'drunkltm' if wave == 2018 else 'drunk'
    parts.append(pd.DataFrame({
        'wave': wave,
        'country_code': to_numeric_safe(data['countryno']),
        'sex_code': to_numeric_safe(data['sex']),
        'agecat': to_numeric_safe(data['agecat']),
        'sport_days': to_numeric_safe(data['physact60']),
        'drunk_lifetime': to_numeric_safe(data[alcohol_col]),
    }))
hbsc = pd.concat(parts, ignore_index=True)
for col, codes in {'sex_code': [1, 2], 'agecat': [1, 2, 3],
                   'sport_days': range(8), 'drunk_lifetime': range(1, 6)}.items():
    hbsc[col] = hbsc[col].where(hbsc[col].isin(codes))
hbsc['country'] = hbsc['country_code'].map({k: v[0] for k, v in COUNTRIES.items()})
hbsc = hbsc.dropna(subset=['country', 'sex_code', 'agecat', 'sport_days', 'drunk_lifetime']).copy()
hbsc['map_country'] = hbsc['country_code'].map({k: v[1] for k, v in COUNTRIES.items()})
hbsc['sex'] = hbsc['sex_code'].map({1: 'Junge', 2: 'Mädchen'})
hbsc['age_group'] = hbsc['agecat'].map({1: '11 Jahre', 2: '13 Jahre', 3: '15 Jahre'})
hbsc['sport_days'] = hbsc['sport_days'].astype(int)
hbsc['drunk_lifetime'] = hbsc['drunk_lifetime'].astype(int)
hbsc['drunk_ever'] = (hbsc['drunk_lifetime'] > 1).astype(int)
hbsc['country_code'] = hbsc['country_code'].astype(int)
print(f"finaler Personendatensatz: {len(hbsc):,} Zeilen")

# Land-Altersgruppen mit gültigen Daten in allen 5 Wellen (Trendtabelle F4)
waves_per = hbsc.groupby(['country', 'age_group'])['wave'].nunique()
complete = set(waves_per[waves_per == len(FILES)].index)
hbsc['in_trend'] = [int((c, a) in complete) for c, a in zip(hbsc['country'], hbsc['age_group'])]

# Aggregation auf Zellen – Tableau rechnet daraus Anteile/Mittelwerte exakt wie pandas:
#   Anteil betrunken = SUM(n_drunk)/SUM(n),  Ø Bewegungstage = SUM(sport_sum)/SUM(n)
keys = ['wave', 'country_code', 'country', 'map_country', 'sex', 'age_group',
        'sport_days', 'drunk_lifetime', 'in_trend']
agg = hbsc.groupby(keys).size().rename('n').reset_index()
agg['drunk_label'] = agg['drunk_lifetime'].map(DRUNK_LABELS)
agg['n_drunk'] = agg['n'] * (agg['drunk_lifetime'] > 1)
agg['sport_sum'] = agg['n'] * agg['sport_days']
agg['wave'] = agg['wave'].astype(str)
agg = agg[['wave', 'country_code', 'country', 'map_country', 'sex', 'age_group', 'sport_days',
           'drunk_lifetime', 'drunk_label', 'in_trend', 'n', 'n_drunk', 'sport_sum']]
agg.to_csv(OUT / "hbsc_tableau.csv", index=False, encoding="utf-8")
print(f"hbsc_tableau.csv: {len(agg):,} Zeilen")

# Übersicht je Welle (Aufgabe 3/4)
final_per_wave = hbsc.groupby('wave').size()
ov = []
for y, d in raw.items():
    ov += [{"wave": str(y), "kennzahl": "1. Zeilen (Befragte)", "ordnung": 1, "wert": d.shape[0]},
           {"wave": str(y), "kennzahl": "2. Spalten", "ordnung": 2, "wert": d.shape[1]},
           {"wave": str(y), "kennzahl": "3. Länder/Regionen", "ordnung": 3, "wert": d.countryno.nunique()},
           {"wave": str(y), "kennzahl": "4. Verwendete Befragte", "ordnung": 4, "wert": int(final_per_wave[y])},
           {"wave": str(y), "kennzahl": "5. Ausgeschlossene Befragte", "ordnung": 5,
            "wert": d.shape[0] - int(final_per_wave[y])}]
pd.DataFrame(ov).to_csv(OUT / "hbsc_overview.csv", index=False)

# Attributtypen (Aufgabe 8)
attr = [
    ("wave", "quantitativ (zeitlich, diskret)", "-", "2001 bis 2018"),
    ("country_code", "nominal (Identifikator)", str(hbsc.country_code.nunique()), "-"),
    ("country", "nominal", str(hbsc.country.nunique()), "-"),
    ("sex", "nominal", "2", "Junge, Mädchen"),
    ("age_group", "ordinal", "3", "11 Jahre, 13 Jahre, 15 Jahre"),
    ("sport_days", "quantitativ (diskret, 0-7)", "-", f"{hbsc.sport_days.min()} bis {hbsc.sport_days.max()}"),
    ("drunk_lifetime", "ordinal", "5", "1, 2, 3, 4, 5"),
    ("drunk_ever", "nominal (binär)", "2", "0, 1"),
]
pd.DataFrame(attr, columns=["spalte", "attributtyp", "eindeutige_klassen", "wertebereich"]) \
  .assign(ordnung=range(1, len(attr) + 1)).to_csv(OUT / "hbsc_attributes.csv", index=False)

# ---------------------------------------------------------------- F4 Trend (wie Notebook)
trend = hbsc[hbsc.in_trend == 1]
f4 = (trend.groupby(['country', 'wave'])
      .agg(n=('drunk_ever', 'size'), sport_mean=('sport_days', 'mean'), drunk_pct=('drunk_ever', 'mean'))
      .reset_index())
f4['drunk_pct'] *= 100
f4['linie'] = 'Einzelnes Land'
avg = f4.groupby('wave')[['sport_mean', 'drunk_pct']].mean().reset_index()
avg['n'] = f4.groupby('wave')['n'].sum().values
avg['country'] = f'Ø aller {f4.country.nunique()} Länder'
avg['linie'] = avg['country']
f4_out = pd.concat([f4, avg[f4.columns]], ignore_index=True)
f4_out['wave'] = f4_out['wave'].astype(str)
f4_out['sport_mean'] = f4_out['sport_mean'].round(4)
f4_out['drunk_share'] = (f4_out['drunk_pct'] / 100).round(5)
f4_out = f4_out.drop(columns='drunk_pct')
f4_out.to_csv(OUT / "hbsc_trend.csv", index=False, encoding="utf-8")

# ---------------------------------------------------------------- Kontrollwerte (Abgleich Notebook)
f1 = hbsc.groupby('sport_days').drunk_ever.mean() * 100
print("F1 Anteil betrunken je Bewegungstag:", f1.round(1).to_dict())
c18 = (hbsc[hbsc.wave == 2018].groupby('country')
       .agg(n=('drunk_ever', 'size'), s=('sport_days', 'mean'), d=('drunk_ever', 'mean')))
print(f"F3 r(2018) = {c18.s.corr(c18.d):.2f}; Ø Bewegung = {c18.s.mean():.2f}; Ø Anteil = {c18.d.mean()*100:.1f} %")
print("F4 Ø:", avg[['wave', 'sport_mean', 'drunk_pct']].round(2).to_dict('records'))
print(f"F4 Länder: {f4.country.nunique()}")
