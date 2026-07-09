"""
predykcja.py — wczytuje wytrenowane modele i dane, generuje predykcje dla TEST_SEASON
               (2025/26) i zapisuje wyniki do pliku JSON.

Uruchom po trening.py.
"""

import pandas as pd
import numpy as np
import pickle
import json
import os
from Metryka import Metryka_ile_trafionych, Metryka_pkt

# Prawdziwe wyniki sezonu 2025/26

# NBA Team
TRUE_NBA_2526 = {
    # First Team
    "Shai Gilgeous-Alexander": 1,
    "Nikola Jokic":            1,
    "Victor Wembanyama":       1,
    "Luka Doncic":             1,
    "Cade Cunningham":         1,
    # Second Team
    "Jaylen Brown":            2,
    "Kawhi Leonard":           2,
    "Donovan Mitchell":        2,
    "Kevin Durant":            2,
    "Jalen Brunson":           2,
    # Third Team
    "Tyrese Maxey":            3,
    "Jamal Murray":            3,
    "Jalen Johnson":           3,
    "Jalen Duren":             3,
    "Chet Holmgren":           3,
}

# Rookie Team
TRUE_ROOKIE_2526 = {
    # First Team
    "Cedric Coward":   1,
    "Dylan Harper":    1,
    "Cooper Flagg":    1,
    "Kon Knueppel":    1,
    "VJ Edgecombe":    1,
    # Second Team
    "Derik Queen":     2,
    "Ace Bailey":      2,
    "Maxime Raynaud":  2,
    "Collin Murray-Boyles": 2,
    "Jeremiah Fears":  2,
}

def build_actual_list(top_players_names, true_dict):
    return [true_dict.get(name, 0) for name in top_players_names]

# Wczytanie danych i modeli

with open("dane_prepared.pkl", "rb") as f:
    dane = pickle.load(f)

with open("modele.pkl", "rb") as f:
    modele = pickle.load(f)

df             = dane["df"]
model_features = modele["model_features"]
TEST_SEASON    = modele["test_season"]
FILTER_NBA     = modele["filter_nba"]
FILTER_ROOKIE  = modele["filter_rookie"]

MIN_GAMES_NBA      = FILTER_NBA["MIN_GAMES"]
MIN_POINTS_NBA     = FILTER_NBA["MIN_POINTS"]
MIN_MINUTES_NBA    = FILTER_NBA["MIN_MINUTES"]
MIN_GAMES_ROOKIE   = FILTER_ROOKIE["MIN_GAMES"]
MIN_POINTS_ROOKIE  = FILTER_ROOKIE["MIN_POINTS"]
MIN_MINUTES_ROOKIE = FILTER_ROOKIE["MIN_MINUTES"]

# Funkcje pomocnicze

def filter_players(data, MIN_GAMES=0, MIN_POINTS=0, MIN_MINUTES=0):
    return data[
        (data['gamesPlayed'] >= MIN_GAMES) &
        (data['points']      >= MIN_POINTS) &
        (data['numMinutes']  >= MIN_MINUTES)
    ].copy()

def encode_cols(df_to_encode, cols_to_encode, reference_categories):
    df_out = df_to_encode.copy()
    for col in cols_to_encode:
        categories = reference_categories[col]
        cat_type   = pd.CategoricalDtype(categories=categories)
        df_out[col] = df_out[col].astype(str).astype(cat_type).cat.codes
    return df_out


def compute_probs_weighted(model, X, weight_map):
    classes = list(model.classes_)
    proba   = model.predict_proba(X)
    probs   = np.zeros(X.shape[0])
    for cls, weight in weight_map.items():
        if cls in classes:
            probs += proba[:, classes.index(cls)] * weight
    return probs

# Dane testowe

test_raw = df[df['season'] == TEST_SEASON].copy()

if test_raw.empty:
    print(f"BRAK DANYCH dla sezonu {TEST_SEASON}. Sprawdź plik CSV.")
    exit(1)

print(f"Sezon testowy: {TEST_SEASON} — {len(test_raw)} graczy")

# Predykcja dla każdego modelu

all_predictions = {}

for model_name, res in modele["results"].items():
    print(f"\n{'='*65}")
    print(f"  PREDYKCJA: {model_name}")
    print(f"{'='*65}")

    model          = res["model"]
    model_rookie   = res["model_rookie"]
    scaler         = res["scaler"]
    scaler_rookie  = res["scaler_rookie"]
    cols_to_encode = res["cols_to_encode"]

    # Odtworzenie kategorii z danych treningowych
    df_train = df[df['season'] <= modele["train_end_season"]].copy()
    ref_cats = {col: df_train[col].astype(str).unique().tolist() for col in cols_to_encode}

    # Enkodowanie danych testowych
    test_encoded = encode_cols(test_raw, cols_to_encode, ref_cats)

    X_test = scaler.transform(test_encoded[model_features])
    probs  = compute_probs_weighted(model, X_test, weight_map={1: 8, 2: 5, 3: 5})
    test_encoded['Probability'] = probs

    # ALL-NBA
    filtered_nba = filter_players(test_encoded, MIN_GAMES_NBA, MIN_POINTS_NBA, MIN_MINUTES_NBA)
    print(f"  Graczy po filtracji NBA: {len(filtered_nba)}")

    top15 = filtered_nba.nlargest(15, 'Probability')

    # Odczyt imion i nazwisk z oryginalnego df
    player_names = (
        df.loc[top15.index, 'firstName'].astype(str) + " " +
        df.loc[top15.index, 'lastName'].astype(str)
    )

    nba_list = []
    print(f"\n  TOP 15 ALL-NBA ({TEST_SEASON}):")
    print(f"  {'Poz':<5} | {'Zawodnik':<25} | {'Szansa':<8}")
    print(f"  {'-'*45}")
    for rank, (idx, row) in enumerate(top15.iterrows(), 1):
        name = player_names.loc[idx]
        nba_list.append({
            "rank":        rank,
            "player":      name,
            "probability": round(float(row['Probability']), 4),
            "personId":    int(df.loc[idx, 'personId']) if 'personId' in df.columns else None,
        })
        print(f"  {rank:<5} | {name:<25} | {row['Probability']:.4f}")

    # ALL-ROOKIE

    test_rookie = test_encoded[test_encoded['isrookie'] == 1].copy()
    rookie_list = []

    if not test_rookie.empty:
        X_test_rookie  = scaler_rookie.transform(test_rookie[model_features])
        probs_r        = compute_probs_weighted(model_rookie, X_test_rookie, weight_map={1: 1, 2: 1})
        test_rookie['Probability_rookie'] = probs_r

        filtered_rookie = filter_players(test_rookie, MIN_GAMES_ROOKIE, MIN_POINTS_ROOKIE, MIN_MINUTES_ROOKIE)
        print(f"\n  Graczy po filtracji ROOKIE: {len(filtered_rookie)}")

        top10_r = filtered_rookie.nlargest(10, 'Probability_rookie')
        player_names_r = (
            df.loc[top10_r.index, 'firstName'].astype(str) + " " +
            df.loc[top10_r.index, 'lastName'].astype(str)
        )

        print(f"\n  TOP 10 ALL-ROOKIE ({TEST_SEASON}):")
        print(f"  {'Poz':<5} | {'Zawodnik':<25} | {'Szansa':<8}")
        print(f"  {'-'*45}")
        for rank, (idx, row) in enumerate(top10_r.iterrows(), 1):
            name = player_names_r.loc[idx]
            rookie_list.append({
                "rank":        rank,
                "player":      name,
                "probability": round(float(row['Probability_rookie']), 4),
                "personId":    int(df.loc[idx, 'personId']) if 'personId' in df.columns else None,
            })
            print(f"  {rank:<5} | {name:<25} | {row['Probability_rookie']:.4f}")
    else:
        print(f"\n  BRAK ROOKIES w danych dla sezonu {TEST_SEASON}")

    # METRYKI (tylko terminal)

    nba_names    = [p["player"] for p in nba_list]
    rookie_names = [p["player"] for p in rookie_list]

    actual_nba    = build_actual_list(nba_names,    TRUE_NBA_2526)
    actual_rookie = build_actual_list(rookie_names, TRUE_ROOKIE_2526)

    # Uzupełnienie do wymaganej długości jeśli model zwrócił mniej niż 15/10
    actual_nba    = (actual_nba    + [0] * 15)[:15]
    actual_rookie = (actual_rookie + [0] * 10)[:10]

    m_hit = Metryka_ile_trafionych(actual_nba, actual_rookie)
    m_pkt = Metryka_pkt(actual_nba, actual_rookie)

    print(f"\n  {'─'*55}")
    print(f"  METRYKI — {model_name} | Sezon {TEST_SEASON}")
    print(f"  {'─'*55}")
    print(f"  Hit_Rate  NBA:    {m_hit[0]:.1%}  ({int(round(m_hit[0]*15))}/15 trafionych)")
    print(f"  Hit_Rate  Rookie: {m_hit[1]:.1%}  ({int(round(m_hit[1]*10))}/10 trafionych)")
    print(f"  Hit_Rate  AVG:    {(m_hit[0]+m_hit[1])/2:.1%}")
    print(f"  Pkt_Score NBA:    {m_pkt[0]:.1%}")
    print(f"  Pkt_Score Rookie: {m_pkt[1]:.1%}")
    print(f"  Pkt_Score AVG:    {(m_pkt[0]+m_pkt[1])/2:.1%}")
    print(f"  {'─'*55}")

    all_predictions[model_name] = {
        "season":     TEST_SEASON,
        "all_nba":    nba_list,
        "all_rookie": rookie_list,
    }

# Zapis do JSON

for model_name, res in all_predictions.items():
    nba    = res["all_nba"]
    rookie = res["all_rookie"]

    output_formatted = {
        "first all-nba team":        [p["player"] for p in nba[0:5]],
        "second all-nba team":       [p["player"] for p in nba[5:10]],
        "third all-nba team":        [p["player"] for p in nba[10:15]],
        "first rookie all-nba team": [p["player"] for p in rookie[0:5]],
        "second rookie all-nba team":[p["player"] for p in rookie[5:10]],
    }

    output_path = "wynik.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_formatted, f, ensure_ascii=False, indent=2)

    print(f"\nPredykcje zapisane do: {output_path}")
