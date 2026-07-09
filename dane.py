"""
dane.py — wczytanie, filtrowanie i zapis przygotowanych danych do pliku pickle.
Uruchomić przed trening.py i predykcja.py.

Komenda mflow:
mlflow ui --backend-store-uri "file:///C:/Projekty pycharm/2 stopien/WZUM/WZUM/Projekt_NBA/mlruns"
"""

import pandas as pd
import pickle
import os

# Konfiguracja

SEZON_OD        = "1996/97"
TRAIN_END_SEASON = "2024/25"
TEST_SEASON      = "2025/26"
OUTPUT_FILE      = "dane_prepared.pkl"

# Cechy

ALL_FEATURES = [
    'firstName', 'lastName', 'personId', 'season', 'gamesPlayed', 'playerteamId', 'playerteamName', 'country',
    'heightInches', 'bodyWeightLbs', 'age', 'startingPosition', 'points', 'assists', 'reboundsTotal',
    'reboundsOffensive', 'reboundsDefensive', 'fieldGoalsMade', 'fieldGoalsAttempted', 'threePointersMade',
    'threePointersAttempted', 'freeThrowsMade', 'freeThrowsAttempted', 'steals', 'blocks', 'blocksAgainst',
    'turnovers', 'doubleDouble', 'tripleDouble', 'possessions', 'pointsOffTurnovers', 'pointsSecondChance',
    'pointsFastBreak', 'pointsInPaint', 'opponentPointsOffTurnovers', 'opponentPointsSecondChance',
    'opponentPointsFastBreak', 'opponentPointsInPaint', 'win', 'numMinutes', 'foulsPersonal', 'foulsAgainst',
    'plusMinusPoints', 'estimatedOffensiveRating', 'offensiveRating', 'estimatedDefensiveRating',
    'defensiveRating', 'estimatedNetRating', 'netRating', 'assistPercentage', 'assistToTurnoverRatio',
    'assistRatio', 'offensiveReboundPercentage', 'defensiveReboundPercentage', 'reboundPercentage',
    'teamTurnoverPercentage', 'estimatedTurnoverPercentage', 'usagePercentage', 'estimatedUsagePercentage',
    'estimatedPace', 'pace', 'pacePer40', 'playerImpactEstimate', 'percentFieldGoalAttempts2Point',
    'percentFieldGoalAttempts3Point', 'percentPoints2Point', 'percentPoints2PointMidRange', 'percentPoints3Point',
    'percentPointsFastBreak', 'percentPointsFreeThrow', 'percentPointsOffTurnovers', 'percentPointsInPaint',
    'percentAssisted2PointMade', 'percentUnassisted2PointMade', 'percentAssisted3PointMade',
    'percentUnassisted3PointMade', 'percentAssistedFieldGoalsMade', 'percentUnassistedFieldGoalsMade',
    'percentTeamFieldGoalsMade', 'percentTeamFieldGoalsAttempted', 'percentTeamThreePointersMade',
    'percentTeamThreePointersAttempted', 'percentTeamFreeThrowsMade', 'percentTeamFreeThrowsAttempted',
    'percentTeamOffensiveRebounds', 'percentTeamDefensiveRebounds', 'percentTeamRebounds', 'percentTeamAssists',
    'percentTeamTurnovers', 'percentTeamSteals', 'percentTeamBlocks', 'percentTeamBlocksAgainst',
    'percentTeamFoulsPersonal', 'percentTeamFoulsDrawn', 'percentTeamPoints', 'fieldGoalsPercentage',
    'threePointersPercentage', 'freeThrowsPercentage', 'effectiveFieldGoalPercentage', 'trueShootingPercentage',
    'isrookie'
]

# Kolumny do wyrzucenia z feature'ów modelu

TO_DROP = [
    # dane personalne
    'firstName', 'lastName', 'playerteamName', 'age', 'country', 'heightInches', 'bodyWeightLbs',
    # statystyki drużynowe
    'playerteamId', 'playerteamName', 'teamTurnoverPercentage', 'percentTeamFieldGoalsMade',
    'percentTeamFieldGoalsAttempted', 'percentTeamThreePointersMade', 'percentTeamThreePointersAttempted',
    'percentTeamFreeThrowsMade', 'percentTeamFreeThrowsAttempted', 'percentTeamOffensiveRebounds',
    'percentTeamDefensiveRebounds', 'percentTeamRebounds', 'percentTeamAssists', 'percentTeamTurnovers',
    'percentTeamSteals', 'percentTeamBlocks', 'percentTeamBlocksAgainst', 'percentTeamFoulsPersonal',
    'percentTeamFoulsDrawn', 'percentTeamPoints',
]

# Parametry filtrowania graczy przed predykcją/CV i po uczeniu
FILTER_NBA    = dict(MIN_GAMES=50, MIN_POINTS=0, MIN_MINUTES=10)
FILTER_ROOKIE = dict(MIN_GAMES=0,  MIN_POINTS=0, MIN_MINUTES=0)

# Wczytanie danych
print("Wczytywanie danych...")
df = pd.read_csv("NBA_extended_final.csv", sep=',')
df = df.fillna(df.mean(numeric_only=True))

df = df[df['season'] >= SEZON_OD].copy()
print(f"  Wczytano {len(df)} rekordów ({df['season'].nunique()} sezonów)")

# Finalna lista feature dla modelu (bez kolumn z TO_DROP)
model_features = [f for f in ALL_FEATURES if f not in TO_DROP]

# Sprawdzenie czy wszystkie potrzebne kolumny są w danych
missing = [f for f in model_features if f not in df.columns]
if missing:
    print(f"  UWAGA: brak kolumn w CSV: {missing}")
    model_features = [f for f in model_features if f in df.columns]

print(f"  Liczba cech modelu: {len(model_features)}")

# Zapis

payload = {
    "df":               df,
    "model_features":   model_features,
    "to_drop":          TO_DROP,
    "train_end_season": TRAIN_END_SEASON,
    "test_season":      TEST_SEASON,
    "filter_nba":       FILTER_NBA,
    "filter_rookie":    FILTER_ROOKIE,
}

with open(OUTPUT_FILE, "wb") as f:
    pickle.dump(payload, f)

print(f"\nZapisano dane do: {OUTPUT_FILE}")
print("Możesz teraz uruchomić trening.py")