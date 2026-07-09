"""
trening.py — walidacja krzyżowa + finalny trening na wszystkich danych
              do TRAIN_END_SEASON + zapis wytrenowanych modeli do pliku pickle.

Wynik: średnia Pkt_Rate po wszystkich sezonach.

Uruchomić po dane.py, przed predykcja.py.
"""

import pandas as pd
import numpy as np
import pickle
import copy
import os
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import VotingClassifier

import mlflow.sklearn

from Metryka import Metryka_ile_trafionych, Metryka_pkt

# Wczytanie przygotowanych danych

with open("dane_prepared.pkl", "rb") as f:
    dane = pickle.load(f)

df               = dane["df"]
model_features   = dane["model_features"]
to_drop          = dane["to_drop"]
TRAIN_END_SEASON = dane["train_end_season"]
TEST_SEASON      = dane["test_season"]
FILTER_NBA       = dane["filter_nba"]
FILTER_ROOKIE    = dane["filter_rookie"]

MIN_GAMES_NBA      = FILTER_NBA["MIN_GAMES"]
MIN_POINTS_NBA     = FILTER_NBA["MIN_POINTS"]
MIN_MINUTES_NBA    = FILTER_NBA["MIN_MINUTES"]
MIN_GAMES_ROOKIE   = FILTER_ROOKIE["MIN_GAMES"]
MIN_POINTS_ROOKIE  = FILTER_ROOKIE["MIN_POINTS"]
MIN_MINUTES_ROOKIE = FILTER_ROOKIE["MIN_MINUTES"]

# MLflow

script_dir = os.path.dirname(os.path.abspath(__file__))
mlflow.set_tracking_uri(f"file:///{script_dir}/mlruns")
mlflow.set_experiment("NBA_AllStar_Prediction")

# Modele

pos = (df['allstar_reward'] > 0).sum()
neg = (df['allstar_reward'] == 0).sum()

models = {
    "ExtraTrees": ExtraTreesClassifier(
        n_estimators=200,
        class_weight='balanced',
        random_state=42,
    ),
}

# Funkcje pomocnicze

def filter_players(data, MIN_GAMES=0, MIN_POINTS=0, MIN_MINUTES=0):
    return data[
        (data['gamesPlayed'] >= MIN_GAMES) &
        (data['points']      >= MIN_POINTS) &
        (data['numMinutes']  >= MIN_MINUTES)
    ].copy()

def encode_cols(df_to_encode, cols_to_encode, reference_df):
    df_out = df_to_encode.copy()
    for col in cols_to_encode:
        categories = reference_df[col].astype(str).unique().tolist()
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

def cv_leave_one_season_out(df_cv, features, model_template, target_col,
                             min_games, min_points, min_minutes,
                             weight_map, top_k):
    seasons = sorted(df_cv['season'].unique())
    cols_to_encode = [col for col in features if df_cv[col].dtype == object]
    scores = []

    for val_season in seasons[-4:]:   # ostatnie 10 sezonów
        cv_train = df_cv[df_cv['season'] != val_season].copy()
        cv_test  = df_cv[df_cv['season'] == val_season].copy()

        if cv_train.empty or cv_test.empty:
            continue

        # encoding
        cv_train = encode_cols(cv_train, cols_to_encode, cv_train)
        cv_test  = encode_cols(cv_test,  cols_to_encode, cv_train)

        # skalowanie
        scaler = StandardScaler()
        X_train = scaler.fit_transform(cv_train[features])
        X_test  = scaler.transform(cv_test[features])
        y_train = cv_train[target_col]

        if len(y_train.unique()) < 2:
            print(f"  CV {val_season}: POMINIĘTY (jedna klasa w train)")
            continue

        cv_model = copy.deepcopy(model_template)
        cv_model.fit(X_train, y_train)

        # importances = pd.Series(cv_model.feature_importances_, index=model_features)
        # importances = importances.sort_values(ascending=False)
        #
        # print("TOP 20 najważniejszych cech:")
        # print(importances.head(20))
        #
        # print("\nNajmniej ważne cechy (kandydaci do usunięcia):")
        # print(importances.tail(20))

        if 1 not in list(cv_model.classes_):
            print(f"  CV {val_season}: POMINIĘTY (brak klasy 1)")
            continue

        probs = compute_probs_weighted(cv_model, X_test, weight_map)
        cv_test = cv_test.copy()
        cv_test['Probability'] = probs

        # filtracja
        cv_filtered = filter_players(cv_test, min_games, min_points, min_minutes)

        if len(cv_filtered) < top_k:
            print(f"  CV {val_season}: POMINIĘTY (za mało graczy: {len(cv_filtered)})")
            continue

        top_players = cv_filtered.nlargest(top_k, 'Probability')
        actual      = top_players[target_col].tolist()

        # metryka
        if target_col == 'allstar_reward':
            # actual to nba_team (15 graczy), rookie zerowe
            nba_list    = actual + [0] * (15 - len(actual))
            rookie_list = [0] * 10
            score = Metryka_pkt(nba_list, rookie_list)[0]
        else:
            # actual to rookie_team (10 graczy), nba zerowe
            nba_list    = [0] * 15
            rookie_list = actual + [0] * (10 - len(actual))
            score = Metryka_pkt(nba_list, rookie_list)[1]

        scores.append(score)
        print(f"  CV {val_season}: Pkt_Rate = {score:.1%}")

    mean_score = float(np.mean(scores)) if scores else 0.0
    print(f"  Średnia CV ({len(scores)} sezonów): {mean_score:.1%}")
    return mean_score

# Główna pętla

results_all = {}

for model_name, model_template in models.items():
    print(f"\n{'='*65}")
    print(f"  MODEL: {model_name}")
    print(f"{'='*65}")

    # Dane treningowe
    df_train_all = df[df['season'] <= TRAIN_END_SEASON].copy()
    cols_to_encode = [col for col in model_features if df_train_all[col].dtype == object]

    # CV NBA
    print(f"\n[CV NBA] {model_name}")
    cv_score_nba = cv_leave_one_season_out(
        df_cv         = df_train_all, # osttanie 4
        features      = model_features,
        model_template= model_template,
        target_col    = 'allstar_reward',
        min_games     = MIN_GAMES_NBA,
        min_points    = MIN_POINTS_NBA,
        min_minutes   = MIN_MINUTES_NBA,
        weight_map    = {1: 8, 2: 5, 3: 5},
        top_k         = 15,
    )

    # CV ROOKIE
    print(f"\n[CV ROOKIE] {model_name}")
    df_rookies_train = df_train_all[df_train_all['isrookie'] == 1].copy()
    cv_score_rookie = cv_leave_one_season_out(
        df_cv         = df_rookies_train, # osttanie 4
        features      = model_features,
        model_template= model_template,
        target_col    = 'allrookie_reward',
        min_games     = MIN_GAMES_ROOKIE,
        min_points    = MIN_POINTS_ROOKIE,
        min_minutes   = MIN_MINUTES_ROOKIE,
        weight_map    = {1: 1, 2: 1},
        top_k         = 10,
    )

    cv_pkt_rate = (cv_score_nba + cv_score_rookie) / 2
    print(f"\n  CV łączna średnia: {cv_pkt_rate:.1%}")

    # Finalny trening NBA (na wszystkich danych treningowych do 2024/25)
    print(f"\n[TRENING FINALNY NBA] {model_name}")
    train_raw = df_train_all.copy()
    train_raw = encode_cols(train_raw, cols_to_encode, train_raw)

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(train_raw[model_features])
    y_train = train_raw['allstar_reward']

    model = copy.deepcopy(model_template)
    model.fit(X_train, y_train)
    print(f"  Wytrenowano na {len(train_raw)} rekordach")

    # Finalny trening ROOKIE
    print(f"\n[TRENING FINALNY ROOKIE] {model_name}")
    train_rookie = df_train_all[df_train_all['isrookie'] == 1].copy()
    train_rookie = encode_cols(train_rookie, cols_to_encode, df_train_all)

    scaler_rookie  = StandardScaler()
    X_train_rookie = scaler_rookie.fit_transform(train_rookie[model_features])
    y_train_rookie = train_rookie['allrookie_reward']

    model_rookie = copy.deepcopy(model_template)
    model_rookie.fit(X_train_rookie, y_train_rookie)
    print(f"  Wytrenowano na {len(train_rookie)} rekordach (rookies)")

    # Zapis wyników
    results_all[model_name] = {
        "model":          model,
        "model_rookie":   model_rookie,
        "scaler":         scaler,
        "scaler_rookie":  scaler_rookie,
        "cols_to_encode": cols_to_encode,
        "cv_score_nba":   cv_score_nba,
        "cv_score_rookie":cv_score_rookie,
    }

    # MLflow
    with mlflow.start_run(run_name=f"{model_name}__CV_LOSO"):
        mlflow.log_param("model_type",        model_name)
        mlflow.log_param("train_end_season",  TRAIN_END_SEASON)
        mlflow.log_param("test_season",       TEST_SEASON)
        mlflow.log_param("features_drop",     to_drop)
        mlflow.log_param("filtering_nba",     [MIN_GAMES_NBA, MIN_POINTS_NBA, MIN_MINUTES_NBA])
        mlflow.log_param("filtering_rookie",  [MIN_GAMES_ROOKIE, MIN_POINTS_ROOKIE, MIN_MINUTES_ROOKIE])
        mlflow.log_param("cv_type",           "leave-one-season-out")
        mlflow.log_metric("CV_NBA_Pkt_Rate",    cv_score_nba)
        mlflow.log_metric("CV_Rookie_Pkt_Rate", cv_score_rookie)
        mlflow.log_metric("CV_Pkt_Rate",        cv_pkt_rate)

# Zapis modeli
output = {
    "results":        results_all,
    "model_features": model_features,
    "to_drop":        to_drop,
    "train_end_season": TRAIN_END_SEASON,
    "test_season":    TEST_SEASON,
    "filter_nba":     FILTER_NBA,
    "filter_rookie":  FILTER_ROOKIE,
}

with open("modele.pkl", "wb") as f:
    pickle.dump(output, f)

print(f"\n{'='*65}")
print(f"Modele zapisane do: modele.pkl")
print(f"Możesz teraz uruchomić predykcja.py")
