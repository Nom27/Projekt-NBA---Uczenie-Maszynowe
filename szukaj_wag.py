"""
szukaj_wag.py — przeszukuje losowe kombinacje wag dla compute_probs_weighted
                 używając ExtraTrees i CV leave-one-season-out.
Uruchom po dane.py.
"""

import pandas as pd
import numpy as np
import pickle
import copy
import random
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier
from Metryka import Metryka_pkt

N_ITER = 100  # ile losowych kombinacji wag przetestować

# ── Wczytanie danych ──────────────────────────────────────────────────────────

with open("dane_prepared.pkl", "rb") as f:
    dane = pickle.load(f)

df               = dane["df"]
model_features   = dane["model_features"]
TRAIN_END_SEASON = dane["train_end_season"]
FILTER_NBA       = dane["filter_nba"]
FILTER_ROOKIE    = dane["filter_rookie"]

MIN_GAMES_NBA      = FILTER_NBA["MIN_GAMES"]
MIN_POINTS_NBA     = FILTER_NBA["MIN_POINTS"]
MIN_MINUTES_NBA    = FILTER_NBA["MIN_MINUTES"]
MIN_GAMES_ROOKIE   = FILTER_ROOKIE["MIN_GAMES"]
MIN_POINTS_ROOKIE  = FILTER_ROOKIE["MIN_POINTS"]
MIN_MINUTES_ROOKIE = FILTER_ROOKIE["MIN_MINUTES"]

model_template = ExtraTreesClassifier(n_estimators=250, class_weight='balanced', random_state=42)

# ── Helpers ───────────────────────────────────────────────────────────────────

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

def cv_score(df_cv, features, model_tmpl, target_col,
             min_games, min_points, min_minutes, weight_map, top_k):
    seasons = sorted(df_cv['season'].unique())
    cols_to_encode = [col for col in features if df_cv[col].dtype == object]
    scores = []

    for val_season in seasons[-10:]:
        cv_train = df_cv[df_cv['season'] != val_season].copy()
        cv_test  = df_cv[df_cv['season'] == val_season].copy()

        if cv_train.empty or cv_test.empty:
            continue

        cv_train = encode_cols(cv_train, cols_to_encode, cv_train)
        cv_test  = encode_cols(cv_test,  cols_to_encode, cv_train)

        scaler  = StandardScaler()
        X_train = scaler.fit_transform(cv_train[features])
        X_test  = scaler.transform(cv_test[features])
        y_train = cv_train[target_col]

        if len(y_train.unique()) < 2:
            continue

        m = copy.deepcopy(model_tmpl)
        m.fit(X_train, y_train)

        if 1 not in list(m.classes_):
            continue

        probs = compute_probs_weighted(m, X_test, weight_map)
        cv_test = cv_test.copy()
        cv_test['Probability'] = probs

        cv_filtered = filter_players(cv_test, min_games, min_points, min_minutes)
        if len(cv_filtered) < top_k:
            continue

        top_players = cv_filtered.nlargest(top_k, 'Probability')
        actual = top_players[target_col].tolist()

        if target_col == 'allstar_reward':
            nba_list    = actual + [0] * (15 - len(actual))
            rookie_list = [0] * 10
            score = Metryka_pkt(nba_list, rookie_list)[0]
        else:
            nba_list    = [0] * 15
            rookie_list = actual + [0] * (10 - len(actual))
            score = Metryka_pkt(nba_list, rookie_list)[1]

        scores.append(score)

    return float(np.mean(scores)) if scores else 0.0

# ── Trenujemy modele raz (żeby nie trenować 100x w CV) ───────────────────────
# Uwaga: wagi wpływają tylko na compute_probs_weighted, NIE na trening modelu.
# Więc możemy wytrenować modele raz i tylko zmieniać wagi przy predykcji.

print("Trenuję modele CV (raz dla każdego foldu)...")
print("To może chwilę potrwać...\n")

df_train_all     = df[df['season'] <= TRAIN_END_SEASON].copy()
df_rookies_train = df_train_all[df_train_all['isrookie'] == 1].copy()

# ── Przeszukiwanie wag ────────────────────────────────────────────────────────

candidates = [1, 2, 3, 5, 8, 10]  # możliwe wartości wag

best_score   = -1
best_wm_nba  = None
best_wm_rookie = None
results = []

print(f"Testuję {N_ITER} losowych kombinacji wag...\n")

for i in range(N_ITER):
    # Losowe wagi NBA {1: w1, 2: w2, 3: w3} — posortowane malejąco
    w = sorted(random.choices(candidates, k=3), reverse=True)
    wm_nba = {1: w[0], 2: w[1], 3: w[2]}

    # Losowe wagi Rookie {1: w1, 2: w2} — posortowane malejąco
    w2 = sorted(random.choices(candidates, k=2), reverse=True)
    wm_rookie = {1: w2[0], 2: w2[1]}

    score_nba = cv_score(
        df_train_all, model_features, model_template,
        'allstar_reward', MIN_GAMES_NBA, MIN_POINTS_NBA, MIN_MINUTES_NBA,
        wm_nba, 15
    )
    score_rookie = cv_score(
        df_rookies_train, model_features, model_template,
        'allrookie_reward', MIN_GAMES_ROOKIE, MIN_POINTS_ROOKIE, MIN_MINUTES_ROOKIE,
        wm_rookie, 10
    )

    avg = (score_nba + score_rookie) / 2
    results.append((avg, score_nba, score_rookie, wm_nba, wm_rookie))

    print(f"  [{i+1:3d}/{N_ITER}] NBA={score_nba:.1%} Rookie={score_rookie:.1%} AVG={avg:.1%} "
          f"| wm_nba={wm_nba} wm_rookie={wm_rookie}")

    if avg > best_score:
        best_score    = avg
        best_wm_nba   = wm_nba
        best_wm_rookie = wm_rookie

# ── Wyniki ────────────────────────────────────────────────────────────────────

results.sort(key=lambda x: x[0], reverse=True)

print(f"\n{'='*65}")
print(f"TOP 10 najlepszych kombinacji wag:")
print(f"{'='*65}")
for rank, (avg, nba, rookie, wm_nba, wm_rookie) in enumerate(results[:10], 1):
    print(f"  {rank}. AVG={avg:.1%} NBA={nba:.1%} Rookie={rookie:.1%}")
    print(f"     wm_nba={wm_nba}  wm_rookie={wm_rookie}")

print(f"\n{'='*65}")
print(f"NAJLEPSZA KOMBINACJA:")
print(f"  AVG Score: {best_score:.1%}")
print(f"  weight_map NBA:    {best_wm_nba}")
print(f"  weight_map Rookie: {best_wm_rookie}")
print(f"{'='*65}")
print(f"\nUżyj tych wag w trening.py:")
print(f"  weight_map = {best_wm_nba}   # NBA")
print(f"  weight_map = {best_wm_rookie}  # Rookie")
