"""
szukaj_hiperparametrow.py — RandomizedSearchCV dla ExtraTrees, RandomForest i XGBoost.
Uruchom po dane.py. Może trwać 20-60 minut.
Na końcu wyświetla najlepsze parametry do wklejenia w trening.py.
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, PredefinedSplit
from sklearn.metrics import make_scorer, f1_score
from xgboost import XGBClassifier

# ── Wczytanie danych ──────────────────────────────────────────────────────────

from sklearn.metrics import make_scorer
from Metryka import Metryka_pkt


def custom_nba_scorer(estimator, X, y):
    proba = estimator.predict_proba(X)
    classes = list(estimator.classes_)

    probs = np.zeros(X.shape[0])
    for cls, weight in {1: 8, 2: 5, 3: 5}.items():
        if cls in classes:
            probs += proba[:, classes.index(cls)] * weight

    # konwersja y do array
    y_arr = np.array(y) if not hasattr(y, 'values') else y.values

    # top 15 z całego zbioru walidacyjnego
    top15_idx = np.argsort(probs)[::-1][:15]
    actual = list(y_arr[top15_idx])
    actual = (actual + [0] * 15)[:15]

    return Metryka_pkt(actual, [0] * 10)[0]

with open("dane_prepared.pkl", "rb") as f:
    dane = pickle.load(f)

df               = dane["df"]
model_features   = dane["model_features"]
TRAIN_END_SEASON = dane["train_end_season"]

df_train = df[df['season'] <= TRAIN_END_SEASON].copy()

pos = (df_train['allstar_reward'] > 0).sum()
neg = (df_train['allstar_reward'] == 0).sum()

# ── Encoding ──────────────────────────────────────────────────────────────────

cols_to_encode = [col for col in model_features if df_train[col].dtype == object]
for col in cols_to_encode:
    categories = df_train[col].astype(str).unique().tolist()
    cat_type   = pd.CategoricalDtype(categories=categories)
    df_train[col] = df_train[col].astype(str).astype(cat_type).cat.codes

scaler = StandardScaler()
X = scaler.fit_transform(df_train[model_features])
y = df_train['allstar_reward']

# ── Podział CV — ostatnie 3 sezony jako walidacja ────────────────────────────

seasons = sorted(df_train['season'].unique())
val_seasons = set(seasons[-10:])
split_index = [-1 if s not in val_seasons else 0
               for s in df_train['season']]

ps = PredefinedSplit(split_index)
print(f"Sezonów treningowych: {len(seasons)-3}, walidacyjnych: 3 ({list(val_seasons)})")

scorer = make_scorer(f1_score, average='macro', zero_division=0)

# ── Parametry do przeszukania — drzewa ───────────────────────────────────────

param_dist_trees = {
    # Liczba drzew w lesie (od 50 do 800 co ~20) -> ok. 40 unikalnych wartości
    'n_estimators': [int(x) for x in np.linspace(50, 500, num=30)],

    # Maksymalna głębokość drzewa (od 3 do 40 + brak limitu) -> ok. 40 unikalnych wartości
    'max_depth': [None] + [int(x) for x in np.linspace(3, 40, num=30)],

    # Minimalna liczba próbek wymagana do rozbicia węzła -> wartości od 2 do 40
    'min_samples_split': [int(x) for x in np.arange(2, 42)],

    # Minimalna liczba próbek, które muszą zostać w liściu -> wartości od 1 do 40
    'min_samples_leaf': [int(x) for x in np.arange(1, 41)],

    # Liczba cech brana pod uwagę przy rozbiciu (miks tekstowych i ułamków od 10% do 80% cech)
    'max_features': ['sqrt', 'log2'] + [round(x, 2) for x in np.linspace(0.1, 0.8, num=38)],

    # Dodatkowy parametr: kryterium podziału węzła
    'criterion': ['gini', 'entropy', 'log_loss']
}


# ── RandomizedSearch — ExtraTrees ────────────────────────────────────────────

print("\n" + "="*65)
print("  RandomizedSearch — ExtraTrees")
print("="*65)

search_et = RandomizedSearchCV(
    ExtraTreesClassifier(class_weight='balanced', random_state=42),
    param_distributions=param_dist_trees,
    n_iter=40,
    scoring=custom_nba_scorer,  # zamiast scorer
    cv=ps,
    n_jobs=1,
    random_state=42,
    verbose=2,
)
search_et.fit(X, y)

print(f"\nNajlepszy wynik ExtraTrees: {search_et.best_score_:.4f}")
for k, v in search_et.best_params_.items():
    print(f"  {k}: {v}")


# ── Podsumowanie ──────────────────────────────────────────────────────────────

et_p  = search_et.best_params_

print("\n" + "="*65)
print("  GOTOWY KOD DO WKLEJENIA W trening.py:")
print("="*65)
print(f"""
models = {{
    "ExtraTrees": ExtraTreesClassifier(
        n_estimators={et_p['n_estimators']},
        max_depth={et_p['max_depth']},
        min_samples_leaf={et_p['min_samples_leaf']},
        min_samples_split={et_p['min_samples_split']},
        max_features={repr(et_p['max_features'])},
        class_weight='balanced',
        random_state=42,
    ),
}}
""")
