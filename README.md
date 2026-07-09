# 🏀 Projekt NBA — Predykcja All-NBA Team i All-Rookie Team

Projekt uczenia maszynowego, który na podstawie statystyk zawodników z poprzednich sezonów NBA przewiduje skład:

- **Top 15 All-NBA Team** (First, Second i Third Team — po 5 zawodników każdy),
- **Top 10 All-Rookie Team** (First i Second Team — po 5 zawodników każdy)

dla sezonu **2025/26**.

Pełny opis metodologii, analizy i wnioski znajdują się w pliku [`Raport.pdf`](./Raport.pdf).

---

## 📁 Struktura projektu

| Plik | Opis |
|---|---|
| `NBA_extended_final.csv` | Surowe dane wejściowe — statystyki zawodników NBA z kolejnych sezonów. |
| `dane.py` | Wczytuje i filtruje dane, wybiera cechy modelu, zapisuje je do `dane_prepared.pkl`. |
| `Metryka.py` | Własne funkcje oceny jakości predykcji (`Metryka_pkt`, `Metryka_ile_trafionych`). |
| `trening.py` | Trenuje klasyfikatory (walidacja krzyżowa + trening finalny), zapisuje modele do `modele.pkl`. |
| `predykcja.py` | Wczytuje wytrenowane modele i generuje predykcję dla sezonu testowego, zapisując wynik do `wynik.json`. |
| `szukaj_hiperparametrow.py` | Przeszukiwanie hiperparametrów modeli pod kątem własnej metryki. |
| `szukaj_wag.py` | Przeszukiwanie wag używanych przy ważeniu prawdopodobieństw klas (First/Second/Third Team). |
| `Raport.pdf` | Pełny raport opisujący proces, eksperymenty i wyniki. |

---

## ⚙️ Jak to działa

### 1. Przygotowanie danych — `dane.py`

- Wczytuje `NBA_extended_final.csv` i ogranicza dane do sezonów od `1996/97`.
- Uzupełnia brakujące wartości liczbowe średnią z kolumny.
- Z pełnej listy cech (`ALL_FEATURES`) usuwa dane personalne oraz statystyki drużynowe, które mogłyby powodować przeciek informacji (`TO_DROP`).
- Definiuje progi filtrowania zawodników przed predykcją (minimalna liczba meczów/minut) — osobno dla puli NBA i Rookie.
- Zapisuje wszystko (dane, listę cech, konfigurację) do `dane_prepared.pkl`.

### 2. (Opcjonalnie) Strojenie modelu

- **`szukaj_hiperparametrow.py`** — szuka najlepszych hiperparametrów `ExtraTreesClassifier` metodą `RandomizedSearchCV`, oceniając kandydatów własną metryką punktową (`Metryka_pkt`), a nie standardowym F1.
- **`szukaj_wag.py`** — dla ustalonego modelu przeszukuje losowe kombinacje wag przypisywanych klasom (First/Second/Third Team) przy liczeniu ważonego prawdopodobieństwa, wybierając kombinację maksymalizującą wynik w walidacji krzyżowej typu leave-one-season-out.

Wyniki obu skryptów (najlepsze parametry / wagi) przepisuje się ręcznie do `trening.py`.

### 3. Trening — `trening.py`

- Wczytuje `dane_prepared.pkl`.
- Koduje cechy kategoryczne i skaluje dane (`StandardScaler`).
- Wykonuje walidację krzyżową **leave-one-season-out** (osobno dla puli NBA i Rookie), licząc średni wynik metryki punktowej dla kilku ostatnich sezonów.
- Trenuje finalne modele (`ExtraTreesClassifier`) na wszystkich danych do sezonu `TRAIN_END_SEASON` (2024/25) — osobny model dla All-NBA i osobny dla All-Rookie.
- Loguje parametry i metryki do **MLflow**.
- Zapisuje wytrenowane modele, skalery i konfigurację do `modele.pkl`.

### 4. Predykcja — `predykcja.py`

- Wczytuje `modele.pkl` oraz `dane_prepared.pkl`.
- Dla sezonu testowego (`2025/26`) liczy ważone prawdopodobieństwo przynależności do First/Second/Third Team (analogicznie dla Rookie).
- Filtruje zawodników wg minimalnej liczby meczów/punktów/minut i wybiera top 15 (NBA) oraz top 10 (Rookie) z najwyższym prawdopodobieństwem.
- Porównuje predykcję z rzeczywistymi składami (wpisanymi w skrypcie) i wypisuje w konsoli wyniki metryk trafności.
- Zapisuje finalny wynik do pliku `wynik.json`.

---

## 📊 Metryki oceny (`Metryka.py`)

Ponieważ jest to problem rankingowy (trzeba trafić właściwych zawodników na właściwe miejsca w składzie), zamiast standardowych metryk klasyfikacji użyto dwóch własnych:

- **`Metryka_pkt`** — punktowa metoda oceny zbliżona do oficjalnego systemu głosowania na nagrody NBA: punkty za trafienie zawodnika do właściwego zespołu (First/Second/Third), z premią (bonusem) za skomplet trafień w danym zespole. Wynik podawany jest jako procent maksymalnej liczby punktów, osobno dla NBA i Rookie.
- **`Metryka_ile_trafionych`** — prosty wskaźnik trafień: jaki procent zawodników z predykcji faktycznie znalazł się we właściwym zespole.

---

## ▶️ Kolejność uruchamiania

```bash
python dane.py                      # 1. przygotowanie danych
python trening.py                   # 2. trening modeli
python predykcja.py                 # 3. predykcja i zapis wynik.json
```

Podgląd eksperymentów w MLflow:

```bash
mlflow ui --backend-store-uri "file:///ścieżka/do/projektu/mlruns"
```

---

## 🧰 Wymagane biblioteki

```
pandas
numpy
scikit-learn
xgboost
mlflow
```

Instalacja:

```bash
pip install pandas numpy scikit-learn xgboost mlflow
```

---

## 📌 Uwagi

- Modele trenowane są osobno dla All-NBA Team i All-Rookie Team.
- Walidacja krzyżowa opiera się na podziale **po sezonach** (leave-one-season-out), a nie na losowym podziale rekordów — dzięki temu lepiej odzwierciedla realny scenariusz predykcji przyszłego sezonu.
- Więcej szczegółów dotyczących doboru cech, eksperymentów i interpretacji wyników znajduje się w `Raport.pdf`.
