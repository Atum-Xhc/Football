# ⚽ Football Match Analysis & Prediction

Kompleksowy projekt data science — eksploracyjna analiza danych meczów piłkarskich
oraz model ML przewidujący wynik meczu (H/D/A).

---

## 🎯 Cel projektu

Projekt łączy trzy obszary:

- **EDA** — głęboka analiza statystyk meczowych (bramki, strzały, posiadanie piłki, kartki)
- **Feature Engineering** — budowa cech z surowych danych (dokładność strzałów, przewaga posiadania, różnica bramkowa)
- **Machine Learning** — klasyfikator Random Forest przewidujący wynik meczu; porównanie z Logistic Regression

---

## 📊 Co analizujemy?

| Analiza | Opis |
|---|---|
| Rozkład wyników H/D/A | Jak często wygrywają gospodarze? |
| Bramki na mecz | Ile goli pada średnio? |
| Tabela ligowa | Ranking zespołów po punktach |
| Top strzelcy drużynowi | Które drużyny strzelają najwięcej? |
| Trendy sezonowe | Jak zmieniała się gra przez sezony? |
| Korelacje ze wynikiem | Co najbardziej wpływa na zwycięstwo? |
| Strzały vs bramki | Jak skuteczność strzałów przekłada się na gole? |
| Model ML | Random Forest vs Logistic Regression |
| Feature importance | Które statystyki model uważa za kluczowe? |
| Macierz pomyłek | Gdzie model się myli? |

---

## 🗂️ Struktura projektu

```
football-analysis/
├── data/
│   └── raw/
│       └── matches.csv           # dane meczowe (CSV)
├── reports/
│   └── figures/                  # 10 wygenerowanych wykresów (PNG)
├── src/
│   ├── load_data.py              # wczytywanie danych
│   ├── clean_data.py             # czyszczenie, feature engineering, tabela
│   ├── analyze.py                # statystyki EDA
│   ├── visualize.py              # 10 wykresów
│   └── model.py                  # Random Forest + Logistic Regression
├── main.py                       # punkt startowy
├── generate_sample_data.py       # generator przykładowych danych
├── requirements.txt
└── README.md
```

---

## ⚙️ Uruchomienie

### 1. Klonuj repozytorium

```bash
git clone https://github.com/Atum-Xhc/football-analysis.git
cd football-analysis
```

### 2. Środowisko wirtualne

```bash
python3 -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Zależności

```bash
pip install -r requirements.txt
```

### 4. Dane

**Opcja A — wygeneruj przykładowe dane (Premier League, 3 sezony):**
```bash
python generate_sample_data.py
```

**Opcja B — pobierz prawdziwe dane:**
- [football-data.co.uk](https://www.football-data.co.uk/englandm.php) — Premier League, La Liga i inne (bezpłatne CSV)
- Dostosuj nazwy kolumn w `src/load_data.py`

### 5. Uruchom pipeline

```bash
python main.py
```

Wykresy zostaną zapisane w `reports/figures/`.

---

## 🤖 Model Machine Learning

Cel: przewidywanie wyniku meczu (**H** / **D** / **A**) na podstawie statystyk.

| Model | Accuracy | CV-5 |
|---|---|---|
| Random Forest | ~56% | ~54% |
| Logistic Regression | ~52% | ~51% |

> **Uwaga:** przewidywanie wyników meczów piłkarskich jest z natury trudne — losowość jest wpisana w sport. Wyniki modeli powyżej ~55% są uznawane za dobre w literaturze.

**Cechy wejściowe modelu:**
strzały, strzały na bramkę, posiadanie piłki, rzuty rożne, faule, kartki żółte i czerwone (dla obu drużyn).

---

## 📈 Wykresy

| Plik | Zawartość |
|---|---|
| `01_result_distribution.png` | Słupki + kołowy rozkład H/D/A |
| `02_goals_distribution.png` | Histogram bramek + H vs A |
| `03_standings.png` | Tabela ligowa (Top 10) |
| `04_top_scoring_teams.png` | Ranking drużyn |
| `05_season_trends.png` | Bramki i wyniki przez sezony |
| `06_feature_correlation.png` | Korelacja cech z wynikiem |
| `07_correlation_heatmap.png` | Mapa cieplna korelacji |
| `08_feature_importance.png` | Ważność cech (RF) |
| `09_confusion_matrix.png` | Macierz pomyłek |
| `10_shots_vs_goals.png` | Strzały celne vs bramki |

---

## 🛠️ Technologie

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.0+-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.24+-013243?logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?logo=scikit-learn&logoColor=white)
![matplotlib](https://img.shields.io/badge/matplotlib-3.7+-11557C)
![seaborn](https://img.shields.io/badge/seaborn-0.12+-4C72B0)

---

## 🔭 Możliwe rozszerzenia

- [ ] Dane z API (np. football-data.org)
- [ ] Analiza formy drużyn (ostatnie N meczów)
- [ ] Expected Goals (xG) — zaawansowana metryka
- [ ] Interaktywny dashboard (`Streamlit` / `Plotly`)
- [ ] Tunowanie hiperparametrów (`GridSearchCV`)
- [ ] Analiza odgrywanego stylu gry (klasteryzacja drużyn)

---

## 👤 Autor


- GitHub: [@Atum-Xhc](https://github.com/Atum-Xhc)
