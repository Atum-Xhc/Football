"""
generate_sample_data.py
-----------------------
Generuje przykładowy plik CSV z danymi meczów piłkarskich.
Uruchom raz przed main.py jeśli nie masz własnych danych:
    python generate_sample_data.py
"""

import numpy as np
import pandas as pd
import os

SEED = 42
np.random.seed(SEED)

TEAMS = [
    "Manchester City", "Arsenal", "Liverpool", "Chelsea",
    "Tottenham", "Manchester United", "Newcastle", "Aston Villa",
    "Brighton", "West Ham", "Brentford", "Fulham",
    "Crystal Palace", "Wolves", "Everton", "Nottm Forest",
    "Bournemouth", "Burnley", "Sheffield Utd", "Luton",
]

# Siła drużyn (1–10) – wpływa na generowanie wyników
STRENGTH = {t: round(np.random.uniform(4, 10), 1) for t in TEAMS}
STRENGTH["Manchester City"] = 9.5
STRENGTH["Arsenal"] = 8.8
STRENGTH["Liverpool"] = 8.7
STRENGTH["Chelsea"] = 7.5

SEASONS = ["2021/22", "2022/23", "2023/24"]


def generate_goals(att_strength: float, def_strength: float) -> int:
    lam = max(0.3, att_strength * 0.35 - def_strength * 0.15 + np.random.normal(0, 0.3))
    return int(np.random.poisson(lam))


def generate_shots(goals: int) -> int:
    return max(goals, goals + int(np.random.poisson(8)))


def generate_possession(home_str: float, away_str: float) -> float:
    base = 50 + (home_str - away_str) * 2.5 + np.random.normal(0, 5)
    return round(min(75, max(25, base)), 1)


rows = []
match_id = 1

for season in SEASONS:
    for gw in range(1, 39):  # 38 kolejek
        matchday_teams = TEAMS.copy()
        np.random.shuffle(matchday_teams)
        pairs = [(matchday_teams[i], matchday_teams[i + 1])
                 for i in range(0, len(matchday_teams), 2)]

        for home, away in pairs:
            hs = STRENGTH[home]
            as_ = STRENGTH[away]

            home_goals = generate_goals(hs + 0.5, as_)  # lekka przewaga domowych
            away_goals = generate_goals(as_, hs + 0.5)

            home_shots = generate_shots(home_goals)
            away_shots = generate_shots(away_goals)
            home_shots_ot = max(home_goals, int(home_shots * np.random.uniform(0.3, 0.6)))
            away_shots_ot = max(away_goals, int(away_shots * np.random.uniform(0.3, 0.6)))

            poss = generate_possession(hs, as_)

            if home_goals > away_goals:
                result = "H"
            elif home_goals < away_goals:
                result = "A"
            else:
                result = "D"

            rows.append({
                "match_id": match_id,
                "season": season,
                "gameweek": gw,
                "home_team": home,
                "away_team": away,
                "home_goals": home_goals,
                "away_goals": away_goals,
                "home_shots": home_shots,
                "away_shots": away_shots,
                "home_shots_on_target": home_shots_ot,
                "away_shots_on_target": away_shots_ot,
                "home_possession": poss,
                "away_possession": round(100 - poss, 1),
                "home_corners": int(np.random.poisson(5.5)),
                "away_corners": int(np.random.poisson(4.5)),
                "home_fouls": int(np.random.poisson(11)),
                "away_fouls": int(np.random.poisson(12)),
                "home_yellow": int(np.random.poisson(1.8)),
                "away_yellow": int(np.random.poisson(2.0)),
                "home_red": int(np.random.choice([0, 1], p=[0.94, 0.06])),
                "away_red": int(np.random.choice([0, 1], p=[0.93, 0.07])),
                "result": result,
            })
            match_id += 1

df = pd.DataFrame(rows)
os.makedirs("data/raw", exist_ok=True)
out = "data/raw/matches.csv"
df.to_csv(out, index=False)
print(f"Wygenerowano {len(df)} meczów → {out}")
print(df.head())
