import pandas as pd
import numpy as np


EXPECTED_COLS = [
    "home_team", "away_team", "home_goals", "away_goals", "result",
    "home_shots", "away_shots", "home_shots_on_target", "away_shots_on_target",
    "home_possession", "home_corners", "away_corners",
    "home_fouls", "away_fouls", "home_yellow", "away_yellow",
    "home_red", "away_red",
]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Czyści dane meczowe: typy, braki, duplikaty."""
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df = df.drop_duplicates()

    int_cols = [
        "home_goals", "away_goals", "home_shots", "away_shots",
        "home_shots_on_target", "away_shots_on_target",
        "home_corners", "away_corners", "home_fouls", "away_fouls",
        "home_yellow", "away_yellow", "home_red", "away_red",
        "gameweek",
    ]
    for col in int_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    float_cols = ["home_possession", "away_possession"]
    for col in float_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["home_team", "away_team", "result"])
    df["result"] = df["result"].str.strip().str.upper()
    df = df[df["result"].isin(["H", "D", "A"])]

    print(f"[clean] {len(df)} meczów po czyszczeniu.")
    return df.reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Inżynieria cech:
    - total_goals, goal_diff
    - shot_accuracy (home/away)
    - home_dominance (posiadanie piłki)
    - total_cards
    - wynik_liczbowy: H=1, D=0, A=-1
    """
    df = df.copy()

    df["total_goals"] = df["home_goals"] + df["away_goals"]
    df["goal_diff"] = df["home_goals"] - df["away_goals"]

    for side in ("home", "away"):
        shots = df.get(f"{side}_shots", pd.Series(np.nan, index=df.index))
        sot = df.get(f"{side}_shots_on_target", pd.Series(np.nan, index=df.index))
        df[f"{side}_shot_accuracy"] = np.where(
            shots > 0, (sot / shots * 100).round(1), 0.0
        )

    if "home_possession" in df.columns:
        df["possession_diff"] = df["home_possession"] - df.get(
            "away_possession", 100 - df["home_possession"]
        )

    for side in ("home", "away"):
        y = df.get(f"{side}_yellow", 0)
        r = df.get(f"{side}_red", 0)
        df[f"{side}_total_cards"] = y + r

    df["result_numeric"] = df["result"].map({"H": 1, "D": 0, "A": -1})

    print("[features] Dodano kolumny inżynierii cech.")
    return df


def build_standings(df: pd.DataFrame, season: str | None = None) -> pd.DataFrame:
    """
    Buduje tabelę ligową (pkt, bramki, bilans).
    Jeśli season=None, liczy przez wszystkie sezony.
    """
    if season and "season" in df.columns:
        df = df[df["season"] == season]

    records = []
    teams = pd.unique(df[["home_team", "away_team"]].values.ravel())

    for team in teams:
        home = df[df["home_team"] == team]
        away = df[df["away_team"] == team]

        hw = (home["result"] == "H").sum()
        hd = (home["result"] == "D").sum()
        hl = (home["result"] == "A").sum()
        aw = (away["result"] == "A").sum()
        ad = (away["result"] == "D").sum()
        al = (away["result"] == "H").sum()

        gf = home["home_goals"].sum() + away["away_goals"].sum()
        ga = home["away_goals"].sum() + away["home_goals"].sum()

        w, d, l = hw + aw, hd + ad, hl + al
        pts = w * 3 + d

        records.append({
            "team": team,
            "played": w + d + l,
            "won": w, "drawn": d, "lost": l,
            "gf": gf, "ga": ga, "gd": gf - ga,
            "points": pts,
        })

    standings = (
        pd.DataFrame(records)
        .sort_values(["points", "gd", "gf"], ascending=False)
        .reset_index(drop=True)
    )
    standings.index += 1  # pozycja od 1
    return standings
