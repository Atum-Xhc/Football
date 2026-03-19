import pandas as pd
import numpy as np


def summary_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Statystyki opisowe kolumn numerycznych."""
    result = df.select_dtypes(include="number").describe().round(2)
    print("\n=== Statystyki opisowe ===")
    print(result)
    return result


def goals_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Rozkład liczby bramek na mecz."""
    dist = (
        df["total_goals"]
        .value_counts()
        .sort_index()
        .reset_index()
    )
    dist.columns = ["total_goals", "matches"]
    return dist


def result_distribution(df: pd.DataFrame) -> pd.Series:
    """Procentowy udział wyników H/D/A."""
    counts = df["result"].value_counts()
    pct = (counts / len(df) * 100).round(1)
    print("\n=== Rozkład wyników ===")
    for label, v in zip(["Wygrana gospodarzy (H)", "Remis (D)", "Wygrana gości (A)"],
                        [pct.get("H", 0), pct.get("D", 0), pct.get("A", 0)]):
        print(f"  {label}: {v}%")
    return pct


def top_scoring_teams(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Top N drużyn według łącznej liczby strzelonych bramek."""
    home = df.groupby("home_team")["home_goals"].sum().rename("goals")
    away = df.groupby("away_team")["away_goals"].sum().rename("goals")
    total = (home.add(away, fill_value=0)
             .sort_values(ascending=False)
             .head(n)
             .reset_index())
    total.columns = ["team", "goals_scored"]
    print(f"\n=== Top {n} strzelców ===")
    print(total.to_string(index=False))
    return total


def home_advantage(df: pd.DataFrame) -> dict:
    """Liczy wskaźnik przewagi własnego boiska."""
    total = len(df)
    h_wins = (df["result"] == "H").sum()
    a_wins = (df["result"] == "A").sum()
    draws  = (df["result"] == "D").sum()
    avg_home_goals = df["home_goals"].mean()
    avg_away_goals = df["away_goals"].mean()

    result = {
        "home_win_pct": round(h_wins / total * 100, 1),
        "away_win_pct": round(a_wins / total * 100, 1),
        "draw_pct":     round(draws  / total * 100, 1),
        "avg_home_goals": round(avg_home_goals, 2),
        "avg_away_goals": round(avg_away_goals, 2),
    }
    print("\n=== Przewaga własnego boiska ===")
    for k, v in result.items():
        print(f"  {k}: {v}")
    return result


def season_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Średnia liczba bramek i % wygranych gospodarzy wg sezonu."""
    if "season" not in df.columns:
        return pd.DataFrame()
    return (
        df.groupby("season").agg(
            matches=("result", "count"),
            avg_goals=("total_goals", "mean"),
            home_win_pct=("result", lambda x: round((x == "H").mean() * 100, 1)),
            avg_home_goals=("home_goals", "mean"),
            avg_away_goals=("away_goals", "mean"),
        )
        .round(2)
        .reset_index()
    )


def correlation_with_result(df: pd.DataFrame) -> pd.Series:
    """Korelacja (Pearson) wybranych cech z wynikiem liczbowym."""
    feature_cols = [
        "home_shots", "away_shots",
        "home_shots_on_target", "away_shots_on_target",
        "home_possession", "possession_diff",
        "home_corners", "away_corners",
        "home_yellow", "away_yellow",
        "home_red", "away_red",
    ]
    available = [c for c in feature_cols if c in df.columns]
    if "result_numeric" not in df.columns:
        print("[analyze] Brak kolumny result_numeric.")
        return pd.Series()

    corr = df[available + ["result_numeric"]].corr()["result_numeric"].drop("result_numeric")
    corr = corr.sort_values(key=abs, ascending=False).round(3)
    print("\n=== Korelacja z wynikiem (result_numeric) ===")
    print(corr.to_string())
    return corr
