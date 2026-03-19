"""
football-analysis — główny pipeline
------------------------------------
Uruchamia pełną analizę:
  1. Wczytanie danych
  2. Czyszczenie + inżynieria cech
  3. EDA (statystyki, tabela, trendy)
  4. Wizualizacje (10 wykresów)
  5. Model ML: przewidywanie wyniku (Random Forest vs Logistic Regression)

Przed pierwszym uruchomieniem wygeneruj dane:
    python generate_sample_data.py
Następnie:
    python main.py
"""

from src.load_data import load_matches
from src.clean_data import clean, add_features, build_standings
from src.analyze import (
    summary_stats, result_distribution,
    top_scoring_teams, home_advantage,
    season_trends, correlation_with_result,
)
from src.visualize import (
    plot_result_distribution,
    plot_goals_distribution,
    plot_standings,
    plot_top_scoring_teams,
    plot_season_trends,
    plot_correlation_bar,
    plot_correlation_heatmap,
    plot_feature_importance,
    plot_confusion_matrix,
    plot_shots_vs_goals,
)
from src.model import train_and_evaluate, predict_match

DATA_PATH = "data/raw/matches.csv"


def main():
    print("=" * 55)
    print("  ⚽  Football Analysis Pipeline")
    print("=" * 55)

    # 1. Dane
    df_raw = load_matches(DATA_PATH)

    # 2. Czyszczenie + cechy
    df = clean(df_raw)
    df = add_features(df)

    # 3. EDA
    summary_stats(df)
    result_distribution(df)
    home_advantage(df)
    top10_teams = top_scoring_teams(df, n=10)
    trends = season_trends(df)
    corr   = correlation_with_result(df)

    # Tabela z ostatniego sezonu
    last_season = df["season"].iloc[-1] if "season" in df.columns else None
    standings = build_standings(df, season=last_season)
    print(f"\n=== Tabela — sezon {last_season} ===")
    print(standings.head(10).to_string())

    # 4. Wykresy
    plot_result_distribution(df)
    plot_goals_distribution(df)
    plot_standings(standings, season=last_season or "")
    plot_top_scoring_teams(top10_teams)
    plot_season_trends(trends)
    plot_correlation_bar(corr)
    plot_correlation_heatmap(df)
    plot_shots_vs_goals(df)

    # 5. Model ML
    print("\n" + "=" * 55)
    print("  Trenowanie modelu ML...")
    print("=" * 55)
    model_data = train_and_evaluate(df)
    plot_feature_importance(model_data["feature_importance"])
    plot_confusion_matrix(model_data["confusion_matrix_rf"],
                          list(model_data["classes"]))

    # 6. Przykładowe przewidywanie
    print("\n── Przykład przewidywania ──")
    predict_match(
        model_data,
        home_shots=14, away_shots=8,
        home_shots_ot=6, away_shots_ot=3,
        home_poss=58.0,
        home_corners=7, away_corners=3,
    )

    print(f"\n✅ Gotowe! {len([f for f in __import__('os').listdir('reports/figures') if f.endswith('.png')])} wykresów w reports/figures/")


if __name__ == "__main__":
    main()
