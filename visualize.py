import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import pandas as pd
import numpy as np
import os

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
FIGURES_DIR = "reports/figures"
os.makedirs(FIGURES_DIR, exist_ok=True)

GREEN  = "#2dc653"
RED    = "#e63946"
BLUE   = "#457b9d"
YELLOW = "#f4a261"


def _save(name: str) -> None:
    path = os.path.join(FIGURES_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[viz] Zapisano: {path}")
    plt.close()


# ── 1. Rozkład wyników ────────────────────────────────────────────────────────
def plot_result_distribution(df: pd.DataFrame) -> None:
    counts = df["result"].value_counts().reindex(["H", "D", "A"])
    labels = ["Wygrana\ngospodarzy", "Remis", "Wygrana\ngości"]
    colors = [GREEN, YELLOW, RED]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # słupki
    axes[0].bar(labels, counts.values, color=colors, edgecolor="white", linewidth=0.8)
    axes[0].set_ylabel("Liczba meczów")
    axes[0].set_title("Liczba wyników")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 5, str(v), ha="center", fontsize=10)

    # kołowy
    axes[1].pie(counts.values, labels=labels, colors=colors,
                autopct="%1.1f%%", startangle=90,
                wedgeprops={"edgecolor": "white", "linewidth": 1.2})
    axes[1].set_title("Procentowy udział wyników")

    fig.suptitle("Rozkład wyników meczów", fontsize=15, fontweight="bold")
    _save("01_result_distribution.png")


# ── 2. Rozkład bramek na mecz ─────────────────────────────────────────────────
def plot_goals_distribution(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # histogram total goals
    axes[0].hist(df["total_goals"], bins=range(0, df["total_goals"].max() + 2),
                 color=BLUE, edgecolor="white", linewidth=0.8, align="left")
    axes[0].set_xlabel("Bramki w meczu")
    axes[0].set_ylabel("Liczba meczów")
    axes[0].set_title("Rozkład bramek na mecz")
    axes[0].xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    # porównanie H vs A goals
    axes[1].hist(df["home_goals"], bins=range(0, 9), alpha=0.7,
                 color=GREEN, edgecolor="white", label="Gospodarze", align="left")
    axes[1].hist(df["away_goals"], bins=range(0, 9), alpha=0.7,
                 color=RED, edgecolor="white", label="Goście", align="left")
    axes[1].set_xlabel("Strzelone bramki")
    axes[1].set_ylabel("Liczba meczów")
    axes[1].set_title("Bramki: Gospodarze vs Goście")
    axes[1].legend()

    fig.suptitle("Bramki w meczach", fontsize=15, fontweight="bold")
    _save("02_goals_distribution.png")


# ── 3. Tabela ligowa (top 10) ─────────────────────────────────────────────────
def plot_standings(standings: pd.DataFrame, season: str = "") -> None:
    top10 = standings.head(10).copy()

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [GREEN if i < 4 else (BLUE if i < 6 else RED if i >= 8 else "#adb5bd")
              for i in range(len(top10))]
    bars = ax.barh(top10["team"][::-1], top10["points"][::-1], color=colors[::-1])

    ax.set_xlabel("Punkty")
    title = f"Tabela ligowa{' — ' + season if season else ''} (Top 10)"
    ax.set_title(title, fontsize=14, fontweight="bold")

    for bar, pts in zip(bars, top10["points"][::-1]):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                str(pts), va="center", fontsize=9)

    # legenda
    from matplotlib.patches import Patch
    legend = [
        Patch(color=GREEN, label="Liga Mistrzów (1–4)"),
        Patch(color=BLUE,  label="Liga Europy (5–6)"),
        Patch(color=RED,   label="Strefa spadkowa (9–10 w top10)"),
    ]
    ax.legend(handles=legend, loc="lower right", fontsize=8)
    _save("03_standings.png")


# ── 4. Top strzelcy drużynowi ─────────────────────────────────────────────────
def plot_top_scoring_teams(top_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    palette = sns.color_palette("YlOrRd_r", len(top_df))
    ax.barh(top_df["team"][::-1], top_df["goals_scored"][::-1], color=palette)
    ax.set_xlabel("Strzelone bramki")
    ax.set_title("Top 10 drużyn — strzelone bramki", fontsize=14, fontweight="bold")
    for i, v in enumerate(top_df["goals_scored"][::-1]):
        ax.text(v + 0.3, i, str(int(v)), va="center", fontsize=9)
    _save("04_top_scoring_teams.png")


# ── 5. Trendy sezonowe ────────────────────────────────────────────────────────
def plot_season_trends(trends_df: pd.DataFrame) -> None:
    if trends_df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(trends_df["season"], trends_df["avg_goals"],
                 marker="o", color=BLUE, linewidth=2)
    axes[0].set_ylabel("Średnia bramek / mecz")
    axes[0].set_title("Śr. liczba bramek w sezonie")

    axes[1].plot(trends_df["season"], trends_df["home_win_pct"],
                 marker="s", color=GREEN, linewidth=2, label="% wygranych gospodarzy")
    axes[1].set_ylabel("% wygranych gospodarzy")
    axes[1].set_title("Przewaga własnego boiska")
    axes[1].set_ylim(0, 100)

    for ax in axes:
        ax.grid(axis="y", alpha=0.4)

    fig.suptitle("Trendy sezonowe", fontsize=15, fontweight="bold")
    _save("05_season_trends.png")


# ── 6. Korelacje cech z wynikiem ──────────────────────────────────────────────
def plot_correlation_bar(corr: pd.Series) -> None:
    if corr.empty:
        return
    colors = [GREEN if v > 0 else RED for v in corr.values]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(corr.index[::-1], corr.values[::-1], color=colors[::-1])
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Korelacja Pearsona z wynikiem")
    ax.set_title("Jak statystyki meczu korelują z wynikiem?",
                 fontsize=14, fontweight="bold")
    _save("06_feature_correlation.png")


# ── 7. Mapa cieplna korelacji ─────────────────────────────────────────────────
def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    cols = [
        "home_goals", "away_goals", "home_shots", "away_shots",
        "home_shots_on_target", "away_shots_on_target",
        "home_possession", "home_corners", "away_corners",
        "result_numeric",
    ]
    available = [c for c in cols if c in df.columns]
    if len(available) < 3:
        return

    corr = df[available].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=0.5, ax=ax, mask=mask,
                vmin=-1, vmax=1)
    ax.set_title("Mapa korelacji cech meczowych", fontsize=14, fontweight="bold")
    _save("07_correlation_heatmap.png")


# ── 8. Feature importance (ML) ────────────────────────────────────────────────
def plot_feature_importance(fi_df: pd.DataFrame) -> None:
    if fi_df.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    palette = sns.color_palette("Blues_r", len(fi_df))
    ax.barh(fi_df["feature"][::-1], fi_df["importance"][::-1], color=palette)
    ax.set_xlabel("Ważność cechy (Gini)")
    ax.set_title("Random Forest — ważność cech\n(przewidywanie wyniku)",
                 fontsize=14, fontweight="bold")
    _save("08_feature_importance.png")


# ── 9. Macierz pomyłek ────────────────────────────────────────────────────────
def plot_confusion_matrix(cm: np.ndarray, classes: list) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes,
                linewidths=0.5, ax=ax)
    ax.set_xlabel("Przewidywany wynik")
    ax.set_ylabel("Rzeczywisty wynik")
    ax.set_title("Macierz pomyłek — Random Forest",
                 fontsize=14, fontweight="bold")
    _save("09_confusion_matrix.png")


# ── 10. Strzały vs Bramki ─────────────────────────────────────────────────────
def plot_shots_vs_goals(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (side, color, label) in zip(axes, [
        ("home", GREEN, "Gospodarze"),
        ("away", RED, "Goście"),
    ]):
        shots_col = f"{side}_shots_on_target"
        goals_col = f"{side}_goals"
        if shots_col not in df.columns or goals_col not in df.columns:
            continue
        ax.scatter(df[shots_col], df[goals_col],
                   alpha=0.25, s=18, color=color)
        # linia trendu
        z = np.polyfit(df[shots_col].fillna(0), df[goals_col].fillna(0), 1)
        p = np.poly1d(z)
        xs = np.linspace(0, df[shots_col].max(), 100)
        ax.plot(xs, p(xs), color="black", linewidth=1.5, linestyle="--")
        ax.set_xlabel("Strzały na bramkę")
        ax.set_ylabel("Bramki")
        ax.set_title(f"{label}: strzały vs bramki")

    fig.suptitle("Strzały celne a strzelone bramki", fontsize=15, fontweight="bold")
    _save("10_shots_vs_goals.png")
