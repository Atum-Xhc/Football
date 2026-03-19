import pandas as pd
import os


def load_matches(filepath: str = "data/raw/matches.csv") -> pd.DataFrame:
    """Wczytuje plik CSV z danymi meczów."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Brak pliku: {filepath}\n"
            "Uruchom najpierw: python generate_sample_data.py\n"
            "lub pobierz dane np. z https://www.football-data.co.uk/"
        )
    df = pd.read_csv(filepath)
    print(f"[load] Wczytano {len(df)} meczów | kolumny: {list(df.columns)}")
    return df
