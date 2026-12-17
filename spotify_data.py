"""
Loads the Spotify songs and holds the list of audio features the models use, so every script reads
the data the same way.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "spotify_songs.csv"
FEATURES = [
    "danceability", "energy", "key", "loudness", "mode",
    "speechiness", "acousticness", "instrumentalness",
    "liveness", "valence", "tempo", "duration_ms",
]
GENRE = "playlist_genre"
SONG_ID = "track_id"


def load_songs(path=DATA):
    """Every row of the songs file as a table."""
    return pd.read_csv(path)


def features_and_genres(songs):
    """The audio feature columns (X) and the genre column (y)."""
    return songs[FEATURES], songs[GENRE]
