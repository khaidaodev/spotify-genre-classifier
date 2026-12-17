"""
Tests for spotify_data.py, using a tiny made-up songs file, plus a check on the real songs file
that is in the repo.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import spotify_data


def test_there_are_twelve_audio_features_and_no_genre_among_them():
    assert len(spotify_data.FEATURES) == 12
    assert spotify_data.GENRE not in spotify_data.FEATURES


def test_features_and_genres_picks_the_right_columns(tmp_path):
    row = {name: 1.0 for name in spotify_data.FEATURES}
    row.update({"track_id": "a", "playlist_genre": "rock", "track_name": "x"})
    path = tmp_path / "songs.csv"
    pd.DataFrame([row, {**row, "track_id": "b", "playlist_genre": "pop"}]).to_csv(path, index=False)
    X, y = spotify_data.features_and_genres(spotify_data.load_songs(path))
    assert list(X.columns) == spotify_data.FEATURES
    assert list(y) == ["rock", "pop"]


def test_the_real_songs_file_has_every_column_and_no_missing_features():
    songs = spotify_data.load_songs()
    for column in spotify_data.FEATURES + [spotify_data.GENRE, spotify_data.SONG_ID]:
        assert column in songs.columns
    assert songs[spotify_data.FEATURES].isnull().sum().sum() == 0
    assert songs[spotify_data.GENRE].nunique() == 6
