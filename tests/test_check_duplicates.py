"""
Tests for check_duplicates.py, using a few made-up rows instead of the real songs.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import check_duplicates

SONGS = pd.DataFrame({
    "track_id": ["a", "a", "b", "c", "c", "c"],
    "playlist_genre": ["pop", "rock", "rap", "edm", "edm", "edm"],
})


def test_repeated_songs_counts_songs_not_rows():
    assert check_duplicates.repeated_songs(SONGS) == 2


def test_songs_with_several_genres():
    assert check_duplicates.songs_with_several_genres(SONGS) == 1


def test_test_rows_seen_in_training():
    assert check_duplicates.test_rows_seen_in_training(["a", "b"], ["a", "c", "a", "d"]) == 2
