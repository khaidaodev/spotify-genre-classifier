"""
Tests for grouped_split.py, using made-up rows where several songs have more than one row.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import grouped_split


def made_up_songs():
    rows = []
    for i in range(60):
        genre = ["pop", "rock", "rap"][i % 3]
        rows += [{"track_id": f"s{i}", "playlist_genre": genre}] * (1 + i % 3)
    return pd.DataFrame(rows)


def test_no_song_lands_on_both_sides():
    songs = made_up_songs()
    train_rows, test_rows = grouped_split.grouped_split(songs)
    assert grouped_split.shared_songs(songs, train_rows, test_rows) == 0
    assert len(train_rows) + len(test_rows) == len(songs)


def test_the_split_is_the_same_every_run():
    songs = made_up_songs()
    first = grouped_split.grouped_split(songs)
    second = grouped_split.grouped_split(songs)
    assert list(first[1]) == list(second[1])
