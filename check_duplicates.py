"""
Checks how often the same song turns up more than once in the data. The songs come from Spotify
playlists, and one song can be in several playlists, sometimes with a different genre each time.
That matters for the 80/20 split in 03_train_model.py: if a song is in both the training and the
test songs, the test score isn't really about songs the model has never seen. This counts the
repeats, the songs with more than one genre, and the test rows whose song is also in the training
rows under that same split.

Run it with:
    python3 check_duplicates.py
"""

from sklearn.model_selection import train_test_split

from spotify_data import GENRE, SONG_ID, features_and_genres, load_songs


def repeated_songs(songs):
    """How many different songs appear in more than one row."""
    return int((songs[SONG_ID].value_counts() > 1).sum())


def songs_with_several_genres(songs):
    """How many different songs have more than one genre across their rows."""
    return int((songs.groupby(SONG_ID)[GENRE].nunique() > 1).sum())


def test_rows_seen_in_training(train_ids, test_ids):
    """How many test rows have a song that is also among the training rows."""
    seen = set(train_ids)
    return sum(1 for song in test_ids if song in seen)


if __name__ == "__main__":
    songs = load_songs()
    X, y = features_and_genres(songs)
    X_train, X_test, _, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    overlap = test_rows_seen_in_training(songs.loc[X_train.index, SONG_ID], songs.loc[X_test.index, SONG_ID])
    print(f"Rows: {len(songs)}, different songs: {songs[SONG_ID].nunique()}")
    print(f"Songs in more than one row: {repeated_songs(songs)}")
    print(f"Songs with more than one genre: {songs_with_several_genres(songs)}")
    print(f"Test rows whose song is also in the training rows (the 80/20 split): {overlap} of {len(X_test)}")
    print(f"SUMMARY rows={len(songs)} songs={songs[SONG_ID].nunique()} repeated={repeated_songs(songs)} "
          f"several_genres={songs_with_several_genres(songs)} test={len(X_test)} test_seen={overlap}")
