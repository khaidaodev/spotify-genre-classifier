"""
Makes an 80/20 split that keeps every song on one side: all the rows of a song go either to the
training rows or to the test rows, never both. It still keeps the six genres in about the same
proportions on both sides. It uses scikit-learn's StratifiedGroupKFold with five folds and takes
the first fold as the test rows, with a fixed seed so it is the same split every run.

Run it with:
    python3 grouped_split.py
"""

from sklearn.model_selection import StratifiedGroupKFold

from spotify_data import GENRE, SONG_ID, load_songs

SEED = 42


def grouped_split(songs, seed=SEED):
    """(training row positions, test row positions), with no song on both sides."""
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    return next(folds.split(songs, songs[GENRE], groups=songs[SONG_ID]))


def shared_songs(songs, train_rows, test_rows):
    """How many different songs have rows on both sides."""
    return len(set(songs[SONG_ID].iloc[train_rows]) & set(songs[SONG_ID].iloc[test_rows]))


if __name__ == "__main__":
    songs = load_songs()
    train_rows, test_rows = grouped_split(songs)
    print(f"Training rows: {len(train_rows)}, test rows: {len(test_rows)} ({len(test_rows) / len(songs):.1%})")
    print(f"Songs on both sides: {shared_songs(songs, train_rows, test_rows)}")
    shares = songs[GENRE].iloc[test_rows].value_counts(normalize=True).sort_index()
    all_shares = songs[GENRE].value_counts(normalize=True).sort_index()
    for genre in shares.index:
        print(f"  {genre}: {shares[genre]:.1%} of the test rows, {all_shares[genre]:.1%} of all rows")
    biggest = float((shares - all_shares).abs().max())
    print(f"SUMMARY train={len(train_rows)} test={len(test_rows)} shared={shared_songs(songs, train_rows, test_rows)} "
          f"biggest_gap={biggest * 100:.1f}")
