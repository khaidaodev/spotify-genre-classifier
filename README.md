# Spotify Genre Classifier

My first proper end-to-end ML project. Can you actually predict a song's genre just from its audio characteristics (danceability, energy, tempo, that sort of thing), with zero info about the artist or title?

## The data

32,833 real Spotify tracks across 6 genres (EDM, rap, pop, R&B, latin, rock). Each track comes with 12 numeric audio features straight from Spotify's own API: danceability, energy, key, loudness, mode, speechiness, acousticness, instrumentalness, liveness, valence, tempo, duration.

## How it's put together

| File | What it does |
|---|---|
| `01_explore.py` | loads the data, checks the shape, missing values, whether genres are balanced |
| `02_visualize.py` | boxplots comparing the audio features across genres |
| `03_train_model.py` | trains the model and checks how good it actually is |

Run them in order:

```bash
pip install -r requirements.txt
python3 01_explore.py
python3 02_visualize.py
python3 03_train_model.py
```

The packages in `requirements.txt` are pinned to the exact versions I ran this with, on Python
3.14.7, so `pip3 install -r requirements.txt` gets the same ones.

## The model

A Random Forest classifier (basically a big group of decision trees that each vote on the answer), trained on an 80/20 split, so the score below is on songs the model never saw while training.

Also ran 5-fold cross-validation on the training set before touching the test set at all. The problem with just one fixed 80/20 split is the accuracy you get depends partly on luck, which songs happened to land in the test set that time round. Cross-validation splits the training data 5 ways and rotates which chunk gets held out, so you get 5 accuracy readings instead of 1: 55.2% on average, +/- 0.6% between folds, using the library's default settings (200 trees, no depth limit, etc).

Then used that cross-validation to actually do something useful: a random search over Random Forest hyperparameters (number of trees, tree depth, how many features each split considers, minimum samples per split/leaf), 6 random combinations checked across all 5 folds each, picking whichever combination scored best on average rather than just going with the defaults. Winner: 250 trees, max depth 30, `max_features="log2"`, `min_samples_split=10`, `min_samples_leaf=2`. That nudged cross-validation accuracy from 55.2% to 55.7%, a small but real gain, tuning a Random Forest that's already close to its ceiling on this data only buys you so much, which is itself a useful thing to know rather than assume.

Test accuracy (tuned model): 55.7%. Doesn't sound huge on its own, but random guessing across 6 genres would only get you about 16.7%, so this is roughly 3.3x better than just guessing.

![Confusion matrix](confusion_matrix.png)

### What it's good and bad at

Best at spotting rock (71% F1, F1 is basically a combined precision and recall score, one number that punishes a model for being wrong either by missing tracks or wrongly flagging them) and EDM (67% F1). Makes sense, both have a pretty consistent audio fingerprint: rock leans lower danceability with more energy swings, EDM is just high energy in a specific tempo range.

Worst at pop, only 37% F1, mostly getting confused with R&B and latin. Honestly this tracks though. Pop isn't really its own sound, it's more of a commercial label that borrows bits from whatever genre is popular at the time, so there isn't one clean audio signature for the model to latch onto. Kind of a nice thing to have found out by accident rather than something I set out to prove.

![Feature importance](feature_importance.png)

Tempo, speechiness, and danceability came out as the most important features for the tuned model, before tuning it was danceability, energy, and speechiness. The ranking shifting a bit after tuning (`max_features="log2"` means each split only gets to consider a smaller random slice of features rather than most of them) was a good reminder that "feature importance" isn't some fixed property of the data, it's a property of the specific model you trained.

## Later checks

**Songs that appear more than once:** the songs come from playlists, and one song can be in several.
check_duplicates.py finds 28,356 different songs in the 32,833 rows: 3,166 songs are in more than
one row, and 1,687 of those have more than one genre. With the 80/20 split in 03_train_model.py,
1,302 of the 6,567 test rows (19.8%) have a song that's also in the training rows, so they aren't
really new songs to the model. The run took 1.008 seconds.

**A split that keeps each song on one side:** grouped_split.py makes an 80/20 split where all of a
song's rows go to the same side (26,266 training rows, 6,567 test rows), with the six genres in
about the same proportions on both sides (the biggest difference is 0.0 points). None of the songs
are on both sides. The run took 3.129 seconds.

## What I'd try next

- Use the finer-grained `playlist_subgenre` labels instead, harder problem
- Try XGBoost or LightGBM and see if it beats the tuned Random Forest
- Widen the hyperparameter search (more combinations, wider ranges) now that the pipeline for it exists, this run only checked 6 combinations to keep it running in a couple of minutes

## Testing and git

`tests/` holds the tests, run them with `python3 -m pytest tests/`. They start with
`spotify_data.py`, which loads the songs and holds the list of 12 audio features, so every script
reads the data the same way. One test checks the real songs file: every column is there, no audio
feature is missing, and there are 6 genres. The commits track real steps, one change at a time.

## Tools used

Python, pandas, scikit-learn, matplotlib, seaborn.
