"""Join logged outcomes to i2i pairs and learn the two scores."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .data import likes
from .graph import top_rows


def anchors(history, limit, seed):
    sample = likes(history).astype(np.float32)
    sample.data = np.random.default_rng(seed).random(sample.nnz, dtype=np.float32)
    sample = top_rows(sample, limit)
    sample.data.fill(1)
    sample.sort_indices()
    return sample


def matches(sources, ratings, pairs, batch=256):
    """Emit only rated candidates. A group is one nonzero entry of sources."""
    a, b = pairs.a.to_numpy(), pairs.b.to_numpy()
    assert np.all(a[1:] >= a[:-1])
    offsets = np.r_[0, np.cumsum(np.bincount(a, minlength=sources.shape[1]))]
    for start in range(0, sources.shape[0], batch):
        observed = ratings[start:start + batch]
        labels = np.full(observed.shape, -1, dtype=np.int8)
        row = np.repeat(np.arange(observed.shape[0]), np.diff(observed.indptr))
        labels[row, observed.indices] = observed.data

        block = sources[start:start + batch]
        src = block.indices
        lengths = offsets[src + 1] - offsets[src]
        stops = lengths.cumsum()
        # Translate each position in the expanded block back to its row in pairs.
        edges = np.arange(lengths.sum()) + np.repeat(offsets[src + 1] - stops, lengths)
        users = np.repeat(np.arange(block.shape[0]), np.diff(block.indptr))
        y = labels[np.repeat(users, lengths), b[edges]]
        keep = np.flatnonzero(y >= 0)
        groups = np.searchsorted(stops, keep, side="right") + sources.indptr[start]
        yield groups, edges[keep], y[keep]


def pair_features(history, pairs, prior=30):
    """Estimate P(B liked | A liked, B rated) with shrinkage to the item rate."""
    pos = likes(history)
    seen = np.bincount(history.indices, minlength=history.shape[1])
    clicks = np.bincount(pos.indices, minlength=history.shape[1])
    rate = (clicks + prior * pos.nnz / history.nnz) / (seen + prior)
    a, b = pairs.a.to_numpy(), pairs.b.to_numpy()
    both = np.zeros(len(pairs), dtype=np.int32)
    trials = np.zeros(len(pairs), dtype=np.int32)
    for _, edge, y in matches(pos, history, pairs):
        np.add.at(both, edge, y)
        np.add.at(trials, edge, 1)
    assert (trials >= both).all()
    conditional = (both + prior * rate[b]) / (trials + prior)
    return pd.DataFrame(dict(
        a_likes=clicks[a], b_likes=clicks[b], a_rate=rate[a], b_rate=rate[b],
        b_seen=seen[b], both=both, trials=trials, conditional=conditional,
        gain=conditional - rate[b], exposure=trials / np.maximum(clicks[a], 1),
        cosine=both / np.sqrt(np.maximum(clicks[a] * clicks[b], 1)),
        lift=(both + 1) * history.shape[0] / (clicks[a] * clicks[b] + history.shape[0])
    ), dtype=np.float32)


def logged_examples(sources, ratings, pairs):
    blocks = (pd.DataFrame(dict(group=g, edge=e.astype(np.int32), y=y))
              for g, e, y in matches(sources, ratings, pairs))
    return pd.concat(blocks, ignore_index=True)


def fit_score(features, rows, y, seed, iterations=75):
    model = HistGradientBoostingClassifier(
        max_iter=iterations, learning_rate=0.09, max_leaf_nodes=15,
        min_samples_leaf=100, l2_regularization=2, early_stopping=False,
        random_state=seed,
    )
    model.fit(features.iloc[rows], y)
    return np.concatenate([model.predict_proba(features.iloc[i:i+250_000])[:, 1]
                           for i in range(0, len(features), 250_000)]).astype(np.float32)
