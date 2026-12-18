"""Ranking over the catalog and metrics over explicit logged ratings."""

import numpy as np
from scipy import sparse

from .data import likes
from .graph import top_rows


def recommend(sources, seen, pairs, score, k, batch=512):
    """Pool scores across anchors. A missing candidate never fills an empty slot."""
    n_users, n_items = seen.shape
    weights = sparse.csr_matrix((np.asarray(score, np.float32), (pairs.a, pairs.b)),
                                shape=(n_items, n_items))
    weights.eliminate_zeros()
    result = np.full((n_users, k), -1, np.int32)
    sizes = np.zeros(n_users, np.int32)
    for start in range(0, n_users, batch):
        pooled = sources[start:start+batch] @ weights
        known = seen[start:start+batch].copy()
        known.data.fill(1)
        pooled = pooled - pooled.multiply(known)
        pooled.eliminate_zeros()
        sizes[start:start+pooled.shape[0]] = np.diff(pooled.indptr)
        best = top_rows(pooled, k)
        rows = np.repeat(np.arange(best.shape[0]), np.diff(best.indptr))
        cols = np.arange(best.nnz) - best.indptr[rows]
        result[start + rows, cols] = best.indices
    return result, sizes


def popular(seen, k):
    order = np.argsort(-np.asarray(seen.sum(axis=0)).ravel().astype(np.int64), kind="stable")
    result = np.full((seen.shape[0], k), -1, np.int32)
    mask = np.zeros(seen.shape[1], dtype=bool)
    for u, (i, j) in enumerate(zip(seen.indptr[:-1], seen.indptr[1:])):
        ids = seen.indices[i:j]
        mask[ids] = True
        pool = order[:len(ids)+k]
        top = pool[~mask[pool]][:k]
        result[u, :len(top)] = top
        mask[ids] = False
    return result


def eligible(heldout, seen):
    """Remove seen items, even if the previous rating was zero."""
    positive = likes(heldout)
    known = seen.copy()
    known.data.fill(1)
    return positive - positive.multiply(known)


def user_metrics(recs, targets, k):
    """Return one row per user with a target. No dependence on retrieval coverage."""
    discount = 1 / np.log2(np.arange(k) + 2)
    counts = np.diff(targets.indptr)
    valid = counts > 0
    items = recs[valid, :k]
    rows = np.repeat(np.flatnonzero(valid), k)
    hits = np.asarray(targets[rows, np.maximum(items.ravel(), 0)]).reshape(items.shape)
    hits = hits * (items >= 0)
    ideal = np.cumsum(discount)[np.minimum(counts[valid], k) - 1]
    return np.column_stack((hits @ discount / ideal, hits.sum(axis=1) / counts[valid]))


def group_ndcg(log, pairs, score, k=10):
    """Rank the same rated pairs in each (user, anchor) group, ties by item."""
    group, edge, y = log.group.to_numpy(), log.edge.to_numpy(), log.y.to_numpy()
    order = np.lexsort((pairs.b.to_numpy()[edge], -score[edge], group))
    _, starts, size = np.unique(group[order], return_index=True, return_counts=True)
    truth = y[order]
    positives = np.add.reduceat(truth, starts)
    rank = np.arange(len(order)) - np.repeat(starts, size)
    discount = np.r_[1 / np.log2(np.arange(k) + 2), 0.]
    dcg = np.add.reduceat(truth * discount[np.minimum(rank, k)], starts)
    ideal = np.r_[0., discount.cumsum()][np.minimum(positives, k)]
    ndcg = np.divide(dcg, ideal, out=np.zeros_like(dcg), where=ideal > 0)
    return ndcg, positives, size


def interval(delta, seed, repeats=1000):
    """Paired bootstrap over users, keeping all methods aligned."""
    rng = np.random.default_rng(seed)
    means = [delta[rng.integers(len(delta), size=len(delta))].mean() for _ in range(repeats)]
    return np.quantile(means, [0.025, 0.975])
