"""Item graph and a truncated Personalized PageRank walk."""

import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize

from .data import likes


def top_rows(x, k):
    """Keep up to k nonzero neighbours per row, smaller item ID first on ties."""
    x = x.tocsr()
    x.eliminate_zeros()

    size = np.minimum(np.diff(x.indptr), k)
    offsets = np.r_[0, np.cumsum(size)]
    take = np.empty(offsets[-1], dtype=np.int32)
    for i, (start, stop) in enumerate(zip(x.indptr[:-1], x.indptr[1:])):
        scores = x.data[start:stop]
        if len(scores) > k:
            cut = np.partition(scores, -k)[-k]
            best = np.flatnonzero(scores > cut)
            tied = np.flatnonzero(scores == cut)
            need = k - len(best)
            if len(tied) > need:
                tied = tied[np.argsort(x.indices[start:stop][tied])[:need]]
            ids = np.concatenate((best, tied))
        else:
            ids = np.arange(len(scores))
        take[offsets[i]:offsets[i+1]] = start + ids[np.lexsort((x.indices[start:stop][ids], -scores[ids]))]
    return sparse.csr_matrix((x.data[take], x.indices[take], offsets), x.shape)


def item_graph(history, degree=64, shrink=12, batch=1024):
    positive = likes(history).astype(np.float32)
    weighted = normalize(positive, norm="l2", axis=1)
    left = weighted.T.tocsr()
    binary = positive.T.tocsr()
    norms = np.sqrt(np.asarray(weighted.power(2).sum(axis=0)).ravel())
    blocks = []
    for start in range(0, left.shape[0], batch):
        rows = slice(start, start + batch)
        co = left[rows] @ weighted
        counts = binary[rows] @ positive
        assert np.array_equal(co.indptr, counts.indptr) and np.array_equal(co.indices, counts.indices)
        src = np.repeat(np.arange(co.shape[0], dtype=np.int32) + start, np.diff(co.indptr))
        co.data /= norms[src] * norms[co.indices]
        co.data *= counts.data / (counts.data + shrink)
        co.data[src == co.indices] = 0
        blocks.append(top_rows(co, degree))
    return normalize(sparse.vstack(blocks, format="csr"), norm="l1", axis=1)


def pagerank(transition, restart=0.4, steps=4, width=128, batch=1024):
    """Propagate a block of seeds at a time through the same transition matrix."""
    blocks = []
    for start in range(0, transition.shape[0], batch):
        seeds = transition[start:start + batch]
        walk = seeds
        for _ in range(steps - 1):
            walk = top_rows(restart * seeds + (1 - restart) * (walk @ transition), width)
        blocks.append(walk)
    result = sparse.vstack(blocks, format="csr")
    result.setdiag(0)
    result.eliminate_zeros()
    return result


def lookup(matrix, rows, cols):
    matrix.sort_indices()
    return np.asarray(matrix[rows, cols]).ravel()
