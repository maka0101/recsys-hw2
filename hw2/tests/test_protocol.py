import unittest

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from models.data import split
from models.evaluation import eligible, group_ndcg, popular, recommend, user_metrics
from models.ranking import logged_examples


class ProtocolTest(unittest.TestCase):
    def test_explicit_zeros_survive_split(self):
        x = csr_matrix(([0, 1] * 10, list(range(20)), [0, 10, 20]), shape=(2, 20))
        parts = split(x, seed=3)
        self.assertEqual([p.nnz for p in parts], [16, 2, 2])
        for u in range(2):
            cols = np.concatenate([p[u].indices for p in parts])
            np.testing.assert_array_equal(np.sort(cols), x[u].indices)
        np.testing.assert_array_equal(sum(parts).toarray(), x.toarray())

    def test_missing_is_not_a_negative(self):
        pairs = pd.DataFrame(dict(a=[0, 0, 0], b=[1, 2, 3]))
        anchors = csr_matrix([[1, 0, 0, 0]])
        ratings = csr_matrix(([0, 1], [1, 3], [0, 2]), shape=anchors.shape)
        log = logged_examples(anchors, ratings, pairs)
        self.assertEqual(log.edge.tolist(), [0, 2])
        self.assertEqual(log.y.tolist(), [0, 1])
        ndcg, _, _ = group_ndcg(log, pairs, np.array([3, 2, 1]))
        self.assertAlmostEqual(ndcg[0], 1 / np.log2(3))

    def test_pool_then_mask_and_keep_missed_targets(self):
        pairs = pd.DataFrame(dict(a=[0, 0, 1, 1], b=[2, 3, 3, 4]))
        seen = csr_matrix(([1, 1, 0], [0, 1, 2], [0, 3, 3]), shape=(2, 6))
        anchors = csr_matrix([[1, 1, 0, 0, 0, 0], [0]*6])
        rec, size = recommend(anchors, seen, pairs, [1, .4, .4, .6], k=3)
        np.testing.assert_array_equal(rec, [[3, 4, -1], [-1, -1, -1]])
        np.testing.assert_array_equal(size, [2, 0])
        self.assertNotIn(2, popular(seen, 3)[0])
        future = csr_matrix([[0, 0, 1, 1, 0, 1], [0, 0, 0, 0, 0, 1]])
        metrics = user_metrics(rec, eligible(future, seen), 3)
        np.testing.assert_allclose(metrics, [[1 / (1 + 1/np.log2(3)), .5], [0, 0]])

    def test_alignment_preserves_zero_and_inserts_missing_column(self):
        from models.data import align_columns
        x = csr_matrix(([0, 1], [0, 1], [0, 2]), shape=(1, 2))
        aligned = align_columns(x, [-9, 12], [12, 100, -9])
        np.testing.assert_array_equal(aligned.indices, [0, 2])
        np.testing.assert_array_equal(aligned.data, [1, 0])

    def test_two_step_walk_finds_indirect_neighbour(self):
        from models.graph import pagerank
        transition = csr_matrix([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
        scores = pagerank(transition, restart=.4, steps=2, width=3)
        np.testing.assert_allclose(scores.toarray()[0], [0., .4, .6])

    def test_graph_block_size_and_tie_breaks(self):
        from models.graph import item_graph, pagerank, top_rows
        x = csr_matrix([[1, 0, 1, 1, 0], [1, 1, 0, 0, 0], [0, 1, 1, 0, 0]])
        p = item_graph(x, degree=3, batch=2)
        q = item_graph(x, degree=3, batch=5)
        np.testing.assert_allclose(p.toarray(), q.toarray())
        np.testing.assert_allclose(pagerank(p, batch=1).toarray(),
                                   pagerank(q, batch=5).toarray())
        self.assertEqual(p[4].nnz, 0)
        unsorted = csr_matrix(([1., 1., 1.], [3, 0, 2], [0, 3]), shape=(1, 4))
        np.testing.assert_array_equal(top_rows(unsorted, 2).indices, [0, 2])

    def test_cold_item_keeps_text_neighbours(self):
        from models.content import candidates
        from models.ranking import pair_features
        titles = pd.Series(["советы садоводу"] * 3 + [f"обзор {i}" for i in range(25)])
        history = csr_matrix(([1, 1, 0], [0, 1, 2], [0, 3]), shape=(1, len(titles)))
        walk = csr_matrix(([.8], [1], [0, 1] + [1]*(len(titles)-1)),
                          shape=(len(titles), len(titles)))
        pairs = candidates(walk, titles, graph_k=1, text_k=2)
        self.assertTrue((pairs.a == 2).any())
        self.assertFalse(pairs.a.eq(pairs.b).any())
        self.assertFalse(pairs.duplicated(["a", "b"]).any())
        features = pair_features(history, pairs)
        self.assertTrue(np.isfinite(features.to_numpy()).all())
        row = features[(pairs.a == 0) & (pairs.b == 2)].iloc[0]
        self.assertEqual((row.trials, row.both), (1, 0))
