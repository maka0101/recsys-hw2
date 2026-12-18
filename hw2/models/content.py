"""Use titles for retrieval and reserve article bodies for weak supervision."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .graph import lookup, top_rows


def articles(root, ids):
    path = root / "item_meta" if (root / "item_meta").is_file() else root / "item_meta.gz"
    chunks = pd.read_csv(path, usecols=["itemId", "title", "content"],
                         chunksize=5000, keep_default_na=False)
    subset = pd.concat(piece[piece.itemId.isin(ids)] for piece in chunks)
    return subset.drop_duplicates("itemId").set_index("itemId").reindex(ids).fillna("")


def title_graph(titles, k):
    matrix = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                             max_df=.15, dtype=np.float32).fit_transform(titles)
    inverted = matrix.T.tocsr()
    try:
        from sparse_dot_topn import sp_matmul_topn
    except ImportError:
        # Exact fallback for environments without the compiled extension.
        chunks = [top_rows(matrix[i:i+256] @ inverted, k+1)
                  for i in range(0, matrix.shape[0], 256)]
        neighbours = sparse.vstack(chunks, format="csr")
    else:
        neighbours = sp_matmul_topn(matrix, inverted, top_n=k+1, n_threads=4)
    neighbours.setdiag(0)
    return top_rows(neighbours, k), matrix


def candidates(walk, titles, graph_k=64, text_k=32):
    text, matrix = title_graph(titles, text_k)
    ppr = top_rows(walk, graph_k)
    union = (text + ppr).tocsr()
    union.sort_indices()
    a, b = union.nonzero()
    similarity = np.empty(len(a), dtype=np.float32)
    for start in range(0, len(a), 8192):
        rows = slice(start, start + 8192)
        product = matrix[a[rows]].multiply(matrix[b[rows]])
        similarity[rows] = np.asarray(product.sum(axis=1)).ravel()
    return pd.DataFrame(dict(
        a=a, b=b, ppr=lookup(walk, a, b), title=similarity,
        from_graph=lookup(ppr, a, b) > 0, from_text=lookup(text, a, b) > 0,
    ))


def body_similarity(bodies, pairs, seed, components=96):
    # Short prefixes bring common Russian inflections closer.
    tokens = bodies.str.lower().str.replace(r"([а-яёa-z]{5})[а-яёa-z]+", r"\1", regex=True)
    words = TfidfVectorizer(token_pattern=r"(?u)\b[а-яёa-z]{4,}\b", min_df=4,
                            max_df=.12, sublinear_tf=True, dtype=np.float32)
    tfidf = words.fit_transform(tokens)
    dense = normalize(TruncatedSVD(components, n_iter=5, random_state=seed).fit_transform(tfidf))
    lexical, latent = [], []
    for start in range(0, len(pairs), 8192):
        chunk = pairs.iloc[start:start+8192]
        a, b = chunk.a.to_numpy(), chunk.b.to_numpy()
        lexical.append(np.asarray(tfidf[a].multiply(tfidf[b]).sum(axis=1)).ravel())
        latent.append(np.einsum("ij,ij->i", dense[a], dense[b]))
    return np.concatenate(lexical), np.concatenate(latent)
