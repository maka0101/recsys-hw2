"""Zen CSV files. The sparse matrices store explicit zeros for negative ratings."""

import csv
import gzip
import hashlib
import json
import shutil
import tarfile
import urllib.request
import time
from array import array
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

URL = "https://dl.dropboxusercontent.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz"
SHA256 = "fccb1606c88648bfb991a92d15f94fa0fd789ccb0e1f74111f14915c28dcfeb3"


MEMBERS = {
    "user_ratings.gz": "8afabc963b71a85efc91381a6986a444e2ca7f084aeb63902a07784da87a62e7",
    "item_meta.gz": "de7e4f7461105221c85ffcbfef3c54a1cfa5b2677a7b5d25bc01faea0865cfa7",
}


CSV_SHA256 = {
    "user_ratings": "a962b91007ab4c57cff270ac794f48d087e4ba5a43f93196b10b311161cdde8d",
    "item_meta": "f53bee9f6d0a8290b7df6e8fd454300f4b44be1b4eeb63e2d002cc3be39912ac",
}


def check_file(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Check the download: {path}")


def prepare(root=Path("data"), inputs=Path("/kaggle/input")):
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "zen_dataset.tar.gz"
    if inputs.is_dir():
        # Kaggle may extract a tarball before mounting it read-only.
        csv_files = {name: next(inputs.rglob(name), None) for name in CSV_SHA256}
        if all(csv_files.values()):
            for name, path in csv_files.items():
                check_file(path, CSV_SHA256[name])
                if not (root / name).exists():
                    (root / name).symlink_to(path.resolve())
            return root
        for name in MEMBERS:
            source = next(inputs.rglob(name), None)
            if source is not None and not (root / name).exists():
                shutil.copyfile(source, root / name)
        archive = next(inputs.rglob("zen_dataset.tar.gz"), archive)
        if not archive.exists():
            archive = next(inputs.rglob("zen_dataset.tar"), archive)
    if all((root / name).is_file() for name in MEMBERS):
        for name, digest in MEMBERS.items():
            check_file(root / name, digest)
        return root
    if not archive.exists():
        tmp = archive.with_suffix(".part")
        for attempt in range(3):
            try:
                request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(request, timeout=120) as src, tmp.open("wb") as out:
                    shutil.copyfileobj(src, out, length=2**20)
                if tmp.stat().st_size != 762860607:
                    raise OSError("Incomplete Zen archive")
                tmp.replace(archive)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(3 * (attempt + 1))
    if archive.suffix == ".gz":
        check_file(archive, SHA256)
    with tarfile.open(archive, "r|*") as tar:
        for entry in tar:
            name = Path(entry.name).name
            if entry.isfile() and name in MEMBERS:
                tmp = (root / name).with_suffix(".part")
                with tmp.open("wb") as out:
                    shutil.copyfileobj(tar.extractfile(entry), out)
                check_file(tmp, MEMBERS[name])
                tmp.replace(root / name)
    for name in MEMBERS:
        if not (root / name).is_file():
            raise FileNotFoundError(name)
    return root


def ratings(root, part):
    """Keep user order and original 64-bit IDs, with a separate index per part."""
    column = {"train": "trainRatings", "test": "testRatings"}[part]
    cache = root / f"{part}.npz"
    if not cache.exists():
        csv.field_size_limit(2**26)
        users, offsets = [], [0]
        codes, indices, values = {}, array("i"), bytearray()
        raw = root / "user_ratings"
        stream = raw.open() if raw.is_file() else gzip.open(root / "user_ratings.gz", "rt")
        with stream as f:
            for row in csv.DictReader(f):
                users.append(int(row["userId"]))
                scores = json.loads(row[column].replace("'", '"'))
                for key in scores:
                    indices.append(codes.setdefault(key, len(codes)))
                values.extend(scores.values())
                offsets.append(len(values))
        np.savez(cache, users=np.array(users, dtype=np.int64),
                 items=np.fromiter(codes, dtype=np.int64),
                 indices=np.frombuffer(indices, dtype=np.int32),
                 data=np.frombuffer(values, dtype=np.uint8),
                 indptr=np.array(offsets, dtype=np.int32))
    with np.load(cache) as z:
        users, items = z["users"], z["items"]
        x = csr_matrix((z["data"], z["indices"], z["indptr"]), (len(users), len(items)))
    x.sort_indices()
    assert x.data.max() == 1 and x.has_canonical_format
    assert len(np.unique(users)) == len(users)
    return users, items, x


def split(x, seed, fraction=0.15):
    """Reserve two disjoint floors of fraction * n per user."""
    rng = np.random.default_rng(seed)
    fold = np.zeros(x.nnz, dtype=np.uint8)
    for start, stop in zip(x.indptr[:-1], x.indptr[1:]):
        n = int((stop - start) * fraction)
        row = fold[start:stop]
        row[:n], row[n:2*n] = 1, 2
        rng.shuffle(row)

    def subset(k):
        mask = fold == k
        offsets = np.empty(x.nnz + 1, np.int32)
        offsets[0] = 0
        np.cumsum(mask, out=offsets[1:])
        return csr_matrix((x.data[mask], x.indices[mask], offsets[x.indptr]), x.shape)

    return tuple(subset(k) for k in range(3))


def likes(x):
    y = x.copy()
    y.eliminate_zeros()
    return y


def align_columns(x, original_ids, desired_ids):
    """Align columns by external ID, inserting empty columns for missing items."""
    import pandas as pd
    from scipy.sparse import hstack

    columns = pd.Index(original_ids).get_indexer(desired_ids)
    empty = csr_matrix((x.shape[0], 1), dtype=x.dtype)
    # get_indexer returns -1 for a missing ID, pointing to the appended column.
    aligned = hstack([x, empty], format="csr")[:, columns]
    aligned.sort_indices()
    return aligned
