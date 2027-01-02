"""Exact and approximate nearest-neighbor search (Part 3, Section 2)."""

from __future__ import annotations

import numpy as np

from .metrics import top_k


def index_bytes(n_titles: int, dim: int, bytes_per_number: int = 4) -> int:
    """1,000,000 titles x 128 numbers x 4 bytes = 512 MB."""
    return n_titles * dim * bytes_per_number


class IVFIndex:
    """Inverted-file index: cluster the titles, then search only the closest clusters.

    It is the idea behind many production indexes in 30 lines of NumPy. Use FAISS or ScaNN for
    real traffic. The vectors must be L2-normalized.
    """

    def __init__(self, n_clusters: int = 64, seed: int = 0):
        self.n_clusters, self.seed = n_clusters, seed

    def build(self, vectors: np.ndarray, max_train: int = 50_000) -> IVFIndex:
        from sklearn.cluster import MiniBatchKMeans

        rng = np.random.default_rng(self.seed)
        sample = vectors[rng.permutation(len(vectors))[:max_train]]
        km = MiniBatchKMeans(self.n_clusters, random_state=self.seed, n_init=3, batch_size=4096)
        km.fit(sample)
        self.centers = km.cluster_centers_
        label = np.concatenate(
            [
                (c @ self.centers.T).argmax(1)
                for c in np.array_split(vectors, len(vectors) // 100_000 + 1)
            ]
        )
        self.ids = np.argsort(label, kind="stable")
        self.vectors = vectors[self.ids]
        self.start = np.searchsorted(label[self.ids], np.arange(self.n_clusters + 1))
        return self

    def search(self, query: np.ndarray, k: int, n_probe: int = 8) -> np.ndarray:
        """Titles for one query, best first. Fewer than k if the probed clusters are small."""
        probe = top_k(query @ self.centers.T, n_probe)[0]
        rows = np.concatenate([np.arange(self.start[c], self.start[c + 1]) for c in probe])
        best = top_k(self.vectors[rows] @ query, k)[0]
        return self.ids[rows[best]]
