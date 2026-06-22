"""Recall@K on held-out interactions, plus an analytical random baseline."""

import numpy as np

from two_tower.data import Dataset
from two_tower.model import TwoTowerModel
from two_tower.retrieve import recommend


def random_recall_at_k(ds: Dataset, k: int = 10) -> float:
    return k / ds.vocab.n_events


def recall_at_k(
    model: TwoTowerModel, ds: Dataset, index: np.ndarray, k: int = 10, device=None
) -> float:
    hits = 0
    for user_id, event_id in ds.test_pairs:
        recs = recommend(model, ds, index, int(user_id), k=k, device=device)
        if int(event_id) in recs:
            hits += 1
    return hits / len(ds.test_pairs)
