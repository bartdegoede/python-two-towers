import numpy as np
import torch

from two_tower.data import generate_data
from two_tower.model import TwoTowerModel
from two_tower.retrieve import build_index, recommend


def test_index_shape_and_normalized():
    ds = generate_data(n_users=50, n_events=120, seed=0)
    model = TwoTowerModel(ds.vocab)
    index = build_index(model, ds, device=torch.device("cpu"))
    assert index.shape == (120, 32)
    norms = np.linalg.norm(index, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_recommend_returns_k_unseen_ids():
    ds = generate_data(n_users=50, n_events=120, seed=0)
    model = TwoTowerModel(ds.vocab)
    index = build_index(model, ds, device=torch.device("cpu"))
    recs = recommend(model, ds, index, user_id=0, k=10, device=torch.device("cpu"))
    assert len(recs) == 10
    assert len(set(recs)) == 10
    assert all(0 <= r < ds.vocab.n_events for r in recs)
    assert set(recs).isdisjoint(ds.user_seen[0])
