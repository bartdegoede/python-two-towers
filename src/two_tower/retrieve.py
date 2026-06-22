"""Serving-time retrieval: precompute the event index, then top-k by cosine.

Because both towers L2-normalize their outputs, a dot product equals cosine
similarity, so a single matrix multiply scores the whole catalog.
"""

import numpy as np
import torch

from two_tower.data import Dataset, event_features, user_features
from two_tower.model import TwoTowerModel
from two_tower.train import get_device


@torch.no_grad()
def build_index(
    model: TwoTowerModel, ds: Dataset, device: torch.device = None
) -> np.ndarray:
    device = device or get_device()
    model.to(device)
    model.eval()
    ef = event_features(ds, np.arange(ds.vocab.n_events))
    feats = {
        k: torch.as_tensor(v, dtype=torch.long, device=device) for k, v in ef.items()
    }
    return model.encode_event(feats).cpu().numpy()


@torch.no_grad()
def recommend(
    model: TwoTowerModel,
    ds: Dataset,
    index: np.ndarray,
    user_id: int,
    k: int = 10,
    device: torch.device = None,
    exclude_seen: bool = True,
) -> list:
    device = device or get_device()
    model.to(device)
    model.eval()
    uf = user_features(ds, np.array([user_id]))
    feats = {
        key: torch.as_tensor(v, dtype=torch.long, device=device)
        for key, v in uf.items()
    }
    query = model.encode_user(feats).cpu().numpy()[0]  # (out_dim,)
    scores = index @ query  # (n_events,)
    if exclude_seen:
        for e in ds.user_seen.get(user_id, set()):
            scores[e] = -np.inf
    top = np.argsort(-scores)[:k]
    return [int(e) for e in top]
