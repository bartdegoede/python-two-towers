"""Training loop using in-batch negatives.

For a batch of B (user, positive_event) pairs we compute a B×B similarity
matrix. Row i's positive is column i; every other column is a negative. A
cross-entropy over each row is the sampled-softmax / contrastive loss.
"""

import numpy as np
import torch
import torch.nn.functional as F

from two_tower.data import Dataset, event_features, user_features
from two_tower.model import TwoTowerModel


def in_batch_softmax_loss(
    user_vecs: torch.Tensor, event_vecs: torch.Tensor, temperature: float = 0.05
) -> torch.Tensor:
    logits = (user_vecs @ event_vecs.t()) / temperature
    labels = torch.arange(user_vecs.shape[0], device=user_vecs.device)
    return F.cross_entropy(logits, labels)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_batch_tensors(ds: Dataset, user_ids, event_ids, device):
    uf = user_features(ds, user_ids)
    ef = event_features(ds, event_ids)
    u = {k: torch.as_tensor(v, dtype=torch.long, device=device) for k, v in uf.items()}
    e = {k: torch.as_tensor(v, dtype=torch.long, device=device) for k, v in ef.items()}
    return u, e


def train(
    model: TwoTowerModel,
    ds: Dataset,
    epochs: int = 15,
    batch_size: int = 256,
    lr: float = 1e-2,
    temperature: float = 0.05,
    device: torch.device = None,
    seed: int = 0,
) -> list:
    device = device or get_device()
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    pairs = ds.train_pairs
    history = []

    for _ in range(epochs):
        order = rng.permutation(len(pairs))
        epoch_losses = []
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            if len(idx) < 2:  # in-batch negatives need >=2 rows
                continue
            batch = pairs[idx]
            u_feats, e_feats = make_batch_tensors(ds, batch[:, 0], batch[:, 1], device)
            user_vecs = model.encode_user(u_feats)
            event_vecs = model.encode_event(e_feats)
            loss = in_batch_softmax_loss(user_vecs, event_vecs, temperature)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
        history.append(float(np.mean(epoch_losses)))
    return history
