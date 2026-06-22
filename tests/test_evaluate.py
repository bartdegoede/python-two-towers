import torch

from two_tower.data import generate_data
from two_tower.evaluate import random_recall_at_k, recall_at_k
from two_tower.model import TwoTowerModel
from two_tower.retrieve import build_index
from two_tower.train import train


def test_random_baseline_value():
    ds = generate_data(n_users=50, n_events=100, seed=0)
    assert abs(random_recall_at_k(ds, k=10) - 0.1) < 1e-9


def test_recall_in_range():
    ds = generate_data(n_users=50, n_events=120, seed=0)
    model = TwoTowerModel(ds.vocab)
    index = build_index(model, ds, device=torch.device("cpu"))
    r = recall_at_k(model, ds, index, k=10, device=torch.device("cpu"))
    assert 0.0 <= r <= 1.0


def test_trained_beats_random():
    ds = generate_data(n_users=150, n_events=300, interactions_per_user=20, seed=0)
    model = TwoTowerModel(ds.vocab)
    train(
        model,
        ds,
        epochs=20,
        batch_size=128,
        lr=1e-2,
        device=torch.device("cpu"),
        seed=0,
    )
    index = build_index(model, ds, device=torch.device("cpu"))
    r = recall_at_k(model, ds, index, k=20, device=torch.device("cpu"))
    assert r > 3 * random_recall_at_k(ds, k=20)
