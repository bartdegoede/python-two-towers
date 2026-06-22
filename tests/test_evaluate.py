import torch

from two_tower.data import generate_data
from two_tower.evaluate import (
    ndcg_at_k,
    random_recall_at_k,
    recall_at_k,
    two_stage_ndcg,
)
from two_tower.model import TwoTowerModel
from two_tower.rank import train_ranker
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


def test_ndcg_perfect_is_one():
    assert abs(ndcg_at_k([3, 2, 1, 0], k=4) - 1.0) < 1e-9


def test_ndcg_reversed_less_than_one():
    assert ndcg_at_k([0, 1, 2, 3], k=4) < 1.0


def test_ndcg_zero_when_all_zero():
    assert ndcg_at_k([0, 0, 0], k=3) == 0.0


def test_ranker_beats_retrieval_ndcg():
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
    ranker = train_ranker(ds, n_random=20, seed=0)
    res = two_stage_ndcg(
        model, ranker, ds, index, n_candidates=50, k=10, device=torch.device("cpu")
    )
    assert res["ranked"] > res["retrieval"]
