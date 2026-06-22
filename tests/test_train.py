import torch

from two_tower.data import generate_data
from two_tower.model import TwoTowerModel
from two_tower.train import get_device, in_batch_softmax_loss, train


def test_loss_lower_when_aligned():
    torch.manual_seed(0)
    # Distinct, matched rows -> diagonal dominates -> low loss.
    aligned = torch.eye(8)
    loss_aligned = in_batch_softmax_loss(aligned, aligned, temperature=0.1)
    # Random vectors -> no diagonal signal -> higher loss.
    u = torch.randn(8, 8)
    e = torch.randn(8, 8)
    loss_random = in_batch_softmax_loss(u, e, temperature=0.1)
    assert loss_aligned < loss_random


def test_get_device_returns_device():
    dev = get_device()
    assert isinstance(dev, torch.device)
    assert dev.type in {"cpu", "mps", "cuda"}


def test_training_reduces_loss():
    ds = generate_data(n_users=100, n_events=200, interactions_per_user=15, seed=0)
    model = TwoTowerModel(ds.vocab)
    history = train(
        model,
        ds,
        epochs=12,
        batch_size=128,
        lr=1e-2,
        device=torch.device("cpu"),
        seed=0,
    )
    assert len(history) == 12
    assert history[-1] < history[0]
