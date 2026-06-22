import torch

from two_tower.data import Vocab
from two_tower.model import EventTower, TwoTowerModel, UserTower


def _vocab():
    return Vocab(n_users=50, n_cities=10, n_genres=8, n_price_buckets=4, n_events=120)


def test_user_tower_output_shape_and_norm():
    tower = UserTower(_vocab(), embed_dim=16, out_dim=32)
    feats = {
        "user_id": torch.tensor([0, 1, 2]),
        "city": torch.tensor([0, 3, 9]),
        "genre": torch.tensor([1, 2, 7]),
    }
    out = tower(feats)
    assert out.shape == (3, 32)
    norms = out.norm(dim=-1)
    assert torch.allclose(norms, torch.ones(3), atol=1e-5)


def test_event_tower_output_shape_and_norm():
    tower = EventTower(_vocab(), embed_dim=16, out_dim=32)
    feats = {
        "event_id": torch.tensor([0, 5]),
        "category": torch.tensor([1, 2]),
        "city": torch.tensor([3, 4]),
        "price": torch.tensor([0, 3]),
    }
    out = tower(feats)
    assert out.shape == (2, 32)
    assert torch.allclose(out.norm(dim=-1), torch.ones(2), atol=1e-5)


def test_two_tower_encode_methods():
    model = TwoTowerModel(_vocab(), embed_dim=16, out_dim=32)
    u = model.encode_user(
        {
            "user_id": torch.tensor([0]),
            "city": torch.tensor([1]),
            "genre": torch.tensor([2]),
        }
    )
    e = model.encode_event(
        {
            "event_id": torch.tensor([0]),
            "category": torch.tensor([1]),
            "city": torch.tensor([1]),
            "price": torch.tensor([0]),
        }
    )
    assert u.shape == (1, 32)
    assert e.shape == (1, 32)
