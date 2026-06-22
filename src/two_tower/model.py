"""The two towers: independent encoders into a shared embedding space."""

import torch
import torch.nn.functional as F
from torch import nn

from two_tower.data import Vocab


class UserTower(nn.Module):
    def __init__(self, vocab: Vocab, embed_dim: int = 16, out_dim: int = 32):
        super().__init__()
        self.id_emb = nn.Embedding(vocab.n_users, embed_dim)
        self.city_emb = nn.Embedding(vocab.n_cities, embed_dim)
        self.genre_emb = nn.Embedding(vocab.n_genres, embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(3 * embed_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, feats: dict) -> torch.Tensor:
        x = torch.cat(
            [
                self.id_emb(feats["user_id"]),
                self.city_emb(feats["city"]),
                self.genre_emb(feats["genre"]),
            ],
            dim=-1,
        )
        return F.normalize(self.mlp(x), dim=-1)


class EventTower(nn.Module):
    def __init__(self, vocab: Vocab, embed_dim: int = 16, out_dim: int = 32):
        super().__init__()
        self.id_emb = nn.Embedding(vocab.n_events, embed_dim)
        self.category_emb = nn.Embedding(vocab.n_genres, embed_dim)
        self.city_emb = nn.Embedding(vocab.n_cities, embed_dim)
        self.price_emb = nn.Embedding(vocab.n_price_buckets, embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(4 * embed_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, feats: dict) -> torch.Tensor:
        x = torch.cat(
            [
                self.id_emb(feats["event_id"]),
                self.category_emb(feats["category"]),
                self.city_emb(feats["city"]),
                self.price_emb(feats["price"]),
            ],
            dim=-1,
        )
        return F.normalize(self.mlp(x), dim=-1)


class TwoTowerModel(nn.Module):
    def __init__(self, vocab: Vocab, embed_dim: int = 16, out_dim: int = 32):
        super().__init__()
        self.user_tower = UserTower(vocab, embed_dim, out_dim)
        self.event_tower = EventTower(vocab, embed_dim, out_dim)

    def encode_user(self, feats: dict) -> torch.Tensor:
        return self.user_tower(feats)

    def encode_event(self, feats: dict) -> torch.Tensor:
        return self.event_tower(feats)
