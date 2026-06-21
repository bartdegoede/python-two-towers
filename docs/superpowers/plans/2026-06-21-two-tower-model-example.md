# Two-Tower Model Example Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a small, runnable, well-narrated Python example that teaches the two-tower retrieval pattern end to end on synthetic events/tickets data.

**Architecture:** Two independent PyTorch encoders (user tower, event tower) map features into a shared L2-normalized embedding space. Training uses in-batch negatives with a sampled-softmax loss over the dot-product similarity matrix. Serving precomputes all event embeddings into a numpy matrix, then does brute-force cosine top-k retrieval for a query user.

**Tech Stack:** Python ≥3.11, `uv` for packaging, PyTorch, NumPy, pytest.

## Global Constraints

- Package/dependency management via `uv` with `pyproject.toml`; run everything through `uv run`.
- Runtime deps limited to `torch` and `numpy`; dev dep `pytest` only. No FAISS, no real datasets.
- `src/two_tower/` package layout; tests in `tests/`.
- Models stay tiny (embed_dim ≈ 16, out_dim ≈ 32, ≤2-layer MLP). Target: trains in seconds on CPU on an M4 Pro / 48GB Mac. `mps` device support is wired in but optional.
- All randomness seeded for reproducible tests.
- TDD: write the failing test first, watch it fail, implement minimally, watch it pass, commit.

---

### Task 1: Project scaffold + synthetic data

**Files:**
- Create: `pyproject.toml`
- Create: `src/two_tower/__init__.py`
- Create: `src/two_tower/data.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Consumes: nothing (first task).
- Produces:
  - `Vocab` dataclass with int fields: `n_users, n_cities, n_genres, n_price_buckets, n_events`.
  - `Dataset` dataclass with fields: `vocab: Vocab`, `user_city: np.ndarray (n_users,)`, `user_fav_genre: np.ndarray (n_users,)`, `event_category: np.ndarray (n_events,)`, `event_city: np.ndarray (n_events,)`, `event_price: np.ndarray (n_events,)`, `train_pairs: np.ndarray (N_train,2)`, `test_pairs: np.ndarray (N_test,2)`, `user_seen: dict[int, set[int]]`. Each `*_pairs` row is `[user_id, event_id]`.
  - `generate_data(n_users=200, n_events=500, interactions_per_user=20, test_frac=0.2, seed=0) -> Dataset`.
  - `user_features(ds: Dataset, user_ids: np.ndarray) -> dict[str, np.ndarray]` with keys `user_id, city, genre`.
  - `event_features(ds: Dataset, event_ids: np.ndarray) -> dict[str, np.ndarray]` with keys `event_id, category, city, price`.

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[project]
name = "two-tower"
version = "0.1.0"
description = "A small two-tower retrieval example for learning."
requires-python = ">=3.11"
dependencies = ["torch", "numpy"]

[dependency-groups]
dev = ["pytest"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/two_tower"]
```

- [ ] **Step 2: Create the package marker**

Create `src/two_tower/__init__.py` with a single line:

```python
"""Two-tower retrieval example for learning."""
```

- [ ] **Step 3: Sync the environment**

Run: `uv sync`
Expected: creates `.venv`, installs torch + numpy + pytest, installs `two_tower` editable. Ends with a summary of installed packages (no error).

- [ ] **Step 4: Write the failing test**

Create `tests/test_data.py`:

```python
import numpy as np
from two_tower.data import generate_data, user_features, event_features


def test_shapes_and_ranges():
    ds = generate_data(n_users=50, n_events=120, interactions_per_user=10, seed=0)
    assert ds.user_city.shape == (50,)
    assert ds.user_fav_genre.shape == (50,)
    assert ds.event_category.shape == (120,)
    assert ds.event_city.shape == (120,)
    assert ds.event_price.shape == (120,)
    assert ds.train_pairs.shape[1] == 2
    assert ds.test_pairs.shape[1] == 2
    assert ds.user_city.max() < ds.vocab.n_cities
    assert ds.event_category.max() < ds.vocab.n_genres
    assert ds.event_price.max() < ds.vocab.n_price_buckets
    assert ds.train_pairs[:, 0].max() < ds.vocab.n_users
    assert ds.train_pairs[:, 1].max() < ds.vocab.n_events


def test_interactions_reflect_taste():
    # Users should interact with same-genre events far more than chance.
    ds = generate_data(seed=0)
    u = ds.train_pairs[:, 0]
    e = ds.train_pairs[:, 1]
    match_rate = (ds.event_category[e] == ds.user_fav_genre[u]).mean()
    base_rate = 1.0 / ds.vocab.n_genres
    assert match_rate > 2 * base_rate


def test_train_test_disjoint_per_user():
    ds = generate_data(n_users=50, n_events=120, interactions_per_user=10, seed=1)
    train_set = {(int(u), int(e)) for u, e in ds.train_pairs}
    test_set = {(int(u), int(e)) for u, e in ds.test_pairs}
    assert train_set.isdisjoint(test_set)
    # user_seen holds exactly the train events per user
    for u, e in ds.train_pairs:
        assert int(e) in ds.user_seen[int(u)]


def test_feature_helpers():
    ds = generate_data(n_users=50, n_events=120, seed=0)
    uf = user_features(ds, np.array([0, 1, 2]))
    assert set(uf.keys()) == {"user_id", "city", "genre"}
    assert uf["user_id"].tolist() == [0, 1, 2]
    ef = event_features(ds, np.array([5, 6]))
    assert set(ef.keys()) == {"event_id", "category", "city", "price"}
    assert ef["event_id"].tolist() == [5, 6]
```

- [ ] **Step 5: Run test to verify it fails**

Run: `uv run pytest tests/test_data.py -v`
Expected: FAIL — `ModuleNotFoundError` / `ImportError` (no `generate_data`).

- [ ] **Step 6: Implement `data.py`**

Create `src/two_tower/data.py`:

```python
"""Synthetic events/tickets dataset with a latent taste structure.

Each user has a hidden favourite genre and home city. Interactions are sampled
so that same-genre and same-city events are far more likely — giving the model
a real signal to learn.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Vocab:
    n_users: int
    n_cities: int
    n_genres: int
    n_price_buckets: int
    n_events: int


@dataclass
class Dataset:
    vocab: Vocab
    user_city: np.ndarray
    user_fav_genre: np.ndarray
    event_category: np.ndarray
    event_city: np.ndarray
    event_price: np.ndarray
    train_pairs: np.ndarray
    test_pairs: np.ndarray
    user_seen: dict


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def generate_data(
    n_users: int = 200,
    n_events: int = 500,
    interactions_per_user: int = 20,
    test_frac: float = 0.2,
    seed: int = 0,
) -> Dataset:
    rng = np.random.default_rng(seed)
    n_cities, n_genres, n_price = 10, 8, 4

    user_city = rng.integers(0, n_cities, n_users)
    user_fav_genre = rng.integers(0, n_genres, n_users)
    event_category = rng.integers(0, n_genres, n_events)
    event_city = rng.integers(0, n_cities, n_events)
    event_price = rng.integers(0, n_price, n_events)

    train_list, test_list, user_seen = [], [], {}
    k = min(interactions_per_user, n_events)
    for u in range(n_users):
        genre_match = (event_category == user_fav_genre[u]).astype(float)
        city_match = (event_city == user_city[u]).astype(float)
        logits = 3.0 * genre_match + 1.5 * city_match + rng.normal(0, 0.5, n_events)
        probs = _softmax(logits)
        chosen = rng.choice(n_events, size=k, replace=False, p=probs)
        n_test = int(len(chosen) * test_frac)
        test_events = chosen[:n_test]
        train_events = chosen[n_test:]
        train_list.extend((u, int(e)) for e in train_events)
        test_list.extend((u, int(e)) for e in test_events)
        user_seen[u] = {int(e) for e in train_events}

    vocab = Vocab(n_users, n_cities, n_genres, n_price, n_events)
    return Dataset(
        vocab=vocab,
        user_city=user_city,
        user_fav_genre=user_fav_genre,
        event_category=event_category,
        event_city=event_city,
        event_price=event_price,
        train_pairs=np.array(train_list, dtype=np.int64),
        test_pairs=np.array(test_list, dtype=np.int64),
        user_seen=user_seen,
    )


def user_features(ds: Dataset, user_ids: np.ndarray) -> dict:
    user_ids = np.asarray(user_ids)
    return {
        "user_id": user_ids,
        "city": ds.user_city[user_ids],
        "genre": ds.user_fav_genre[user_ids],
    }


def event_features(ds: Dataset, event_ids: np.ndarray) -> dict:
    event_ids = np.asarray(event_ids)
    return {
        "event_id": event_ids,
        "category": ds.event_category[event_ids],
        "city": ds.event_city[event_ids],
        "price": ds.event_price[event_ids],
    }
```

- [ ] **Step 7: Run tests to verify they pass**

Run: `uv run pytest tests/test_data.py -v`
Expected: PASS (4 tests).

- [ ] **Step 8: Commit**

```bash
git add pyproject.toml uv.lock src/two_tower/__init__.py src/two_tower/data.py tests/test_data.py
git commit -m "feat: project scaffold and synthetic events dataset"
```

---

### Task 2: The two towers

**Files:**
- Create: `src/two_tower/model.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Consumes: `Vocab` from `two_tower.data`.
- Produces:
  - `UserTower(vocab: Vocab, embed_dim=16, out_dim=32)`; `forward(feats: dict[str, torch.Tensor]) -> torch.Tensor` shape `(B, out_dim)`, L2-normalized. `feats` keys: `user_id, city, genre`.
  - `EventTower(vocab: Vocab, embed_dim=16, out_dim=32)`; `forward(feats) -> (B, out_dim)` L2-normalized. `feats` keys: `event_id, category, city, price`.
  - `TwoTowerModel(vocab, embed_dim=16, out_dim=32)` with attributes `.user_tower`, `.event_tower` and methods `encode_user(feats) -> (B, out_dim)`, `encode_event(feats) -> (B, out_dim)`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_model.py`:

```python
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
        {"user_id": torch.tensor([0]), "city": torch.tensor([1]), "genre": torch.tensor([2])}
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_model.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'two_tower.model'`.

- [ ] **Step 3: Implement `model.py`**

Create `src/two_tower/model.py`:

```python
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
            [self.id_emb(feats["user_id"]), self.city_emb(feats["city"]), self.genre_emb(feats["genre"])],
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_model.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add src/two_tower/model.py tests/test_model.py
git commit -m "feat: user and event towers"
```

---

### Task 3: Training with in-batch negatives

**Files:**
- Create: `src/two_tower/train.py`
- Test: `tests/test_train.py`

**Interfaces:**
- Consumes: `Dataset`, `user_features`, `event_features` from `two_tower.data`; `TwoTowerModel` from `two_tower.model`.
- Produces:
  - `in_batch_softmax_loss(user_vecs: torch.Tensor, event_vecs: torch.Tensor, temperature: float = 0.05) -> torch.Tensor` (scalar). Treats row `i` of each as a positive pair; all other events in the batch are negatives.
  - `get_device() -> torch.device` (returns `mps` if available, else `cpu`).
  - `make_batch_tensors(ds, user_ids, event_ids, device) -> tuple[dict, dict]` — feature dicts as device tensors for the user and event towers.
  - `train(model, ds, epochs=15, batch_size=256, lr=1e-2, temperature=0.05, device=None, seed=0) -> list[float]` returns per-epoch mean loss.

- [ ] **Step 1: Write the failing test**

Create `tests/test_train.py`:

```python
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
    history = train(model, ds, epochs=12, batch_size=128, lr=1e-2, device=torch.device("cpu"), seed=0)
    assert len(history) == 12
    assert history[-1] < history[0]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_train.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'two_tower.train'`.

- [ ] **Step 3: Implement `train.py`**

Create `src/two_tower/train.py`:

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_train.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add src/two_tower/train.py tests/test_train.py
git commit -m "feat: in-batch-negative training loop"
```

---

### Task 4: Retrieval (build index + top-k)

**Files:**
- Create: `src/two_tower/retrieve.py`
- Test: `tests/test_retrieve.py`

**Interfaces:**
- Consumes: `Dataset`, `event_features` from `two_tower.data`; `TwoTowerModel` from `two_tower.model`; `make_batch_tensors`/`get_device` from `two_tower.train`.
- Produces:
  - `build_index(model, ds, device=None) -> np.ndarray` shape `(n_events, out_dim)`, L2-normalized event embeddings.
  - `recommend(model, ds, index, user_id: int, k: int = 10, device=None, exclude_seen: bool = True) -> list[int]` — top-k event ids by cosine similarity, optionally excluding the user's train-seen events.

- [ ] **Step 1: Write the failing test**

Create `tests/test_retrieve.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_retrieve.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'two_tower.retrieve'`.

- [ ] **Step 3: Implement `retrieve.py`**

Create `src/two_tower/retrieve.py`:

```python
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
def build_index(model: TwoTowerModel, ds: Dataset, device: torch.device = None) -> np.ndarray:
    device = device or get_device()
    model.to(device)
    model.eval()
    ef = event_features(ds, np.arange(ds.vocab.n_events))
    feats = {k: torch.as_tensor(v, dtype=torch.long, device=device) for k, v in ef.items()}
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
    feats = {key: torch.as_tensor(v, dtype=torch.long, device=device) for key, v in uf.items()}
    query = model.encode_user(feats).cpu().numpy()[0]  # (out_dim,)
    scores = index @ query  # (n_events,)
    if exclude_seen:
        for e in ds.user_seen.get(user_id, set()):
            scores[e] = -np.inf
    top = np.argsort(-scores)[:k]
    return [int(e) for e in top]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_retrieve.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add src/two_tower/retrieve.py tests/test_retrieve.py
git commit -m "feat: event index and top-k retrieval"
```

---

### Task 5: Evaluation (Recall@K)

**Files:**
- Create: `src/two_tower/evaluate.py`
- Test: `tests/test_evaluate.py`

**Interfaces:**
- Consumes: `Dataset` from `two_tower.data`; `TwoTowerModel` from `two_tower.model`; `recommend` from `two_tower.retrieve`; `train` from `two_tower.train`.
- Produces:
  - `recall_at_k(model, ds, index, k=10, device=None) -> float` — fraction of held-out `(user, event)` test pairs whose event appears in the user's top-k recommendations (train-seen excluded).
  - `random_recall_at_k(ds, k=10) -> float` — analytical baseline `k / n_events`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_evaluate.py`:

```python
import torch

from two_tower.data import generate_data
from two_tower.model import TwoTowerModel
from two_tower.retrieve import build_index
from two_tower.evaluate import random_recall_at_k, recall_at_k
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
    train(model, ds, epochs=20, batch_size=128, lr=1e-2, device=torch.device("cpu"), seed=0)
    index = build_index(model, ds, device=torch.device("cpu"))
    r = recall_at_k(model, ds, index, k=20, device=torch.device("cpu"))
    assert r > 3 * random_recall_at_k(ds, k=20)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_evaluate.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'two_tower.evaluate'`.

- [ ] **Step 3: Implement `evaluate.py`**

Create `src/two_tower/evaluate.py`:

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_evaluate.py -v`
Expected: PASS (3 tests). Note: `test_trained_beats_random` trains a model and may take a few seconds.

- [ ] **Step 5: Commit**

```bash
git add src/two_tower/evaluate.py tests/test_evaluate.py
git commit -m "feat: recall@k evaluation"
```

---

### Task 6: End-to-end runner + README walkthrough

**Files:**
- Create: `scripts/run.py`
- Create: `README.md`

**Interfaces:**
- Consumes: everything from `two_tower.*`.
- Produces: a runnable demo (`uv run scripts/run.py`) and the learning narrative. No new importable API.

- [ ] **Step 1: Implement `scripts/run.py`**

Create `scripts/run.py`:

```python
"""End-to-end demo: generate -> train -> evaluate -> show recommendations.

Run with:  uv run scripts/run.py
"""
import torch

from two_tower.data import generate_data
from two_tower.evaluate import random_recall_at_k, recall_at_k
from two_tower.model import TwoTowerModel
from two_tower.retrieve import build_index, recommend
from two_tower.train import get_device, train

GENRES = ["pop", "rock", "jazz", "classical", "hiphop", "country", "edm", "metal"]


def describe_event(ds, e):
    return f"event #{e:3d} [{GENRES[ds.event_category[e]]:>9}] city={ds.event_city[e]} price={ds.event_price[e]}"


def main():
    device = get_device()
    print(f"Device: {device}\n")

    ds = generate_data(seed=0)
    print(f"Users: {ds.vocab.n_users}  Events: {ds.vocab.n_events}  "
          f"Train pairs: {len(ds.train_pairs)}  Test pairs: {len(ds.test_pairs)}\n")

    model = TwoTowerModel(ds.vocab)
    print("Training...")
    history = train(model, ds, device=device, seed=0)
    print(f"  loss: {history[0]:.3f} -> {history[-1]:.3f}\n")

    index = build_index(model, ds, device=device)
    k = 20
    r = recall_at_k(model, ds, index, k=k, device=device)
    print(f"Recall@{k}: {r:.3f}  (random baseline: {random_recall_at_k(ds, k):.3f})\n")

    for user_id in [0, 1, 2]:
        fav = GENRES[ds.user_fav_genre[user_id]]
        print(f"User {user_id} (fav genre: {fav}, city: {ds.user_city[user_id]}) -> top 5:")
        for e in recommend(model, ds, index, user_id, k=5, device=device):
            print(f"    {describe_event(ds, e)}")
        print()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the demo end to end**

Run: `uv run scripts/run.py`
Expected: prints device, dataset sizes, a decreasing loss, `Recall@20` clearly above the random baseline, and per-user top-5 recommendations that mostly match each user's favourite genre.

- [ ] **Step 3: Write `README.md`**

Create `README.md`:

````markdown
# Two-Tower Model — A Worked Example

A small, runnable example for understanding how **two-tower models** power retrieval
in search and recommendation systems. Built on synthetic events/tickets data.

## The idea in one picture

```
                 USER TOWER                          EVENT TOWER
  user_id, city, fav_genre              event_id, category, city, price
            │                                           │
       embeddings + MLP                           embeddings + MLP
            │                                           │
       user_vector  ────►  dot product  ◄────    event_vector   (shared, L2-normalized)
                              │
                       similarity score
```

Two **independent** encoders map users and events into the *same* vector space, where a
dot product measures relevance. They never interact at inference time — and that is the
whole point.

## Why two towers?

Because the towers are independent, you can **precompute every event embedding once** into
an index. At request time you only encode the *user*, then find nearest events with a cheap
dot product. That decoupling is what lets retrieval scale to huge catalogs.

This is the **retrieval** (candidate generation) stage of a recsys. A heavier **ranking**
model usually re-scores the top few hundred candidates afterward — out of scope here, but
this is where it would slot in.

## In-batch negatives (the training trick)

We only have *positive* pairs (a user interacted with an event). Where do negatives come
from? From the batch itself: for a batch of B `(user, positive_event)` pairs we compute a
B×B similarity matrix. For row `i`, column `i` is the true positive and every other column
is a negative. A cross-entropy over each row trains user and event vectors to align only
with their true match. One batch → many cheap, informative negatives.

## Layout

| File | Responsibility |
|------|----------------|
| `src/two_tower/data.py` | Synthetic users/events/interactions with a latent taste structure |
| `src/two_tower/model.py` | `UserTower`, `EventTower`, `TwoTowerModel` |
| `src/two_tower/train.py` | In-batch-negative training loop |
| `src/two_tower/retrieve.py` | Build the event index, top-k cosine retrieval |
| `src/two_tower/evaluate.py` | Recall@K vs. a random baseline |
| `scripts/run.py` | End-to-end demo |

## Run it

```bash
uv sync
uv run scripts/run.py     # generate -> train -> evaluate -> recommend
uv run pytest             # the test suite
```

Models are intentionally tiny and train in seconds on CPU. Apple-Silicon `mps` is used
automatically when available (see `get_device` in `train.py`).

## Where to go next

- Swap brute-force numpy retrieval for an ANN index (e.g. FAISS) as the catalog grows.
- Add a ranking stage over the retrieved candidates.
- Replace synthetic data with a real dataset (e.g. MovieLens).
- Try harder negatives, larger embeddings, or feature crosses.
````

- [ ] **Step 4: Run the full test suite**

Run: `uv run pytest -v`
Expected: PASS — all tests across the five test files green.

- [ ] **Step 5: Commit**

```bash
git add scripts/run.py README.md
git commit -m "feat: end-to-end runner and README walkthrough"
```

---

## Self-Review Notes

- **Spec coverage:** both towers (Task 2), shared L2-normalized space (Tasks 2, 4), in-batch negatives (Task 3), precompute-index-then-retrieve serving (Task 4), Recall@K (Task 5), synthetic events with latent taste (Task 1), `uv` setup (Task 1), README narrative incl. retrieval-vs-ranking + "where to go next" (Task 6), optional `mps` (Task 3). All covered.
- **Placeholder scan:** none — every code step has complete code.
- **Type consistency:** feature-dict keys (`user_id/city/genre`, `event_id/category/city/price`), `out_dim=32`, `(B, out_dim)` shapes, and function signatures match across `data`/`model`/`train`/`retrieve`/`evaluate`/`run`.
