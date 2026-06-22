# Ranking Phase Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a LightGBM learning-to-rank second stage that re-orders the two-tower's retrieved candidates using a price-match cross-effect the towers are blind to, and show it beats retrieval ordering on NDCG.

**Architecture:** A new graded-relevance ground-truth function and a hidden `user_price_pref` data field drive an `LGBMRanker` (LambdaRank) trained on content + cross features. A two-stage evaluation retrieves top-N candidates, then compares NDCG@k of retrieval-order vs. ranker-order against graded relevance.

**Tech Stack:** Python ≥3.11, `uv`, PyTorch (existing), NumPy, LightGBM (new), pytest, ruff.

## Global Constraints

- Package/dependency management via `uv`; run everything through `uv run`.
- New runtime dep: `lightgbm`. Existing deps `torch`, `numpy`. Dev deps `pytest`, `ruff`.
- `src/two_tower/` package layout; tests in `tests/`.
- Models stay tiny; everything trains in seconds on CPU (M4 Pro / 48GB). Optional `mps` for towers.
- All randomness seeded for reproducible tests.
- Retrieval interactions and the user tower stay unchanged — the user tower must remain blind to price.
- `relevance_grade` is the single source of truth for the label (its own module).
- Lint clean: `uv run ruff check .` and `uv run ruff format --check .` must pass before each commit.
- TDD: failing test first, watch it fail, implement minimally, watch it pass, commit.

---

### Task 1: Price preference + graded relevance

**Files:**
- Modify: `src/two_tower/data.py`
- Create: `src/two_tower/relevance.py`
- Test: `tests/test_data.py` (add one test)
- Test: `tests/test_relevance.py`

**Interfaces:**
- Consumes: `Dataset`, `Vocab`, `generate_data` from `two_tower.data`.
- Produces:
  - `Dataset.user_price_pref: np.ndarray (n_users,)` — int values in `[0, n_price_buckets)`.
  - `relevance_grade(ds: Dataset, user_ids, event_ids) -> np.ndarray` — integer grades `0..4`,
    same length as inputs. Formula:
    `0.25*genre_match + 0.25*city_match + 0.5*price_closeness`, scaled by 4 and rounded;
    `price_closeness = 1 - |event_price - user_price_pref| / (n_price_buckets - 1)`.

- [ ] **Step 1: Add the failing data field test**

Add to `tests/test_data.py`:

```python
def test_user_price_pref_field():
    ds = generate_data(n_users=50, n_events=120, seed=0)
    assert ds.user_price_pref.shape == (50,)
    assert ds.user_price_pref.min() >= 0
    assert ds.user_price_pref.max() < ds.vocab.n_price_buckets
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_data.py::test_user_price_pref_field -v`
Expected: FAIL — `AttributeError: 'Dataset' object has no attribute 'user_price_pref'`.

- [ ] **Step 3: Add the field to `data.py`**

In `src/two_tower/data.py`, add the field to the `Dataset` dataclass (right after `user_fav_genre`):

```python
@dataclass
class Dataset:
    vocab: Vocab
    user_city: np.ndarray
    user_fav_genre: np.ndarray
    user_price_pref: np.ndarray
    event_category: np.ndarray
    event_city: np.ndarray
    event_price: np.ndarray
    train_pairs: np.ndarray
    test_pairs: np.ndarray
    user_seen: dict
```

In `generate_data`, generate the values (right after the `user_fav_genre = ...` line):

```python
    user_fav_genre = rng.integers(0, n_genres, n_users)
    user_price_pref = rng.integers(0, n_price, n_users)
```

And pass it into the `Dataset(...)` constructor (right after `user_fav_genre=user_fav_genre,`):

```python
        user_city=user_city,
        user_fav_genre=user_fav_genre,
        user_price_pref=user_price_pref,
        event_category=event_category,
```

- [ ] **Step 4: Run the data test to verify it passes**

Run: `uv run pytest tests/test_data.py -v`
Expected: PASS (5 tests — the 4 existing plus the new one).

- [ ] **Step 5: Write the failing relevance test**

Create `tests/test_relevance.py`:

```python
import numpy as np

from two_tower.data import generate_data
from two_tower.relevance import relevance_grade


def test_grade_shape_and_range():
    ds = generate_data(n_users=50, n_events=120, seed=0)
    g = relevance_grade(ds, np.array([0, 1, 2]), np.array([3, 4, 5]))
    assert g.shape == (3,)
    assert g.min() >= 0
    assert g.max() <= 4


def test_perfect_match_is_max_grade():
    ds = generate_data(n_users=50, n_events=120, seed=0)
    ds.event_category[0] = ds.user_fav_genre[0]
    ds.event_city[0] = ds.user_city[0]
    ds.event_price[0] = ds.user_price_pref[0]
    g = relevance_grade(ds, np.array([0]), np.array([0]))
    assert g[0] == 4


def test_price_mismatch_lowers_grade():
    ds = generate_data(n_users=50, n_events=120, seed=0)
    # Same genre and city; vary only price distance.
    ds.event_category[0] = ds.user_fav_genre[0]
    ds.event_city[0] = ds.user_city[0]
    ds.user_price_pref[0] = 0
    ds.event_price[0] = ds.vocab.n_price_buckets - 1  # farthest
    g_far = relevance_grade(ds, np.array([0]), np.array([0]))
    ds.event_price[0] = 0  # exact
    g_near = relevance_grade(ds, np.array([0]), np.array([0]))
    assert g_near[0] > g_far[0]
```

- [ ] **Step 6: Run it to verify it fails**

Run: `uv run pytest tests/test_relevance.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'two_tower.relevance'`.

- [ ] **Step 7: Implement `relevance.py`**

Create `src/two_tower/relevance.py`:

```python
"""Graded relevance ground truth — the label the ranker learns and NDCG scores.

Stands in for observed graded engagement (like a rating). Crucially it depends on a
price-match cross-effect that the two-tower retrieval stage cannot see, since the user
tower has no price-preference feature.
"""

import numpy as np

from two_tower.data import Dataset


def relevance_grade(ds: Dataset, user_ids, event_ids) -> np.ndarray:
    user_ids = np.asarray(user_ids)
    event_ids = np.asarray(event_ids)
    genre_match = (ds.event_category[event_ids] == ds.user_fav_genre[user_ids]).astype(float)
    city_match = (ds.event_city[event_ids] == ds.user_city[user_ids]).astype(float)
    n_price = ds.vocab.n_price_buckets
    price_closeness = 1.0 - np.abs(
        ds.event_price[event_ids] - ds.user_price_pref[user_ids]
    ) / (n_price - 1)
    rel_cont = 0.25 * genre_match + 0.25 * city_match + 0.5 * price_closeness
    return np.round(rel_cont * 4).astype(int)
```

- [ ] **Step 8: Run tests + lint to verify they pass**

Run: `uv run pytest tests/test_relevance.py tests/test_data.py -v && uv run ruff check . && uv run ruff format --check .`
Expected: PASS (3 relevance + 5 data tests); ruff clean. If `ruff format --check` reports a file, run `uv run ruff format .` and re-check.

- [ ] **Step 9: Commit**

```bash
git add src/two_tower/data.py src/two_tower/relevance.py tests/test_data.py tests/test_relevance.py
git commit -m "feat: user price preference and graded relevance"
```

---

### Task 2: LightGBM ranker

**Files:**
- Modify: `pyproject.toml` (add `lightgbm`)
- Create: `src/two_tower/rank.py`
- Test: `tests/test_rank.py`

**Interfaces:**
- Consumes: `Dataset`, `generate_data` from `two_tower.data`; `relevance_grade` from `two_tower.relevance`.
- Produces:
  - `ranker_features(ds, user_ids, event_ids) -> np.ndarray` shape `(n, 9)`, dtype float. Columns:
    `user_city, user_fav_genre, user_price_pref, event_category, event_city, event_price,
    genre_match, city_match, price_closeness`.
  - `build_ranker_dataset(ds, split="train", n_random=20, seed=0) -> tuple[np.ndarray, np.ndarray, list[int]]`
    returns `(X, y, group)`; `sum(group) == len(X) == len(y)`; one group per user that has
    interactions in `split`; training-split labels get mild Gaussian noise (clipped 0..4).
  - `train_ranker(ds, n_random=20, seed=0, **lgbm_params) -> LGBMRanker`.
  - `rank_candidates(ranker, ds, user_id, candidate_event_ids) -> list[int]` — candidate ids
    ordered by descending predicted score (a permutation of the input).

- [ ] **Step 1: Add the dependency**

Run: `uv add lightgbm`
Expected: updates `pyproject.toml` `dependencies` and `uv.lock`, installs lightgbm (arm64 wheel).

- [ ] **Step 2: Write the failing test**

Create `tests/test_rank.py`:

```python
from two_tower.data import generate_data
from two_tower.rank import (
    build_ranker_dataset,
    rank_candidates,
    ranker_features,
    train_ranker,
)


def test_ranker_features_shape():
    ds = generate_data(n_users=30, n_events=80, seed=0)
    X = ranker_features(ds, [0, 0, 1], [2, 3, 4])
    assert X.shape == (3, 9)


def test_build_ranker_dataset_groups():
    ds = generate_data(n_users=30, n_events=80, interactions_per_user=10, seed=0)
    X, y, group = build_ranker_dataset(ds, split="train", n_random=5, seed=0)
    assert X.shape[1] == 9
    assert X.shape[0] == len(y) == sum(group)
    assert all(g > 0 for g in group)


def test_rank_candidates_is_permutation():
    ds = generate_data(n_users=30, n_events=80, seed=0)
    ranker = train_ranker(ds, n_random=10, seed=0)
    cands = [1, 2, 3, 4, 5]
    ranked = rank_candidates(ranker, ds, 0, cands)
    assert sorted(ranked) == sorted(cands)
```

- [ ] **Step 3: Run it to verify it fails**

Run: `uv run pytest tests/test_rank.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'two_tower.rank'`.

- [ ] **Step 4: Implement `rank.py`**

Create `src/two_tower/rank.py`:

```python
"""LightGBM learning-to-rank stage (LambdaRank, optimizes NDCG).

Unlike the dot-product towers, a GBDT sees user and item features together and splits on
their interactions natively — so it can exploit the price-match cross-effect the towers miss.
Trains on content + cross features (no ids), grouped by user (one LambdaRank query per user).
"""

from collections import defaultdict

import numpy as np
from lightgbm import LGBMRanker

from two_tower.data import Dataset
from two_tower.relevance import relevance_grade


def ranker_features(ds: Dataset, user_ids, event_ids) -> np.ndarray:
    user_ids = np.asarray(user_ids)
    event_ids = np.asarray(event_ids)
    genre_match = (ds.event_category[event_ids] == ds.user_fav_genre[user_ids]).astype(float)
    city_match = (ds.event_city[event_ids] == ds.user_city[user_ids]).astype(float)
    n_price = ds.vocab.n_price_buckets
    price_closeness = 1.0 - np.abs(
        ds.event_price[event_ids] - ds.user_price_pref[user_ids]
    ) / (n_price - 1)
    return np.column_stack(
        [
            ds.user_city[user_ids],
            ds.user_fav_genre[user_ids],
            ds.user_price_pref[user_ids],
            ds.event_category[event_ids],
            ds.event_city[event_ids],
            ds.event_price[event_ids],
            genre_match,
            city_match,
            price_closeness,
        ]
    ).astype(float)


def build_ranker_dataset(ds: Dataset, split: str = "train", n_random: int = 20, seed: int = 0):
    rng = np.random.default_rng(seed)
    pairs = ds.train_pairs if split == "train" else ds.test_pairs
    by_user = defaultdict(list)
    for u, e in pairs:
        by_user[int(u)].append(int(e))

    x_blocks, y_blocks, group = [], [], []
    for u in sorted(by_user):
        cands = by_user[u] + rng.integers(0, ds.vocab.n_events, n_random).tolist()
        uids = np.full(len(cands), u)
        eids = np.array(cands)
        x_blocks.append(ranker_features(ds, uids, eids))
        grades = relevance_grade(ds, uids, eids).astype(float)
        if split == "train":
            grades = np.clip(np.round(grades + rng.normal(0, 0.3, len(grades))), 0, 4)
        y_blocks.append(grades)
        group.append(len(cands))

    x = np.vstack(x_blocks)
    y = np.concatenate(y_blocks).astype(int)
    return x, y, group


def train_ranker(ds: Dataset, n_random: int = 20, seed: int = 0, **lgbm_params) -> LGBMRanker:
    x, y, group = build_ranker_dataset(ds, split="train", n_random=n_random, seed=seed)
    params = {
        "objective": "lambdarank",
        "n_estimators": 200,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "min_child_samples": 5,
        "verbose": -1,
        "random_state": seed,
    }
    params.update(lgbm_params)
    ranker = LGBMRanker(**params)
    ranker.fit(x, y, group=group)
    return ranker


def rank_candidates(ranker: LGBMRanker, ds: Dataset, user_id: int, candidate_event_ids) -> list:
    eids = np.asarray(candidate_event_ids)
    uids = np.full(len(eids), user_id)
    scores = ranker.predict(ranker_features(ds, uids, eids))
    order = np.argsort(-scores)
    return [int(eids[i]) for i in order]
```

- [ ] **Step 5: Run tests + lint to verify they pass**

Run: `uv run pytest tests/test_rank.py -v && uv run ruff check . && uv run ruff format --check .`
Expected: PASS (3 tests); ruff clean. If `ruff format --check` reports a file, run `uv run ruff format .` and re-check.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml uv.lock src/two_tower/rank.py tests/test_rank.py
git commit -m "feat: lightgbm learning-to-rank stage"
```

---

### Task 3: NDCG + two-stage evaluation

**Files:**
- Modify: `src/two_tower/evaluate.py`
- Test: `tests/test_evaluate.py` (add tests)

**Interfaces:**
- Consumes: `Dataset` from `two_tower.data`; `TwoTowerModel`/`train`/`build_index` (existing);
  `recommend` from `two_tower.retrieve`; `rank_candidates` from `two_tower.rank`;
  `relevance_grade` from `two_tower.relevance`.
- Produces:
  - `ndcg_at_k(grades_in_ranked_order, k=10) -> float` — NDCG with gains `2^g - 1`, `log2`
    discount, normalized by ideal DCG; returns `0.0` if ideal DCG is 0.
  - `two_stage_ndcg(model, ranker, ds, index, n_candidates=50, k=10, device=None) -> dict` with
    keys `"retrieval"` and `"ranked"` — mean NDCG@k across test users for retrieval-order vs.
    ranker-order of the retrieved candidate set.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_evaluate.py` (extend the existing imports at the top of the file):

```python
from two_tower.evaluate import ndcg_at_k, two_stage_ndcg
from two_tower.rank import train_ranker


def test_ndcg_perfect_is_one():
    assert abs(ndcg_at_k([3, 2, 1, 0], k=4) - 1.0) < 1e-9


def test_ndcg_reversed_less_than_one():
    assert ndcg_at_k([0, 1, 2, 3], k=4) < 1.0


def test_ndcg_zero_when_all_zero():
    assert ndcg_at_k([0, 0, 0], k=3) == 0.0


def test_ranker_beats_retrieval_ndcg():
    ds = generate_data(n_users=150, n_events=300, interactions_per_user=20, seed=0)
    model = TwoTowerModel(ds.vocab)
    train(model, ds, epochs=20, batch_size=128, lr=1e-2, device=torch.device("cpu"), seed=0)
    index = build_index(model, ds, device=torch.device("cpu"))
    ranker = train_ranker(ds, n_random=20, seed=0)
    res = two_stage_ndcg(
        model, ranker, ds, index, n_candidates=50, k=10, device=torch.device("cpu")
    )
    assert res["ranked"] > res["retrieval"]
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_evaluate.py -v`
Expected: FAIL — `ImportError: cannot import name 'ndcg_at_k'`.

- [ ] **Step 3: Implement the additions in `evaluate.py`**

Add these imports and functions to `src/two_tower/evaluate.py` (keep the existing
`random_recall_at_k` and `recall_at_k`):

```python
from two_tower.rank import rank_candidates
from two_tower.relevance import relevance_grade
from two_tower.retrieve import recommend


def ndcg_at_k(grades_in_ranked_order, k: int = 10) -> float:
    grades = np.asarray(grades_in_ranked_order, dtype=float)
    topk = grades[:k]
    dcg = np.sum((2**topk - 1) / np.log2(np.arange(2, len(topk) + 2)))
    ideal = np.sort(grades)[::-1][:k]
    idcg = np.sum((2**ideal - 1) / np.log2(np.arange(2, len(ideal) + 2)))
    if idcg == 0:
        return 0.0
    return float(dcg / idcg)


def two_stage_ndcg(model, ranker, ds, index, n_candidates: int = 50, k: int = 10, device=None) -> dict:
    retrieval_scores, ranked_scores = [], []
    for user_id in np.unique(ds.test_pairs[:, 0]):
        user_id = int(user_id)
        cands = recommend(model, ds, index, user_id, k=n_candidates, device=device)
        grades_retrieval = relevance_grade(ds, np.full(len(cands), user_id), np.array(cands))
        retrieval_scores.append(ndcg_at_k(grades_retrieval, k))

        ranked = rank_candidates(ranker, ds, user_id, cands)
        grades_ranked = relevance_grade(ds, np.full(len(ranked), user_id), np.array(ranked))
        ranked_scores.append(ndcg_at_k(grades_ranked, k))

    return {
        "retrieval": float(np.mean(retrieval_scores)),
        "ranked": float(np.mean(ranked_scores)),
    }
```

Note: `recommend` already returns candidates ordered by retrieval score, so its output order *is*
the retrieval ranking; both orderings share the same candidate set (and thus the same ideal DCG).

- [ ] **Step 4: Run tests + lint to verify they pass**

Run: `uv run pytest tests/test_evaluate.py -v && uv run ruff check . && uv run ruff format --check .`
Expected: PASS (3 existing recall tests + 4 new NDCG tests); ruff clean. If `ruff format --check`
reports a file, run `uv run ruff format .` and re-check.

- [ ] **Step 5: Commit**

```bash
git add src/two_tower/evaluate.py tests/test_evaluate.py
git commit -m "feat: ndcg and two-stage retrieval-vs-ranking evaluation"
```

---

### Task 4: Demo runner + README

**Files:**
- Modify: `scripts/run.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: everything from `two_tower.*`.
- Produces: an extended demo and the ranking/system-design narrative. No new importable API.

- [ ] **Step 1: Extend `scripts/run.py` with the ranking stage**

In `scripts/run.py`, add these imports next to the existing `two_tower` imports:

```python
from two_tower.evaluate import ndcg_at_k, random_recall_at_k, recall_at_k, two_stage_ndcg
from two_tower.rank import rank_candidates, train_ranker
from two_tower.relevance import relevance_grade
```

(Remove the now-duplicated `from two_tower.evaluate import random_recall_at_k, recall_at_k`
line so evaluate is imported once.)

Then, at the end of `main()` (after the existing per-user retrieval demo loop), append:

```python
    print("Training ranker (LightGBM LambdaRank)...")
    ranker = train_ranker(ds, seed=0)
    ndcg = two_stage_ndcg(model, ranker, ds, index, n_candidates=50, k=10, device=device)
    print(f"  NDCG@10  retrieval order: {ndcg['retrieval']:.3f}")
    print(f"  NDCG@10  ranked order:    {ndcg['ranked']:.3f}\n")

    user_id = 0
    cands = recommend(model, ds, index, user_id, k=50, device=device)
    ranked = rank_candidates(ranker, ds, user_id, cands)
    pref = ds.user_price_pref[user_id]
    print(f"User {user_id} (price pref bucket: {pref}) — retrieval top 5 vs. ranked top 5:")
    print("  retrieval:")
    for e in cands[:5]:
        g = relevance_grade(ds, [user_id], [e])[0]
        print(f"    {describe_event(ds, e)}  grade={g}")
    print("  ranked:")
    for e in ranked[:5]:
        g = relevance_grade(ds, [user_id], [e])[0]
        print(f"    {describe_event(ds, e)}  grade={g}")
```

- [ ] **Step 2: Run the demo end to end**

Run: `uv run scripts/run.py`
Expected: prints everything from before, then the ranker training line, `NDCG@10 ranked order`
clearly above `retrieval order`, and a user's ranked top-5 showing higher/closer-to-preference
prices (and generally higher grades) than the retrieval top-5.

- [ ] **Step 3: Update the layout table in `README.md`**

In `README.md`, replace the layout table body so it includes the two new modules (add these two
rows after the `data.py` row and before the `model.py` row):

```markdown
| `src/two_tower/relevance.py` | Graded relevance ground truth (the ranking label) |
```

and after the `evaluate.py` row, add:

```markdown
| `src/two_tower/rank.py` | LightGBM learning-to-rank stage (LambdaRank) |
```

(Also update the `evaluate.py` row text to: `Recall@K for retrieval, NDCG@K for the two-stage comparison`.)

- [ ] **Step 4: Add the "Ranking stage" section to `README.md`**

In `README.md`, insert this section immediately after the existing "In-batch negatives" section
(before the "Layout" section):

````markdown
## Ranking stage: re-scoring what retrieval found

Retrieval gets you a *set* of plausible events cheaply. **Ranking** then orders that small set
with a heavier model that can look at **user×item cross-features** — something the two towers
structurally cannot, because they encode the user and the event independently and only ever
combine them with a dot product.

To make the point concrete, each user has a hidden **price preference** that the *user tower
never sees*. So retrieval (driven by genre/city affinity) can surface the right kinds of events
but cannot tell which are in the user's price range. A `relevance_grade` (standing in for an
observed rating) rewards genre, city, and price match — and price is the differentiator *within*
a retrieved set, where genre/city already mostly agree.

The ranker is a **LightGBM `LGBMRanker`** trained with the **LambdaRank** objective (which
directly optimizes NDCG), grouped so each user is one query. Gradient-boosted trees split on
feature combinations natively, so they capture the price-match cross-effect with ease. We feed it
content + cross features (no ids), train on graded relevance, then re-order retrieval's top-50.

The payoff is **NDCG@10**: ranked order scores well above retrieval order, because the ranker
floats price-matched events to the top. `Recall@K` still measures the retrieval stage; `NDCG@K`
measures ranking quality.
````

- [ ] **Step 5: Add the "Production notes for system design" section to `README.md`**

In `README.md`, replace the existing "Where to go next" section with the following two sections
(the production notes, then a trimmed "Where to go next"):

````markdown
## Production notes for system design

This repo is a teaching toy; a real search/recsys stack adds several pieces this example only
gestures at. The mental models:

### Feature stores

Both stages need features at request time, and the *same* features were used to train the models.
A **feature store** is the shared system that serves them, and its core job is **offline/online
parity** — eliminating training-serving skew, where the feature a model trained on differs from
the one it sees in production. Two concerns matter most:

- **Point-in-time correctness:** training labels must join to feature values *as they were when
  the event happened*, not their current values, or you leak future information.
- **Freshness tiers:** some features are batch-computed (a user's 90-day genre affinity, an
  event's precomputed tower embedding), others are near-real-time (events viewed this session).
  The store reconciles both behind one read API. The precomputed item embeddings that power
  retrieval are themselves just features in this store.

### Calibration

LambdaRank optimizes *ordering*, not probabilities — its raw scores are great for sorting but are
not calibrated likelihoods. You need calibration whenever a score must mean something on its own:

- blending multiple objectives (relevance × conversion × margin) onto a common scale,
- applying business thresholds ("only show if P(purchase) > x"),
- anything feeding bidding or budget logic.

Typical fixes: **Platt scaling** (fit a logistic on held-out scores) or **isotonic regression**
(a monotonic, non-parametric map), or train a separate **calibrated pointwise head** alongside the
ranker. Re-check calibration whenever the data distribution shifts.

### Online serving

The two stages map onto a request flow under a tight latency budget (often tens of milliseconds):

1. **Retrieval service** — encode the query/user with the user tower, do **ANN** lookup (e.g.
   HNSW/IVF, or a managed vector index) over the precomputed item embeddings to fan out to a few
   hundred candidates.
2. **Feature hydration** — fetch ranking features for those candidates from the feature store.
3. **Ranking** — score the candidates with the heavier model (here, the GBDT).
4. **Re-ranking / business rules** — diversification, dedupe, freshness boosts, policy filters.

Around this sit **caching** (popular queries, embeddings), **model refresh** (retrain cadence,
shadow/canary deploys), and **evaluation**: offline metrics like NDCG guide iteration, but the
decision is made by **online A/B tests** on business metrics (CTR, conversion), because offline
proxies and real behavior diverge.

## Where to go next

- Swap brute-force numpy retrieval for a real ANN index (FAISS / HNSW) as the catalog grows.
- Add multi-objective ranking (relevance + conversion + margin) with calibrated scores.
- Replace synthetic data with a real dataset and real engagement labels.
- Add diversification / business-rule re-ranking after the model score.
````

- [ ] **Step 6: Update the "Run it" results note in `README.md`**

In `README.md`, replace the sentence that begins "A typical run recommends events..." with:

```markdown
A typical run recommends events matching each user's hidden favourite genre, reports `Recall@20`
well above the random baseline (~0.3 vs. ~0.04), and shows the ranking stage lifting `NDCG@10`
above retrieval order by re-sorting candidates toward each user's price preference.
```

- [ ] **Step 7: Run the full suite + lint + demo**

Run: `uv run pytest -v && uv run ruff check . && uv run ruff format --check . && uv run scripts/run.py`
Expected: all tests pass; ruff clean; demo prints the NDCG comparison with ranked > retrieval. If
`ruff format --check` reports a file, run `uv run ruff format .` and re-check.

- [ ] **Step 8: Commit**

```bash
git add scripts/run.py README.md
git commit -m "feat: ranking stage in demo and README system-design notes"
```

---

## Self-Review Notes

- **Spec coverage:** `user_price_pref` + graded relevance (Task 1), `LGBMRanker` + features +
  dataset + lightgbm dep (Task 2), `ndcg_at_k` + `two_stage_ndcg` (Task 3), demo ranking stage +
  README ranking section + production notes on feature stores/calibration/online serving (Task 4).
  Retrieval interactions and user tower left unchanged (Task 1 only adds a field). All covered.
- **Placeholder scan:** none — every code/doc step has complete content.
- **Type consistency:** `relevance_grade(ds, user_ids, event_ids) -> np.ndarray` and
  `ranker_features` 9-column order are identical across Tasks 1–3; `two_stage_ndcg` returns
  `{"retrieval", "ranked"}` used verbatim in Task 4; `train_ranker`/`rank_candidates`/`recommend`
  signatures match their definitions.
