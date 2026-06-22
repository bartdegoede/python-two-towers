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
uv run scripts/run.py            # generate -> train -> evaluate -> recommend
uv run pytest                    # the test suite
uv run ruff check .              # lint
uv run ruff format --check .     # formatting check (drop --check to auto-format)
```

Models are intentionally tiny and train in seconds on CPU. Apple-Silicon `mps` is used
automatically when available (see `get_device` in `train.py`).

A typical run recommends events that match each user's hidden favourite genre, and reports
`Recall@20` well above the random baseline (~0.3 vs. ~0.04).

## Where to go next

- Swap brute-force numpy retrieval for an ANN index (e.g. FAISS) as the catalog grows.
- Add a ranking stage over the retrieved candidates.
- Replace synthetic data with a real dataset (e.g. MovieLens).
- Try harder negatives, larger embeddings, or feature crosses.
