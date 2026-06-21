# Two-Tower Model Example — Design

**Date:** 2026-06-21
**Status:** Approved
**Purpose:** A small, runnable, well-narrated Python example that builds intuition for how
two-tower models work in search and recommendation retrieval.

## Goal

Teach the two-tower retrieval pattern by building a realistic mini-pipeline end to end on
synthetic events/tickets data. The priority is *understanding*, not accuracy or scale — models
stay deliberately small.

## Concepts the example must make explicit

1. **Two independent encoders** — a *user tower* and an *event tower* that map heterogeneous
   features into a **shared embedding space** where similarity ≈ relevance.
2. **Why two towers** — the towers never interact at inference time. Item embeddings are
   precomputed once into an index; the query (user) embedding is computed live and matched with a
   cheap dot product. This decoupling is what makes the pattern scale to large catalogs.
3. **In-batch negatives** — the central training trick. Within a batch, each user's true event is
   the positive and every *other* event in the batch is treated as a negative, giving many cheap
   training signals per batch.
4. **Retrieval vs. ranking** — two-tower is the *retrieval* (candidate generation) stage. The
   README notes where a heavier ranking model would follow.

## Architecture

```
                 USER TOWER                          EVENT TOWER
  user_id, city, fav_genre, ...         event_id, category, city, price_bucket, ...
            │                                           │
       embeddings + MLP                           embeddings + MLP
            │                                           │
       user_vector  ────►  dot product  ◄────    event_vector       (shared D-dim space,
                              │                                       L2-normalized)
                       similarity score
```

## Components

- `src/two_tower/data.py` — generate synthetic users, events, and interactions. Interactions are
  produced from a latent "taste" structure so there is a genuine signal for the model to learn.
  Returns train/test splits and feature vocabularies.
- `src/two_tower/model.py` — `UserTower` and `EventTower` (categorical embedding layers + a small
  MLP → L2-normalized D-dim vector), plus a `TwoTowerModel` wrapper exposing
  `encode_user`, `encode_event`, and a forward that returns the batch similarity matrix.
- `src/two_tower/train.py` — training loop using an **in-batch sampled-softmax / contrastive
  loss** over the dot-product similarity matrix. Optional Apple-Silicon `mps` device selection
  (falls back to CPU); demonstrated but not required at this scale.
- `src/two_tower/retrieve.py` — encode all events once into an embedding matrix (the "index"),
  then for a given user encode the query vector and do brute-force cosine top-k retrieval with
  numpy. Filters already-seen events and prints human-readable recommendations.
- `src/two_tower/evaluate.py` — **Recall@K / hit-rate** on the held-out interactions.
- `scripts/run.py` — ties it together: generate → train → evaluate → demo retrieval.
- `README.md` — narrative walkthrough mapping each concept to the code, with `uv run` commands.

## Data flow

**Train:** interactions → batches of `(user, positive_event)` → both towers encode →
batch×batch similarity matrix → in-batch-negative loss → backprop.

**Serve:** all events → event tower → embedding matrix (the index). A user → user tower → query
vector → top-k nearest events → filter already-seen → recommendations.

## Tooling & environment

- **Package/dependency management:** `uv` with a `pyproject.toml`. Deps: `torch`, `numpy`.
- **Run:** `uv run scripts/run.py`.
- **Hardware target:** M4 Pro Mac, 48GB. Models are intentionally tiny (small embedding dims,
  a 1–2 layer MLP, a few thousand synthetic interactions) — trains in seconds on CPU. `mps`
  support is wired in for illustration only.

## Project layout

```
two-towers/
  pyproject.toml
  README.md
  src/two_tower/{__init__,data,model,train,retrieve,evaluate}.py
  scripts/run.py
  docs/superpowers/specs/2026-06-21-two-tower-model-example-design.md
```

## Scope

**In:** synthetic events/tickets data, both towers, in-batch-negative training, numpy brute-force
retrieval, Recall@K evaluation, narrated README, `uv` project setup.

**Out (mentioned in README as "where you'd go next", not built):** FAISS / approximate nearest
neighbors, real datasets (e.g. MovieLens), a separate ranking stage, a serving API,
hyperparameter tuning.

## Success criteria

- `uv run scripts/run.py` runs end to end and trains in seconds on CPU.
- Training loss decreases and Recall@K on held-out interactions is clearly better than random.
- Demo retrieval prints sensible recommendations for sample users.
- A reader can follow the README + code and explain: the two towers, the shared embedding space,
  in-batch negatives, and the precompute-index-then-retrieve serving flow.
