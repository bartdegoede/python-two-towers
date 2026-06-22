# Ranking Phase — Design

**Date:** 2026-06-21
**Status:** Approved
**Purpose:** Add a second-stage ranking model to the two-tower retrieval example, demonstrating
*why* a ranking stage exists and how it improves results over retrieval alone.

## Goal

Extend the existing retrieval pipeline with a learning-to-rank stage that re-orders retrieval's
candidates using signals and cross-features the two towers structurally cannot capture. Show the
improvement with a ranking metric (NDCG). Priority is understanding and system-design intuition,
not accuracy or scale.

## The teaching arc

Retrieval (the two towers) finds events a user would *plausibly* attend, driven by genre/city
affinity. But the user tower has no notion of a user's **price preference**, so within a set of
retrieved candidates it cannot distinguish a budget shopper's perfectly-priced concert from an
overpriced one. The ranker fixes exactly that, using a feature the towers are blind to plus
tree-based cross-effects.

Key contrast the example makes concrete:
- **Two-tower retrieval:** user and item encoded independently; similarity is a dot product.
  Cheap, precomputable, scales to huge catalogs — but cannot model arbitrary user×item crosses.
- **GBDT ranking:** sees user and item features together and splits on their interactions
  natively. Expensive per item, so only run on the few candidates retrieval surfaced.

## Data changes

- Add a hidden `user_price_pref: np.ndarray (n_users,)` per user, in the same 0..`n_price_buckets`-1
  space as `event_price`.
- **Retrieval interactions stay unchanged** (still genre + city driven). The **user tower stays
  blind to price** (no change to `user_features`) — that is *why* retrieval cannot capture it.
- Introduce a graded relevance ground-truth function used as the ranking label and the NDCG
  target. It stands in for observed graded engagement (e.g. a rating).

### Graded relevance

`relevance_grade(ds, user_ids, event_ids) -> np.ndarray` (vectorized, integer grades 0..4):

```
genre_match    = 1.0 if event_category == user_fav_genre else 0.0
city_match     = 1.0 if event_city == user_city else 0.0
price_closeness = 1.0 - abs(event_price - user_price_pref) / (n_price_buckets - 1)   # in [0,1]
rel_cont = 0.25 * genre_match + 0.25 * city_match + 0.5 * price_closeness            # in [0,1]
grade = int(round(rel_cont * 4))                                                     # 0..4
```

Price dominates the variance *within* a retrieved candidate set (where genre/city already mostly
match), so it is the differentiator the ranker must learn. This function is the single source of
truth for the label, in its own module.

## Components

- `src/two_tower/relevance.py` — `relevance_grade(ds, user_ids, event_ids) -> np.ndarray`.
  Vectorized; accepts scalars or arrays.

- `src/two_tower/rank.py` — LightGBM `LGBMRanker` (LambdaRank objective, optimizes NDCG):
  - `ranker_features(ds, user_ids, event_ids) -> np.ndarray` of shape `(n, 9)`: columns
    `user_city, user_fav_genre, user_price_pref, event_category, event_city, event_price,
    genre_match, city_match, price_closeness`. Content + cross features only — **no ids**.
  - `build_ranker_dataset(ds, split="train", n_random=20, seed=0) -> tuple[np.ndarray, np.ndarray, list[int]]`
    returns `(X, y, group)`. For each user, candidates = their `split` interactions plus
    `n_random` sampled random events; `y` = graded relevance (with mild Gaussian noise added on
    the training split only, clipped to 0..4 and rounded); `group` = per-user candidate counts
    (each user is one LambdaRank query). Users with no interactions in the split are skipped.
  - `train_ranker(ds, n_random=20, seed=0, **lgbm_params) -> LGBMRanker`. Sensible small defaults
    (e.g. `n_estimators=200, num_leaves=15, learning_rate=0.1`), `label_gain` covering grades 0..4.
  - `rank_candidates(ranker, ds, user_id, candidate_event_ids) -> list[int]` — score candidates,
    return event ids ordered by descending score.

- `src/two_tower/evaluate.py` (extend, retrieval metrics untouched):
  - `ndcg_at_k(grades_in_ranked_order, k=10) -> float` — standard NDCG with gains `2^rel - 1` and
    `log2` position discount, normalized by ideal DCG. Returns 0.0 if ideal DCG is 0.
  - `two_stage_ndcg(model, ranker, ds, index, n_candidates=50, k=10, device=None) -> dict` — for
    each test user, retrieve top-`n_candidates` (seen excluded), then compute NDCG@k of two
    orderings against graded relevance: ordered by two-tower score (`"retrieval"`) and ordered by
    ranker score (`"ranked"`). Returns mean NDCG per ordering: `{"retrieval": float, "ranked": float}`.

## Two-stage flow and payoff metric

For each test user: retrieval returns top-N candidates (N=50, seen excluded). Compute graded
relevance for those N. Then compare NDCG@10 of (a) candidates ordered by two-tower score — the
baseline — and (b) candidates re-ordered by the GBDT ranker. Expected: ranker NDCG clearly higher,
because it sorts by price-match the towers cannot see. `Recall@K` still measures the retrieval
stage; `NDCG@K` measures ranking quality — both reported.

## Glue and docs

- `scripts/run.py` gains a ranking stage: train the ranker, print `NDCG@10 (retrieval order)` vs
  `NDCG@10 (ranked)`, and show one user's top candidates before and after re-ranking with price
  annotations (so the price-match effect is visible).
- `pyproject.toml` adds `lightgbm` as a runtime dependency.
- `README.md` gains:
  1. A **"Ranking stage"** section: retrieval-vs-ranking division of labor, why two-tower can't do
     cross-features, LambdaRank in one paragraph, and the NDCG payoff.
  2. A **"Production notes for system design"** section (conceptual, not implemented), written to
     be useful for reasoning on a whiteboard:
     - **Feature stores** — why retrieval and ranking read features from a shared store;
       offline/online parity (training-serving skew); point-in-time correctness; precomputed item
       embeddings as a feature; online vs. batch feature freshness.
     - **Calibration** — LambdaRank optimizes *ordering*, not probabilities; when you need
       calibrated scores (blending objectives, thresholds, ads/bidding, business rules) and how to
       get them (Platt scaling / isotonic regression, or a calibrated pointwise head).
     - **Online serving** — the two-stage topology under a latency budget: ANN retrieval service
       over precomputed item embeddings, candidate fan-out, feature hydration, ranker scoring of
       the top-N, then business-rule re-ranking/diversification; where caching and model refresh
       fit; offline (NDCG) vs. online (A/B, CTR) evaluation.

## Success criteria

- `uv run scripts/run.py` runs end to end; ranker NDCG@10 is clearly higher than retrieval-order
  NDCG@10 on held-out users.
- `uv run pytest` passes, including: `relevance_grade` value/shape tests, ranker dataset shape and
  group-sum tests, a trained-ranker-beats-retrieval NDCG test, and `ndcg_at_k` correctness on a
  known ordering.
- `uv run ruff check .` and `uv run ruff format --check .` pass.
- A reader can explain from the README: the retrieval→ranking split, why ranking uses
  cross-features, what NDCG measures, and the roles of feature stores, calibration, and online
  serving in a production search system.

## Scope

**In:** `user_price_pref` field, graded relevance, `LGBMRanker`, NDCG, two-stage comparison, demo
and README updates (including the conceptual production-notes section).

**Out (discussed conceptually in the README, not built):** real engagement logs, an actual feature
store, score calibration code, an online serving stack, multi-objective ranking.
