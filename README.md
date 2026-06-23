# Two-Tower Model — A Worked Example

A small, runnable example for understanding how **two-tower models** power retrieval
in search and recommendation systems, plus a **learning-to-rank** second stage. Built on
synthetic events/tickets data.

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
model re-scores the top candidates afterward — and this repo builds that too (below).

## In-batch negatives (the training trick)

We only have *positive* pairs (a user interacted with an event). Where do negatives come
from? From the batch itself: for a batch of B `(user, positive_event)` pairs we compute a
B×B similarity matrix. For row `i`, column `i` is the true positive and every other column
is a negative. A cross-entropy over each row trains user and event vectors to align only
with their true match. One batch → many cheap, informative negatives.

## Ranking stage: re-scoring what retrieval found

Retrieval gets you a *set* of plausible events cheaply. **Ranking** then orders that small
set with a heavier model that can look at **user×item cross-features** — something the two
towers structurally cannot, because they encode the user and the event independently and
only ever combine them with a dot product.

To make the point concrete, each user has a hidden **price preference** that the *user tower
never sees*. So retrieval (driven by genre/city affinity) can surface the right kinds of
events but cannot tell which are in the user's price range. A `relevance_grade` (standing in
for an observed rating) rewards genre, city, and price match — and price is the differentiator
*within* a retrieved set, where genre/city already mostly agree.

The ranker is a **LightGBM `LGBMRanker`** trained with the **LambdaRank** objective (which
directly optimizes NDCG), grouped so each user is one query. Gradient-boosted trees split on
feature combinations natively, so they capture the price-match cross-effect with ease. We feed
it content + cross features (no ids), train on graded relevance, then re-order retrieval's
top-50.

The payoff is **NDCG@10**: ranked order scores well above retrieval order, because the ranker
floats price-matched events to the top. `Recall@K` still measures the retrieval stage; `NDCG@K`
measures ranking quality.

## Layout

| File | Responsibility |
|------|----------------|
| `src/two_tower/data.py` | Synthetic users/events/interactions with a latent taste structure |
| `src/two_tower/relevance.py` | Graded relevance ground truth (the ranking label) |
| `src/two_tower/model.py` | `UserTower`, `EventTower`, `TwoTowerModel` |
| `src/two_tower/train.py` | In-batch-negative training loop |
| `src/two_tower/retrieve.py` | Build the event index, top-k cosine retrieval |
| `src/two_tower/rank.py` | LightGBM learning-to-rank stage (LambdaRank) |
| `src/two_tower/evaluate.py` | Recall@K for retrieval, NDCG@K for the two-stage comparison |
| `scripts/run.py` | End-to-end demo |

## Run it

```bash
make install     # uv sync
make demo        # generate -> train -> retrieve -> rank
make test        # the test suite
make lint        # ruff check + format --check
```

A typical run recommends events matching each user's hidden favourite genre, reports
`Recall@20` well above the random baseline (~0.3 vs. ~0.04), and shows the ranking stage
lifting `NDCG@10` above retrieval order by re-sorting candidates toward each user's price
preference.

> **macOS note:** torch and lightgbm each ship a different OpenMP runtime (`libomp`); loading
> both in one process segfaults. `make` puts torch's lib dir on `DYLD_LIBRARY_PATH` at launch
> so they share one runtime. `make demo` works directly; `uv run scripts/run.py` also works (a
> shim re-execs once with the right env), but `uv run pytest` must go through `make test` — it
> will otherwise fail fast with a reminder. Models are tiny and train in seconds on CPU;
> Apple-Silicon `mps` is used automatically for the towers when available.

## Production notes for system design

This repo is a teaching toy; a real search/recsys stack adds several pieces this example only
gestures at. The mental models:

### Feature stores

Both stages need features at request time, and the *same* features were used to train the
models. A **feature store** is the shared system that serves them, and its core job is
**offline/online parity** — eliminating training-serving skew, where the feature a model
trained on differs from the one it sees in production. Two concerns matter most:

- **Point-in-time correctness:** training labels must join to feature values *as they were when
  the event happened*, not their current values, or you leak future information.
- **Freshness tiers:** some features are batch-computed (a user's 90-day genre affinity, an
  event's precomputed tower embedding), others are near-real-time (events viewed this session).
  The store reconciles both behind one read API. The precomputed item embeddings that power
  retrieval are themselves just features in this store.

### Calibration

LambdaRank optimizes *ordering*, not probabilities — its raw scores are great for sorting but
are not calibrated likelihoods. You need calibration whenever a score must mean something on
its own:

- blending multiple objectives (relevance × conversion × margin) onto a common scale,
- applying business thresholds ("only show if P(purchase) > x"),
- anything feeding bidding or budget logic.

Typical fixes: **Platt scaling** (fit a logistic on held-out scores) or **isotonic regression**
(a monotonic, non-parametric map), or train a separate **calibrated pointwise head** alongside
the ranker. Re-check calibration whenever the data distribution shifts.

### Online serving

The two stages map onto a request flow under a tight latency budget (often tens of
milliseconds):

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
