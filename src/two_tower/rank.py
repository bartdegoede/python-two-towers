"""LightGBM learning-to-rank stage (LambdaRank, optimizes NDCG).

Unlike the dot-product towers, a GBDT sees user and item features together and splits on
their interactions natively — so it can exploit the price-match cross-effect the towers miss.
Trains on content + cross features (no ids), grouped by user (one LambdaRank query per user).
"""

import warnings
from collections import defaultdict

import numpy as np
from lightgbm import LGBMRanker

from two_tower.data import Dataset
from two_tower.relevance import relevance_grade


def ranker_features(ds: Dataset, user_ids, event_ids) -> np.ndarray:
    user_ids = np.asarray(user_ids)
    event_ids = np.asarray(event_ids)
    genre_match = (ds.event_category[event_ids] == ds.user_fav_genre[user_ids]).astype(
        float
    )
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


def build_ranker_dataset(
    ds: Dataset, split: str = "train", n_random: int = 20, seed: int = 0
):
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


def train_ranker(
    ds: Dataset, n_random: int = 20, seed: int = 0, **lgbm_params
) -> LGBMRanker:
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


def rank_candidates(
    ranker: LGBMRanker, ds: Dataset, user_id: int, candidate_event_ids
) -> list:
    eids = np.asarray(candidate_event_ids)
    uids = np.full(len(eids), user_id)
    with warnings.catch_warnings():
        # We fit and predict on plain numpy arrays; silence sklearn's feature-name notice.
        warnings.filterwarnings(
            "ignore",
            message="X does not have valid feature names",
            category=UserWarning,
        )
        scores = ranker.predict(ranker_features(ds, uids, eids))
    order = np.argsort(-scores)
    return [int(eids[i]) for i in order]
