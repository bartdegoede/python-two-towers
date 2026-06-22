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
    genre_match = (ds.event_category[event_ids] == ds.user_fav_genre[user_ids]).astype(
        float
    )
    city_match = (ds.event_city[event_ids] == ds.user_city[user_ids]).astype(float)
    n_price = ds.vocab.n_price_buckets
    price_closeness = 1.0 - np.abs(
        ds.event_price[event_ids] - ds.user_price_pref[user_ids]
    ) / (n_price - 1)
    rel_cont = 0.25 * genre_match + 0.25 * city_match + 0.5 * price_closeness
    return np.round(rel_cont * 4).astype(int)
