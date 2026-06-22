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
    user_price_pref: np.ndarray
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
    user_price_pref = rng.integers(0, n_price, n_users)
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
        user_price_pref=user_price_pref,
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
