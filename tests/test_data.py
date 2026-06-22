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


def test_user_price_pref_field():
    ds = generate_data(n_users=50, n_events=120, seed=0)
    assert ds.user_price_pref.shape == (50,)
    assert ds.user_price_pref.min() >= 0
    assert ds.user_price_pref.max() < ds.vocab.n_price_buckets


def test_feature_helpers():
    ds = generate_data(n_users=50, n_events=120, seed=0)
    uf = user_features(ds, np.array([0, 1, 2]))
    assert set(uf.keys()) == {"user_id", "city", "genre"}
    assert uf["user_id"].tolist() == [0, 1, 2]
    ef = event_features(ds, np.array([5, 6]))
    assert set(ef.keys()) == {"event_id", "category", "city", "price"}
    assert ef["event_id"].tolist() == [5, 6]
