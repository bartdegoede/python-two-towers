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
