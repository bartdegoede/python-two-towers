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
