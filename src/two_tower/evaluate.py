"""Recall@K on held-out interactions, plus an analytical random baseline."""

import numpy as np

from two_tower.data import Dataset
from two_tower.model import TwoTowerModel
from two_tower.rank import rank_candidates
from two_tower.relevance import relevance_grade
from two_tower.retrieve import recommend


def random_recall_at_k(ds: Dataset, k: int = 10) -> float:
    return k / ds.vocab.n_events


def recall_at_k(
    model: TwoTowerModel, ds: Dataset, index: np.ndarray, k: int = 10, device=None
) -> float:
    hits = 0
    for user_id, event_id in ds.test_pairs:
        recs = recommend(model, ds, index, int(user_id), k=k, device=device)
        if int(event_id) in recs:
            hits += 1
    return hits / len(ds.test_pairs)


def ndcg_at_k(grades_in_ranked_order, k: int = 10) -> float:
    grades = np.asarray(grades_in_ranked_order, dtype=float)
    topk = grades[:k]
    dcg = np.sum((2**topk - 1) / np.log2(np.arange(2, len(topk) + 2)))
    ideal = np.sort(grades)[::-1][:k]
    idcg = np.sum((2**ideal - 1) / np.log2(np.arange(2, len(ideal) + 2)))
    if idcg == 0:
        return 0.0
    return float(dcg / idcg)


def two_stage_ndcg(
    model, ranker, ds, index, n_candidates: int = 50, k: int = 10, device=None
) -> dict:
    retrieval_scores, ranked_scores = [], []
    for user_id in np.unique(ds.test_pairs[:, 0]):
        user_id = int(user_id)
        cands = recommend(model, ds, index, user_id, k=n_candidates, device=device)
        grades_retrieval = relevance_grade(
            ds, np.full(len(cands), user_id), np.array(cands)
        )
        retrieval_scores.append(ndcg_at_k(grades_retrieval, k))

        ranked = rank_candidates(ranker, ds, user_id, cands)
        grades_ranked = relevance_grade(
            ds, np.full(len(ranked), user_id), np.array(ranked)
        )
        ranked_scores.append(ndcg_at_k(grades_ranked, k))

    return {
        "retrieval": float(np.mean(retrieval_scores)),
        "ranked": float(np.mean(ranked_scores)),
    }
