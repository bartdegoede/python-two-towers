"""End-to-end demo: generate -> train -> retrieve -> rank.

Run with:  make demo      (sets DYLD_LIBRARY_PATH so torch and lightgbm share one OpenMP
runtime on macOS).  Plain `uv run scripts/run.py` also works — the shim below re-execs once
with the right environment.
"""

from two_tower._openmp import ensure_single_openmp

ensure_single_openmp()  # must run before importing torch/lightgbm (see _openmp.py)

from two_tower.data import generate_data  # noqa: E402
from two_tower.evaluate import (  # noqa: E402
    random_recall_at_k,
    recall_at_k,
    two_stage_ndcg,
)
from two_tower.model import TwoTowerModel  # noqa: E402
from two_tower.rank import rank_candidates, train_ranker  # noqa: E402
from two_tower.relevance import relevance_grade  # noqa: E402
from two_tower.retrieve import build_index, recommend  # noqa: E402
from two_tower.train import get_device, train  # noqa: E402

GENRES = ["pop", "rock", "jazz", "classical", "hiphop", "country", "edm", "metal"]
EPOCHS = 250


def describe_event(ds, e):
    return (
        f"event #{e:3d} [{GENRES[ds.event_category[e]]:>9}] "
        f"city={ds.event_city[e]} price={ds.event_price[e]}"
    )


def main():
    device = get_device()
    print(f"Device: {device}\n")

    ds = generate_data(seed=0)
    print(
        f"Users: {ds.vocab.n_users}  Events: {ds.vocab.n_events}  "
        f"Train pairs: {len(ds.train_pairs)}  Test pairs: {len(ds.test_pairs)} "
        f"Epochs: {EPOCHS}\n"
    )

    model = TwoTowerModel(ds.vocab)
    print("Training towers...")
    history = train(model, ds, device=device, seed=0, epochs=EPOCHS)
    print(f"  loss: {history[0]:.3f} -> {history[-1]:.3f}\n")

    index = build_index(model, ds, device=device)
    k = 20
    r = recall_at_k(model, ds, index, k=k, device=device)
    print(f"Recall@{k}: {r:.3f}  (random baseline: {random_recall_at_k(ds, k):.3f})\n")

    for user_id in [0, 1, 2]:
        fav = GENRES[ds.user_fav_genre[user_id]]
        print(
            f"User {user_id} (fav genre: {fav}, city: {ds.user_city[user_id]}) -> top 5:"
        )
        for e in recommend(model, ds, index, user_id, k=5, device=device):
            print(f"    {describe_event(ds, e)}")
        print()

    print("Training ranker (LightGBM LambdaRank)...")
    ranker = train_ranker(ds, seed=0)
    ndcg = two_stage_ndcg(
        model, ranker, ds, index, n_candidates=50, k=10, device=device
    )
    print(f"  NDCG@10  retrieval order: {ndcg['retrieval']:.3f}")
    print(f"  NDCG@10  ranked order:    {ndcg['ranked']:.3f}\n")

    user_id = 0
    cands = recommend(model, ds, index, user_id, k=50, device=device)
    ranked = rank_candidates(ranker, ds, user_id, cands)
    pref = ds.user_price_pref[user_id]
    print(
        f"User {user_id} (price pref bucket: {pref}) — retrieval top 5 vs. ranked top 5:"
    )
    print("  retrieval:")
    for e in cands[:5]:
        g = relevance_grade(ds, [user_id], [e])[0]
        print(f"    {describe_event(ds, e)}  grade={g}")
    print("  ranked:")
    for e in ranked[:5]:
        g = relevance_grade(ds, [user_id], [e])[0]
        print(f"    {describe_event(ds, e)}  grade={g}")


if __name__ == "__main__":
    main()
