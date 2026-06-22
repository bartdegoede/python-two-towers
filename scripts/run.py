"""End-to-end demo: generate -> train -> evaluate -> show recommendations.

Run with:  uv run scripts/run.py
"""

from two_tower.data import generate_data
from two_tower.evaluate import random_recall_at_k, recall_at_k
from two_tower.model import TwoTowerModel
from two_tower.retrieve import build_index, recommend
from two_tower.train import get_device, train

GENRES = ["pop", "rock", "jazz", "classical", "hiphop", "country", "edm", "metal"]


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
        f"Train pairs: {len(ds.train_pairs)}  Test pairs: {len(ds.test_pairs)}\n"
    )

    model = TwoTowerModel(ds.vocab)
    print("Training...")
    history = train(model, ds, device=device, seed=0)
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


if __name__ == "__main__":
    main()
