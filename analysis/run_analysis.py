"""Reproduce the Amazon ratings diagnostics from a local edge list."""
import argparse
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from datasketch import MinHash
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def load_ratings(path):
    columns = ["user_id", "item_id", "rating", "timestamp"]
    ratings = pd.read_csv(path, header=None, comment="%",
                          dtype={0: "int64", 1: "int64", 2: "float64", 3: "int64"})
    if ratings.shape[1] != len(columns) or ratings.empty:
        raise ValueError("Expected a non-empty four-column integer edge list.")
    ratings.columns = columns
    if not ratings.rating.between(1, 5).all():
        raise ValueError("Ratings must be between 1 and 5.")
    return ratings.drop_duplicates()


def profile_users(sample, output):
    profiles = sample.groupby("user_id").rating.agg(["size", "mean", "std"])
    profiles = profiles.loc[profiles["size"] >= 5].copy()
    if len(profiles) < 4 or len(profiles.drop_duplicates()) < 3:
        return {"users": len(profiles), "silhouette": None}
    features = StandardScaler().fit_transform(profiles)
    profiles["cluster"] = KMeans(n_clusters=3, n_init=10, random_state=SEED).fit_predict(features)
    profiles.groupby("cluster").agg(
        users=("size", "size"), mean_count=("size", "mean"),
        mean_rating=("mean", "mean"), mean_rating_sd=("std", "mean")
    ).to_csv(output / "user_profiles.csv")
    return {"users": len(profiles), "silhouette": float(silhouette_score(features, profiles.cluster))}


def network_diagnostics(users, item_users, output):
    graph = nx.Graph()
    graph.add_nodes_from(users)
    for audience in item_users:
        graph.add_edges_from(combinations(sorted(audience), 2))
    largest = graph.subgraph(max(nx.connected_components(graph), key=len)).copy()
    rank = nx.pagerank(largest)
    degrees = np.array([largest.degree(user) for user in largest])
    scores = np.array([rank[user] for user in largest])
    correlation = None
    if degrees.std() > 0 and scores.std() > 0:
        correlation = float(np.corrcoef(degrees, scores)[0, 1])
    sizes = []
    if largest.number_of_edges():
        groups = nx.community.louvain_communities(largest, seed=SEED)
        sizes = sorted(map(len, groups), reverse=True)
    pd.DataFrame({"community_size": sizes}).to_csv(output / "community_sizes.csv", index=False)
    return {
        "nodes": len(graph), "edges": graph.number_of_edges(), "density": nx.density(graph),
        "components": nx.number_connected_components(graph), "largest_nodes": len(largest),
        "largest_edges": largest.number_of_edges(), "largest_density": nx.density(largest),
        "pagerank_degree_correlation": correlation, "louvain_communities": len(sizes),
    }


def item_similarity(item_users, output):
    items = np.random.RandomState(SEED).choice(item_users.index, min(100, len(item_users)), replace=False)
    signatures = {}
    for item in items:
        signature = MinHash(num_perm=128, seed=SEED)
        signature.update_batch([str(user).encode() for user in item_users[item]])
        signatures[item] = signature
    rows = []
    for first, second in combinations(items, 2):
        a, b = item_users[first], item_users[second]
        rows.append((first, second, len(a & b) / len(a | b), signatures[first].jaccard(signatures[second])))
    pairs = pd.DataFrame(rows, columns=["item_a", "item_b", "jaccard", "minhash"])
    pairs.to_csv(output / "item_similarity.csv", index=False)
    positive = pairs.loc[pairs.jaccard > 0]
    return {
        "pairs": len(pairs), "positive_pairs": len(positive),
        "positive_pair_mae": float((positive.jaccard - positive.minhash).abs().mean()) if len(positive) else None,
    }


def basket_analysis(sample, users, output):
    baskets = sample[["user_id", "item_id"]].drop_duplicates()
    min_support = 0.002
    min_confidence = 0.3
    counts = baskets.item_id.value_counts()
    items = counts.index[counts >= math.ceil(min_support * len(users))]
    candidates = baskets.loc[baskets.item_id.isin(items)]
    threshold = math.ceil(min_support * len(users))
    pair_counts = Counter()
    for _, basket in candidates.groupby("user_id").item_id:
        pair_counts.update(combinations(sorted(basket), 2))

    itemsets = [(counts[item] / len(users), json.dumps([int(item)])) for item in sorted(items)]
    rules = []
    for (a, b), count in sorted(pair_counts.items()):
        if count < threshold:
            continue
        support = count / len(users)
        itemsets.append((support, json.dumps([int(a), int(b)])))
        for first, second in ((a, b), (b, a)):
            confidence = count / counts[first]
            if confidence >= min_confidence:
                lift = confidence / (counts[second] / len(users))
                rules.append((first, second, support, confidence, lift))
    pd.DataFrame(itemsets, columns=["support", "itemset"]).to_csv(output / "itemsets.csv", index=False)
    pd.DataFrame(rules, columns=["antecedent", "consequent", "support", "confidence", "lift"]).to_csv(
        output / "association_rules.csv", index=False
    )
    return {"itemsets": len(itemsets), "rules": len(rules), "min_support": min_support,
            "min_confidence": min_confidence}


def recommendation(sample, output):
    # Aggregate repeat user–item ratings before splitting so no pair crosses the holdout.
    pairs = sample.groupby(["user_id", "item_id"], as_index=False, sort=False).rating.mean()
    train, test = train_test_split(pairs, test_size=0.2, random_state=SEED)
    mean = train.rating.mean()
    item_mean = test.item_id.map(train.groupby("item_id").rating.mean())
    predictions = pd.DataFrame({
        "actual": test.rating,
        "global_mean": mean,
        "item_mean": item_mean.fillna(mean),
        "item_seen_in_train": item_mean.notna(),
    })
    rows = []
    for label, subset in [("all", predictions), ("seen_item", predictions[predictions.item_seen_in_train]),
                          ("unseen_item", predictions[~predictions.item_seen_in_train])]:
        for model in ("global_mean", "item_mean"):
            rmse = np.sqrt(((subset.actual - subset[model]) ** 2).mean()) if len(subset) else None
            rows.append({"subset": label, "model": model, "n": len(subset), "rmse": rmse})
    pd.DataFrame(rows).to_csv(output / "rating_metrics.csv", index=False)

    frequent_users = train.user_id.value_counts().head(2000).index
    frequent_items = train.item_id.value_counts().head(2000).index
    selected = train[train.user_id.isin(frequent_users) & train.item_id.isin(frequent_items)]
    pivot = selected.pivot(index="user_id", columns="item_id", values="rating").fillna(0)
    diagnostic = None
    if min(pivot.shape) >= 2:
        model = NMF(n_components=min(20, *pivot.shape), init="nndsvda", random_state=SEED, max_iter=300)
        matrix = pivot.to_numpy()
        weights = model.fit_transform(matrix)
        diagnostic = float(np.sqrt(np.mean((matrix - weights @ model.components_) ** 2)))
    return {"train_pairs": len(train), "test_pairs": len(test),
            "test_item_coverage": float(item_mean.notna().mean()),
            "nmf_training_zero_filled_rmse": diagnostic, "nmf_shape": list(pivot.shape)}


def activity_plot(full_degrees, output):
    counts = full_degrees.value_counts(normalize=True).sort_index()
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    ax.scatter(counts.index, counts, color="#176676", s=13, alpha=0.7)
    ax.set(xscale="log", yscale="log", xlabel="Ratings per user",
           ylabel="Fraction of users", title="User activity is highly uneven")
    ax.grid(alpha=0.18)
    fig.savefig(output / "user_activity.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=ROOT / "data/demo/ratings.edges")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--sample-size", type=int, default=200_000)
    args = parser.parse_args()
    if args.sample_size < 2:
        parser.error("--sample-size must be at least 2")
    ratings = load_ratings(args.input)
    degrees = ratings.groupby("user_id").size()
    sample = ratings.sample(n=min(args.sample_size, len(ratings)), random_state=SEED)[
        ["user_id", "item_id", "rating"]
    ]
    if len(sample[["user_id", "item_id"]].drop_duplicates()) < 2:
        parser.error("At least two distinct user–item pairs are required")
    users = pd.Index(sorted(sample.user_id.unique()))
    item_users = sample.groupby("item_id").user_id.agg(set)
    args.output.mkdir(parents=True, exist_ok=True)
    activity_plot(degrees, args.output)
    sample.rating.value_counts().sort_index().rename("count").to_csv(args.output / "rating_distribution.csv")
    results = {
        "input": args.input.name, "seed": SEED, "clean_rows": len(ratings),
        "sample_rows": len(sample), "sample_users": len(users), "sample_items": len(item_users),
        "sample_pair_density": len(sample[["user_id", "item_id"]].drop_duplicates()) / (len(users) * len(item_users)),
        "full_users": len(degrees), "full_single_rating_fraction": float((degrees == 1).mean()),
        "power_law_alpha_approx_xmin_1": float(1 + 1 / np.log(2 * degrees).mean()),
        "user_profiles": profile_users(sample, args.output),
        "projection": network_diagnostics(users, item_users, args.output),
        "item_similarity": item_similarity(item_users, args.output),
        "baskets": basket_analysis(sample, users, args.output),
        "recommendation": recommendation(sample, args.output),
    }
    (args.output / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output / "summary.json")


if __name__ == "__main__":
    main()
