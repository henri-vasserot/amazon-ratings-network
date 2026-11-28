# Amazon Ratings | Sparse Interaction Networks

**How much signal survives when users rarely rate the same products?** This Python case study examines an Amazon user–item ratings network through graph projection, set similarity, basket analysis and rating prediction. Conducted by Henri Vasserot during the MSc in Data Science at the University of Trento.

[Results](docs/results/summary.json) · [Methodology and result audit](docs/methodology.md) · [Original report](docs/report.pdf) · [Original slides](docs/presentation.pdf)

## Findings from the verified run

| Question | Result |
| --- | --- |
| How concentrated is user activity? | After exact deduplication, **5,778,533 ratings** cover 2,146,057 users. **69.6%** of those users have one rating. |
| How connected is the user projection? | On a 200,000-rating sample, the projection contains **148,903 users and 266,457 edges**. Its largest connected component contains **23.8%** of sampled users. |
| How much direct item overlap is visible? | **0 of 4,950** uniformly sampled item pairs share a reviewer. No itemset reaches 0.2% support in the sampled user baskets. |
| Does the item mean improve held-out rating prediction? | **1.269 RMSE** for the global mean and **1.327** for the item mean with global fallback. Only **41.9%** of held-out pairs involve an item represented in training. |

![Log–log plot of empirical user activity across the cleaned dataset](docs/figures/user_activity.png)

The graph and overlap results describe a uniform **interaction sample**. Sampling ratings removes some co-rating links and can increase fragmentation. The rating benchmark uses a random holdout of distinct user–item pairs and a five-star rating scale. NMF is an exploratory training reconstruction, so the held-out comparison covers the two mean baselines.

## Methods

The analysis deduplicates the source and computes full-dataset user activity. All other diagnostics use up to 200,000 sampled ratings. The pipeline builds a user projection through shared products, applies PageRank and Louvain to the largest component, and compares exact Jaccard with MinHash on sampled item pairs. It also profiles sufficiently active users with K-means, counts frequent singletons and pairs, and evaluates rating baselines with coverage-aware reporting. [Protocol and limitations](docs/methodology.md)

## Run the analysis

Run from the repository root with **Python 3.12**. Use an isolated virtual environment for the installation.

```sh
python -m pip install -r requirements.txt
python analysis/run_analysis.py
```

The default input is a **synthetic** fixture. The script writes a JSON summary, CSV tables and a PNG plot to `outputs/`. The GitHub Actions workflow exercises the same demo.

For the Amazon study, follow the [data instructions](data/README.md) and run:

```sh
python analysis/run_analysis.py data/raw/rec-amazon-ratings.edges --output outputs/study
```

The full study loads the edge list into memory. The graph projection creates a clique for each item's sampled reviewers. Start with a smaller `--sample-size` if memory is limited.

## Repository guide

| Path | Contents |
| --- | --- |
| `analysis/` | Command-line analysis and result export |
| `data/demo/` | Synthetic ratings for local runs and CI |
| `docs/results/` | Aggregate results from the verified Amazon run |
| `docs/` | Study methodology, original report and slides |
| `notebooks/` | Historical coursework notebook source |
| `.github/workflows/` | Automated synthetic smoke check |

The historical report and notebook contain conflicting graph and prediction results. The [audit](docs/methodology.md#result-audit) explains how those figures relate to the verified run. See the [archive inventory](docs/archive-inventory.md) for the original materials.
