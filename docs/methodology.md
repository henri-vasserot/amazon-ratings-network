# Methodology and result audit

## Dataset and protocol

The source archive contains 5,838,041 rows. Removing exact duplicate rows across user, item, rating and timestamp leaves 5,778,533. The study draws 200,000 interaction rows without replacement with seed 42. The sample contains 148,903 users and 136,245 items. The fraction of observed user–item pairs in the sampled grid is about 0.000986%. User activity and the activity figure use the cleaned full dataset.

## Diagnostics

- **User activity.** The empirical plot shows the fraction of users at each positive count. The notebook's approximate power-law exponent (1.928 with minimum degree 1) is retained for comparison. A log–log plot and a fixed-threshold estimate are descriptive. Testing a power-law hypothesis would require tail threshold selection, goodness-of-fit and comparison with alternative distributions.
- **User profiles.** For users with at least five sampled ratings, standardise count, rating mean and rating standard deviation. Fit three K-means clusters with ten initialisations and seed 42. The threshold limits unstable summaries based on very small samples. The clustering describes this active subset. The fit puts three very active users into one cluster, so the partition should be read as exploratory.
- **User projection.** Retain every sampled user, including isolates. Connect users if they share at least one rated item, ignoring rating value. Report components, density, PageRank–degree correlation and Louvain community sizes. Popular items induce cliques. Louvain partitions are algorithmic summaries and would need stability checks or a null model to support claims about latent communities.
- **Item overlap.** Sample up to 100 items uniformly, form every unordered pair, and compare exact Jaccard with 128-permutation MinHash. Zero exact overlap across all study pairs leaves the error on positive-overlap pairs unmeasured. Pair-level CSVs are generated locally.
- **Baskets.** Use unique items per sampled user. Count frequent singletons and pairs using exact support with the full number of sampled user baskets as denominator. Prune infrequent singletons before counting pairs. Report a directional rule if pair support reaches 0.2% and confidence reaches 0.3. The observed absence of frequent singletons at that threshold implies the absence of larger frequent itemsets at the same threshold.
- **Rating holdout.** Average any repeat ratings for a sampled user–item pair, then split distinct pairs randomly 80/20 with seed 42. Estimate the global and item means on training data only. For unseen items, use the global mean for both models. This design measures held-out rating prediction. Temporal generalisation and top-N ranking are outside the experiment.
- **NMF diagnostic.** Restrict training to the intersection of up to 2,000 frequent users and 2,000 frequent items. Factorise the zero-filled submatrix with up to 20 factors. The reconstruction error includes missing entries encoded as zeros and describes training fit. It provides no estimate of held-out prediction accuracy.

## Result audit

| Measure | Original report | Original saved notebook | Verified run |
| --- | --- | --- | --- |
| User projection | 3,457 nodes / 3,515 edges | 148,903 / 266,457 | 148,903 / 266,457 |
| Largest connected component | 1,787 nodes / 3,175 edges | 35,490 / 213,451 | 35,490 / 213,451 |
| Global mean test RMSE | 1.28 | 1.267 | 1.269 |
| Item mean test RMSE | 1.12 | 1.328 | 1.327 |
| NMF | RMSE omitted | 0.167 training reconstruction | 0.164 training reconstruction |

The archive does not establish which protocol produced the report's differing figures. The verified run agrees with the saved notebook on projection counts and on the baseline ordering. It groups repeat pairs before the split, whereas the notebook splits sampled rows directly. Its user-profile eligibility and factorisation initialisation are also explicit choices of the revised analysis. The README uses the verified figures.

Among test pairs with a known item, global mean RMSE is 1.322 and item mean RMSE is 1.453. Among pairs with an unseen item, both score 1.229 by construction. A stronger item model could shrink noisy per-item estimates toward the global mean. Model comparison across repeated or temporal splits would be needed to establish stability.
