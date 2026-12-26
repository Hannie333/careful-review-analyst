"""How often is each decision rule wrong? A check on real reviews, with no language model and no API key.

    python3 check_rules.py "reviews_0-250.csv"

For many pairs of products we pretend, 200 times per pair, that only 80 random reviews per product exist.
Each rule then says "different" or "not proven", and we compare that with the averages over all reviews.
Writes rule_check.csv.
"""
import sys

import numpy as np
import pandas as pd

from build_dataset import load_reviews

SEEN, PAIRS, REPEATS, SHUFFLES, SEED = 80, 100, 200, 2000, 2027
MIN_GAP, ALPHA = 0.3, 0.05  # same as in agent.py
GAP_GROUPS = [(0, 0.03), (0.25, 0.35), (0.45, 0.55), (0.65, 0.75)]  # stars, measured on all reviews


def permutation_p(counts_a, counts_b, rng):
    """Same test as compare_products. Ratings are 1-5 stars, so we can shuffle the counts of each star."""
    stars = np.arange(1, 6)
    gap = abs(counts_a @ stars - counts_b @ stars)
    pooled = counts_a + counts_b
    shuffled_a = rng.multivariate_hypergeometric(pooled, counts_a.sum(), size=SHUFFLES) @ stars
    random_gaps = abs(2 * shuffled_a - pooled @ stars)
    return ((random_gaps >= gap).sum() + 1) / (SHUFFLES + 1)


if __name__ == "__main__":
    reviews, stats = load_reviews(sys.argv[1:])
    names, mean = stats.index.to_numpy(), stats["mean"].to_numpy()
    ratings = {p: g.to_numpy(int) for p, g in reviews.groupby("product")["rating"]}
    totals = [np.bincount(ratings[p], minlength=6)[1:] for p in names]
    first, second = np.triu_indices(len(names), 1)
    full_gap = mean[second] - mean[first]  # stats is sorted, so this is never negative
    rng = np.random.default_rng(SEED)

    rows = []
    for low, high in GAP_GROUPS:
        for pair in rng.choice(np.flatnonzero((full_gap >= low) & (full_gap <= high)), PAIRS, replace=False):
            a, b = totals[first[pair]], totals[second[pair]]
            for _ in range(REPEATS):
                seen_a, seen_b = rng.multivariate_hypergeometric(a, SEEN), rng.multivariate_hypergeometric(b, SEEN)
                gap = abs(int((seen_a - seen_b) @ np.arange(1, 6))) / SEEN
                p = permutation_p(seen_a, seen_b, rng)
                rows.append((f"{low}-{high}", pair, gap >= 0.1, gap >= 0.2, gap >= MIN_GAP, p < ALPHA and gap >= MIN_GAP))

    rules = ["Gap of 0.1 or more", "Gap of 0.2 or more", "Gap of 0.3 or more", "Agent's test"]
    d = pd.DataFrame(rows, columns=["full_data_gap", "pair"] + rules)
    out = []
    for group, g in d.groupby("full_data_gap", sort=False):
        per_pair = g.groupby("pair")[rules].mean().to_numpy()
        resampled = per_pair[rng.integers(0, PAIRS, (4000, PAIRS))].mean(axis=1)  # bootstrap over pairs
        low, high = np.quantile(resampled, [0.025, 0.975], axis=0)
        out += [(group, r, per_pair[:, i].mean(), low[i], high[i]) for i, r in enumerate(rules)]
    result = pd.DataFrame(out, columns=["full_data_gap", "rule", "says_different", "ci_low", "ci_high"]).round(4)
    result.to_csv("rule_check.csv", index=False)
    print(result.to_string(index=False))
